import json
import shutil
import subprocess

import pytest
import yaml

from conftest import EXAMPLES, REPO
from lifecycle import cli
from lifecycle.ledger import Ledger
from lifecycle.study import DEFAULT

REGEX, BASE, SEED1, SEED3 = "regex-r0", "base-b1", "lora-c2-s1", "lora-c2-s3"
APPROVED = [{"state": "approved", "user": {"login": "joao"}, "comment": "ok"}]
REJECTED = [{"state": "rejected", "user": {"login": "joao"}, "comment": "too slow"}]


class Repo:
    """A small registry in its own git repository, with the real study."""

    def __init__(self, root):
        self.root = root
        self.ledger = root.parent / "decisions.jsonl"
        self.ledger.write_text("")
        shutil.copytree(REPO / "gates", root / "gates")
        (root / "registry/candidates").mkdir(parents=True)
        (root / "registry/candidates/.gitkeep").touch()
        (root / "README.md").write_text("registry\n")
        self.git("init", "-q", "-b", "main")
        (root / ".git/info/exclude").write_text("third_party\n")
        (root / "third_party").mkdir()
        (root / "third_party/rail-extract-lora").symlink_to(DEFAULT)
        self.commit()

    def git(self, *args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        done = subprocess.run(
            ["git", "-C", self.root, *identity, *args], check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    def commit(self):
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "change")

    def path(self, cid):
        return self.root / f"registry/candidates/{cid}.yaml"

    def add(self, *cids, **changes):
        for cid in cids:
            fields = yaml.safe_load((EXAMPLES / f"{cid}.yaml").read_text()) | changes
            self.path(cid).write_text(yaml.safe_dump(fields))
        self.commit()

    def run(self, command, *args):
        return cli.main(
            [command, *args, "--repo", str(self.root), "--ledger-file", str(self.ledger)]
        )

    def check_pr(self):
        return self.run("check-pr", "--base", "HEAD^1")

    def decisions(self):
        return Ledger.parse(self.ledger.read_text()).decisions


@pytest.fixture
def github(tmp_path, monkeypatch):
    """The two files GitHub gives a step, as a function that reads them."""
    files = {}
    for name in ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT"):
        files[name] = tmp_path / name
        files[name].touch()
        monkeypatch.setenv(name, str(files[name]))
    return lambda name: files[f"GITHUB_{name}"].read_text()


@pytest.fixture
def repo(tmp_path, github):
    return Repo(tmp_path / "repo")


@pytest.fixture
def started(repo):
    """Regex is the champion."""
    repo.add(REGEX)
    assert repo.run("record", "bootstrap", "--candidate", REGEX, "--expected-champion", "") == 0
    return repo


@pytest.fixture
def reviews(tmp_path):
    def write(content):
        path = tmp_path / "reviews.json"
        path.write_text(json.dumps(content))
        return str(path)

    return write


# ------------------------------------------------------------------ pull requests


def test_refused_candidate_exits_zero(started, github):
    started.add(BASE)
    assert started.check_pr() == 0
    summary = github("STEP_SUMMARY")
    assert "REFUSED" in summary
    for rule in ("f1_gain", "schema_valid"):
        assert f"| `{rule}` | **failed** |" in summary
    assert "| `fidelity` | passed |" in summary


def test_passing_candidate_summary(started, github):
    started.add(SEED1, version=2)
    assert started.check_pr() == 0
    assert "PASSED" in github("STEP_SUMMARY")
    assert "REFUSED" not in github("STEP_SUMMARY")


def test_first_candidate_is_a_bootstrap(repo, github):
    repo.add(REGEX)
    assert repo.check_pr() == 0
    assert "BOOTSTRAP" in github("STEP_SUMMARY")


def test_tampered_candidate_exits_one(started, capsys):
    started.add(BASE, scorer_sha256="0" * 64)
    assert started.check_pr() == 1
    assert "scorer_sha256" in capsys.readouterr().err


def test_new_candidate_must_name_current_study_commit(started, capsys):
    started.add(BASE, study_commit="a" * 40)
    assert started.check_pr() == 1
    assert "study_commit" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["edit", "delete", "rename"])
def test_pr_may_not_edit_a_candidate(started, capsys, change):
    path = started.path(REGEX)
    if change == "edit":
        path.write_text(path.read_text() + "# a comment\n")
    elif change == "delete":
        path.unlink()
    else:
        path.rename(started.path("other"))
    started.commit()
    assert started.check_pr() == 1
    assert "registry/candidates/regex-r0.yaml" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["edit", "delete"])
def test_pr_may_not_edit_a_gate(repo, capsys, change):
    path = repo.root / "gates/v1.yaml"
    if change == "edit":
        path.write_text(path.read_text().replace("0.95", "0.90"))
    else:
        path.unlink()
    repo.commit()
    assert repo.check_pr() == 1
    assert "gates/v1.yaml" in capsys.readouterr().err


@pytest.mark.parametrize("file", ["README.md", "gates/v2.yaml"])
def test_candidate_pr_may_not_touch_other_files(started, capsys, file):
    (started.root / file).write_text("version: v2\n")
    started.add(BASE)
    assert started.check_pr() == 1
    assert file in capsys.readouterr().err


def test_candidate_must_be_a_yaml_file(repo, capsys):
    """The loader reads *.yaml, so another extension would be merged and never evaluated."""
    shutil.copy(EXAMPLES / f"{REGEX}.yaml", repo.root / f"registry/candidates/{REGEX}.yml")
    repo.commit()
    assert repo.check_pr() == 1
    assert "regex-r0.yml" in capsys.readouterr().err


def test_one_candidate_per_pr(started, capsys):
    started.add(BASE, SEED1)
    assert started.check_pr() == 1
    assert "one candidate" in capsys.readouterr().err


def test_candidate_waits_for_the_one_before_it(started, capsys):
    started.add(BASE)
    started.add(SEED1)
    assert started.check_pr() == 1
    assert f"{BASE} has not been decided" in capsys.readouterr().err


def test_pr_without_candidates_passes(repo, github):
    (repo.root / "README.md").write_text("new text\n")
    repo.commit()
    assert repo.check_pr() == 0
    assert "no new candidate" in github("STEP_SUMMARY")


def test_pr_is_compared_with_where_it_branched_off(started):
    """Files that reached `main` after the branch point are not changes of this PR."""
    started.git("switch", "-q", "-c", "topic")
    (started.root / "README.md").write_text("new text\n")
    started.commit()
    started.git("switch", "-q", "main")
    (started.root / "gates/v1.yaml").write_text("changed on main\n")
    started.commit()
    started.git("switch", "-q", "topic")
    assert started.run("check-pr", "--base", "main") == 0


def test_unknown_base_is_an_error(repo, capsys):
    assert repo.run("check-pr", "--base", "nothing") == 1
    assert "nothing" in capsys.readouterr().err


# ------------------------------------------------------------------ evaluate


def outputs(github):
    return dict(line.split("=", 1) for line in github("OUTPUT").splitlines())


def test_evaluate_writes_outputs(started, github):
    started.add(BASE)
    assert started.run("evaluate") == 0
    assert outputs(github) == {"verdict": "refuse", "candidate": BASE, "champion": REGEX}
    assert "REFUSED" in github("STEP_SUMMARY")


def test_evaluate_on_an_empty_ledger(repo, github):
    repo.add(REGEX)
    assert repo.run("evaluate") == 0
    assert outputs(github) == {"verdict": "bootstrap", "candidate": REGEX, "champion": ""}


def test_evaluate_with_nothing_undecided(started, github):
    assert started.run("evaluate") == 0
    assert outputs(github)["verdict"] == "none"


def test_evaluate_a_named_candidate(started, github):
    started.add(BASE, SEED1)
    assert started.run("evaluate", "--candidate", SEED1) == 0
    assert outputs(github)["candidate"] == SEED1


def test_newest_gate_is_used(started, github):
    """v10 comes after v9."""
    text = (REPO / "gates/v1.yaml").read_text()
    for v in ("v9", "v10"):
        (started.root / f"gates/{v}.yaml").write_text(text.replace("version: v1", f"version: {v}"))
    started.add(BASE)
    assert started.run("evaluate") == 0
    assert "gate v10" in github("STEP_SUMMARY")


# ------------------------------------------------------------------ record and roll back


def record(repo, kind, cid, champion, *args):
    return repo.run("record", kind, "--candidate", cid, "--expected-champion", champion, *args)


def test_record_appends_one_decision(started, reviews):
    started.add(SEED1, version=2)
    before = started.ledger.read_text()
    facts = ["--pr", "4", "--run-url", "https://example.invalid/1", "--reviews", reviews(APPROVED)]
    assert record(started, "promote", SEED1, REGEX, *facts) == 0
    assert started.ledger.read_text().startswith(before)
    d = started.decisions()[-1]
    assert (d.kind, d.champion_after, d.approver, d.pr) == ("promoted", SEED1, "joao", 4)
    assert d.run_url == "https://example.invalid/1"
    assert d.main_commit == started.git("rev-parse", "HEAD")


def test_record_refuse_needs_no_review(started):
    started.add(BASE)
    assert record(started, "refuse", BASE, REGEX) == 0
    assert (started.decisions()[-1].kind, started.decisions()[-1].approver) == ("refused", None)


@pytest.mark.parametrize("champion", ["", SEED3])
def test_record_with_a_stale_champion_changes_nothing(started, champion):
    started.add(BASE)
    before = started.ledger.read_text()
    assert record(started, "refuse", BASE, champion) == 1
    assert started.ledger.read_text() == before


@pytest.mark.parametrize("content", [[], REJECTED, APPROVED + REJECTED])
def test_promotion_needs_an_approval(started, reviews, content, capsys):
    started.add(SEED1, version=2)
    before = started.ledger.read_text()
    assert record(started, "promote", SEED1, REGEX, "--reviews", reviews(content)) == 1
    assert "approved" in capsys.readouterr().err
    assert started.ledger.read_text() == before


def test_decline_records_the_reviewer_and_the_comment(started, reviews):
    started.add(SEED1, version=2)
    assert record(started, "decline", SEED1, REGEX, "--reviews", reviews(REJECTED)) == 0
    d = started.decisions()[-1]
    assert (d.kind, d.approver, d.reason) == ("declined", "joao", "too slow")
    assert d.champion_after == REGEX


def test_decline_without_a_comment(started, reviews):
    started.add(SEED1, version=2)
    silent = [REJECTED[0] | {"comment": ""}]
    assert record(started, "decline", SEED1, REGEX, "--reviews", reviews(silent)) == 0
    assert started.decisions()[-1].reason == "rejected without a comment"


@pytest.mark.parametrize("content", [[], APPROVED, APPROVED + REJECTED])
def test_a_crash_is_not_a_decline(started, reviews, content):
    """The promote job also fails when it crashes after an approval."""
    started.add(SEED1, version=2)
    assert record(started, "decline", SEED1, REGEX, "--reviews", reviews(content)) == 1
    assert len(started.decisions()) == 1


def test_decline_needs_the_reviews(started):
    started.add(SEED1, version=2)
    assert record(started, "decline", SEED1, REGEX) == 1


def test_rollback_and_restore(started, reviews):
    started.add(SEED1, version=2)
    record(started, "promote", SEED1, REGEX)
    approved = ["--reviews", reviews(APPROVED)]
    assert started.run("rollback", "--to", REGEX, "--reason", "wrong 'units'", *approved) == 0
    d = started.decisions()[-1]
    assert (d.kind, d.champion_after, d.reason) == ("rollback", REGEX, "wrong 'units'")
    assert d.approver == "joao"
    assert started.run("rollback", "--to", SEED1, "--reason", "fixed") == 0
    assert started.decisions()[-1].champion_after == SEED1


@pytest.mark.parametrize("to, reason", [(REGEX, " "), (BASE, "why not")])
def test_rollback_refused(started, to, reason):
    started.add(BASE, SEED1)
    record(started, "refuse", BASE, REGEX)
    record(started, "promote", SEED1, REGEX)
    before = started.ledger.read_text()
    assert started.run("rollback", "--to", to, "--reason", reason) == 1
    assert started.ledger.read_text() == before


@pytest.mark.parametrize(
    "command",
    [
        ["record", "refuse", "--candidate", BASE, "--expected-champion", REGEX],
        ["rollback", "--to", REGEX, "--reason", "x"],
    ],
)
def test_record_refuses_a_git_ref(repo, command):
    with pytest.raises(SystemExit) as e:
        cli.main([*command, "--repo", str(repo.root), "--ledger-ref", "origin/ledger"])
    assert e.value.code == 2


def test_missing_ledger_file_is_not_an_empty_ledger(repo, capsys):
    repo.add(REGEX)
    repo.ledger.unlink()
    assert record(repo, "bootstrap", REGEX, "") == 1
    assert "decisions.jsonl" in capsys.readouterr().err
    assert not repo.ledger.exists()


# ------------------------------------------------------------------ rebuild, check, verify


def test_rebuild_then_check(started, tmp_path, capsys):
    uri = ["--mlflow-uri", f"sqlite:///{tmp_path}/mlflow.db"]
    assert started.run("check", *uri) == 1
    assert "version 1 is missing" in capsys.readouterr().err
    assert started.run("rebuild", *uri) == 0
    assert started.run("check", *uri) == 0


def test_verify_replays_the_ledger(started, context, capsys):
    started.add(BASE)
    assert record(started, "refuse", BASE, REGEX) == 0
    assert started.run("verify") == 0
    text = started.ledger.read_text()
    assert '"rate":0.92' in text
    started.ledger.write_text(text.replace('"rate":0.92', '"rate":0.93'))
    assert started.run("verify") == 1
    assert "schema_valid" in capsys.readouterr().err


def test_verify_refuses_a_gate_edited_after_a_decision(started, capsys):
    """Thresholds are not in the ledger, so a looser gate would still replay "as recorded"."""
    started.add(BASE)
    assert record(started, "refuse", BASE, REGEX) == 0
    gate = started.root / "gates/v1.yaml"
    gate.write_text(gate.read_text().replace("max_increase: 0.03", "max_increase: 0.05"))
    started.commit()
    assert started.run("verify") == 1
    err = capsys.readouterr().err
    assert "gates/v1.yaml" in err and "decision 2" in err


def test_reads_the_ledger_branch(repo, tmp_path, capsys):
    """The default is origin/ledger, and a clone without it is an error."""
    assert cli.main(["verify", "--repo", str(repo.root)]) == 1
    assert "git fetch origin ledger" in capsys.readouterr().err


def test_online_passes_the_fetcher(started, monkeypatch, capsys):
    """Without --online nothing is downloaded; with it, the adapter's bytes are hashed."""
    monkeypatch.setattr(cli, "hf_fetcher", lambda adapter: iter([b"not the adapter"]))
    started.add(SEED1, version=2)
    assert started.run("evaluate") == 0
    assert started.run("evaluate", "--online") == 1
    assert "downloaded adapter" in capsys.readouterr().err
