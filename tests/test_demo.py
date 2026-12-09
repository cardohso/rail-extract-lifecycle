import subprocess

import pytest

from conftest import REPO
from lifecycle import cli, demo
from lifecycle.ledger import Ledger

KINDS = ["bootstrap", "refused", "promoted", "refused", "refused", "rollback", "rollback"]
CHAMPIONS = [
    "regex-r0",
    "regex-r0",
    "lora-c2-s1",
    "lora-c2-s1",
    "lora-c2-s1",
    "regex-r0",
    "lora-c2-s1",
]


def _status() -> str:
    """Everything git sees in the repo, ignored files included."""
    done = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--ignored", "--", "."],
        capture_output=True,
        text=True,
        check=True,
    )
    return "\n".join(line for line in done.stdout.splitlines() if ".pytest_cache" not in line)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    before = _status()
    workdir = tmp_path_factory.mktemp("demo")
    steps = demo.run_demo(workdir, repo=REPO)
    return steps, workdir, before, _status()


def test_the_seven_steps(run):
    steps, *_ = run
    assert [s.kind for s in steps] == KINDS
    assert [s.champion for s in steps] == CHAMPIONS
    assert all(s.ok for s in steps)


def test_every_step_matches_what_was_expected(run):
    steps, *_ = run
    assert [s.expected_kind for s in steps] == KINDS
    assert [s.expected_champion for s in steps] == CHAMPIONS


def test_rollbacks_carry_a_reason(run):
    steps, *_ = run
    assert all(s.reason.strip() for s in steps[-2:])


def test_the_repo_is_unchanged(run):
    *_, before, after = run
    assert after == before


def test_the_ledger_and_mlflow_are_in_the_workdir(run):
    from lifecycle import registry

    steps, workdir, *_ = run
    ledger = Ledger.parse((workdir / "decisions.jsonl").read_text())
    assert [d.kind for d in ledger.decisions] == KINDS
    ctx = cli.build_context(REPO, REPO / demo.EXAMPLES)
    assert registry.check(ctx, ledger, f"sqlite:///{workdir / 'mlflow.db'}") == []


def test_a_difference_exits_1(monkeypatch, capsys):
    wrong = demo.Step("add base-b1", "refused", "promoted", "regex-r0", "base-b1", "")
    monkeypatch.setattr(demo, "run_demo", lambda workdir, repo: [wrong])
    assert cli.main(["demo"]) == 1
    out = capsys.readouterr().out
    assert "DIFFERENT" in out and "base-b1" in out


def test_all_as_expected_exits_0(monkeypatch, capsys):
    right = demo.Step("add regex-r0", "bootstrap", "bootstrap", "regex-r0", "regex-r0", "")
    monkeypatch.setattr(demo, "run_demo", lambda workdir, repo: [right])
    assert cli.main(["demo"]) == 0
    assert "all 1 steps as expected" in capsys.readouterr().out


def test_keep_saves_the_files(monkeypatch, tmp_path):
    seen = {}

    def fake(workdir, repo):
        seen["workdir"] = workdir
        (workdir / "mlflow.db").write_text("x")
        return []

    monkeypatch.setattr(demo, "run_demo", fake)
    assert cli.main(["demo", "--keep", str(tmp_path / "kept")]) == 0
    assert seen["workdir"] == tmp_path / "kept"
    assert (tmp_path / "kept/mlflow.db").exists()


def test_the_table_shows_each_reason(run):
    steps, *_ = run
    text = demo.table(steps)
    assert "failed: f1_gain" in text and demo.ROLLBACK in text
