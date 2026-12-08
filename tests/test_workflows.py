"""The permission rules of the workflows, read from the files, and the two scripts they call."""

import json
import re
import subprocess

import pytest
import yaml

from conftest import REPO

FILES = sorted((REPO / ".github/workflows").glob("*.y*ml"))
WORKFLOWS = {p.stem: yaml.load(p.read_text(), yaml.BaseLoader) for p in FILES}
JOBS = {(w, j): job for w, flow in WORKFLOWS.items() for j, job in flow["jobs"].items()}
STEPS = [(w, j, step) for (w, j), job in JOBS.items() for step in job["steps"]]
WRITERS = {
    ("decide", "refuse"),
    ("decide", "promote"),
    ("decide", "decline"),
    ("rollback", "rollback"),
}


def test_the_workflows_exist():
    assert set(WORKFLOWS) == {"ci", "candidate", "decide", "rollback"}


def test_actions_are_pinned_by_sha():
    used = [step["uses"] for _, _, step in STEPS if "uses" in step]
    assert used
    assert [u for u in used if not re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", u)] == []


def test_default_permission_is_read():
    assert {w: f["permissions"] for w, f in WORKFLOWS.items()} == {
        w: {"contents": "read"} for w in WORKFLOWS
    }


def test_only_the_known_jobs_can_write():
    writers = {
        key
        for key, job in JOBS.items()
        if job.get("permissions") == "write-all"
        or "write" in dict(job.get("permissions", {})).values()
    }
    assert writers == WRITERS
    for key in WRITERS:
        granted = JOBS[key]["permissions"]
        assert [k for k, v in granted.items() if v == "write"] == ["contents"]


def test_pull_request_code_never_gets_a_write_token():
    for name, flow in WORKFLOWS.items():
        assert not {"pull_request_target", "workflow_run", "issue_comment"} & set(flow["on"])
        if "pull_request" in flow["on"]:
            assert not {w for w, _ in WRITERS} & {name}


def test_candidate_check_always_starts():
    """It is a required check. With a path filter it would never report, and block other PRs."""
    assert WORKFLOWS["candidate"]["on"] == {"pull_request": ""}


def test_moving_the_champion_needs_the_environment():
    for key in (("decide", "promote"), ("rollback", "rollback")):
        assert JOBS[key]["environment"] == "promotion"


def test_every_job_that_records_passes_the_reviews():
    for key in WRITERS - {("decide", "refuse")}:
        commands = " ".join(s.get("run", "") for s in JOBS[key]["steps"])
        assert "--reviews" in commands


def test_writers_run_only_from_main_and_wait_in_one_queue():
    for key in WRITERS:
        assert "github.ref == 'refs/heads/main'" in JOBS[key]["if"]
        assert JOBS[key]["concurrency"] == {
            "group": "ledger",
            "queue": "max",
            "cancel-in-progress": "false",
        }


def test_no_text_is_pasted_into_shell_code():
    """Inputs and event fields can hold shell code. They reach scripts as variables."""
    assert [(w, j) for w, j, step in STEPS if "${{" in step.get("run", "")] == []


def test_checkouts_do_not_keep_the_token():
    for _, _, step in STEPS:
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] == "false"


def test_the_write_token_is_given_only_to_the_push():
    """The Python code and its dependencies never see a token that can write."""
    for key in WRITERS:
        job = JOBS[key]
        assert "env" not in job and "env" not in WORKFLOWS[key[0]]
        with_token = [s for s in job["steps"] if "github.token" in json.dumps(s)]
        for step in with_token:
            assert "lifecycle" not in step["run"]
        assert "scripts/push_ledger.sh" in with_token[-1]["run"]


def test_write_jobs_use_no_cache():
    for key in WRITERS:
        for step in JOBS[key]["steps"]:
            if "setup-uv" in step.get("uses", ""):
                assert step["with"]["enable-cache"] == "false"


# ------------------------------------------------------------------ scripts


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", "-C", repo, *identity, *args], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def script(name, cwd, *args):
    return subprocess.run(
        ["bash", REPO / "scripts" / name, *args], cwd=cwd, capture_output=True, text=True
    )


@pytest.fixture
def remote(tmp_path):
    path = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "ledger", path], check=True)
    first = clone(path, tmp_path / "first")
    (first / "decisions.jsonl").write_text("")
    git(first, "add", "-A")
    git(first, "commit", "-q", "-m", "start")
    git(first, "push", "-q", "origin", "HEAD:ledger")
    return path


def clone(remote, to):
    subprocess.run(["git", "clone", "-q", remote, to], check=True, capture_output=True)
    return to


def decided(checkout, seq, candidate):
    with (checkout / "decisions.jsonl").open("a") as f:
        f.write(json.dumps({"seq": seq, "kind": "refused", "candidate": candidate}) + "\n")


def test_push_ledger_pushes_one_commit(remote, tmp_path):
    ledger = clone(remote, tmp_path / "ledger")
    decided(ledger, 1, "base-b1")
    done = script("push_ledger.sh", tmp_path, "ledger")
    assert done.returncode == 0, done.stderr
    assert git(remote, "log", "--format=%s", "ledger") == "Decision 1: refused base-b1\nstart"
    assert "github-actions[bot]" in git(remote, "log", "-1", "--format=%an", "ledger")


def test_push_ledger_does_not_retry_or_force(remote, tmp_path):
    one, two = (clone(remote, tmp_path / name) for name in ("one", "two"))
    decided(one, 1, "base-b1")
    decided(two, 1, "lora-c2-s1")
    assert script("push_ledger.sh", tmp_path, "one").returncode == 0
    assert script("push_ledger.sh", tmp_path, "two").returncode != 0
    assert git(remote, "log", "--format=%s", "ledger") == "Decision 1: refused base-b1\nstart"


def test_push_ledger_needs_a_new_decision(remote, tmp_path):
    clone(remote, tmp_path / "ledger")
    assert script("push_ledger.sh", tmp_path, "ledger").returncode != 0


def test_push_ledger_commits_only_the_ledger(remote, tmp_path):
    ledger = clone(remote, tmp_path / "ledger")
    decided(ledger, 1, "base-b1")
    (ledger / "stray.txt").write_text("x")
    assert script("push_ledger.sh", tmp_path, "ledger").returncode == 0
    assert git(remote, "ls-tree", "--name-only", "ledger") == "decisions.jsonl"


@pytest.fixture
def main_clone(tmp_path):
    """A run's checkout of `main`, and a second clone that can move `main` on."""
    path = tmp_path / "main.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", path], check=True)
    other = clone(path, tmp_path / "other")
    (other / "gates").mkdir()
    (other / "gates/v1.yaml").write_text("version: v1\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "start")
    git(other, "push", "-q", "origin", "HEAD:main")
    return clone(path, tmp_path / "run"), other


@pytest.mark.parametrize(
    "file, accepted",
    [("README.md", True), ("gates/v2.yaml", False), ("src/lifecycle/gate.py", False)],
)
def test_an_old_run_cannot_decide_under_old_rules(main_clone, file, accepted):
    run, other = main_clone
    assert script("require_current_main.sh", run).returncode == 0
    (other / file).parent.mkdir(parents=True, exist_ok=True)
    (other / file).write_text("new\n")
    git(other, "add", "-A")
    git(other, "commit", "-q", "-m", "later")
    git(other, "push", "-q", "origin", "HEAD:main")
    assert (script("require_current_main.sh", run).returncode == 0) == accepted
