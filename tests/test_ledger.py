import json
import subprocess
from datetime import UTC, datetime

import pytest

from lifecycle.errors import LedgerError
from lifecycle.ledger import Decision, Ledger, RuleResult, read_ref

REGEX, BASE, SEED1 = "regex-r0", "base-b1", "lora-c2-s1"


def add(ledger, kind, candidate, after, **fields):
    """Append a decision that is valid unless `fields` says otherwise."""
    values = {
        "seq": len(ledger.decisions) + 1,
        "kind": kind,
        "candidate": candidate,
        "candidate_sha256": "a" * 64,
        "champion_before": ledger.champion(),
        "champion_after": after,
        "gate": None if kind in ("bootstrap", "rollback") else "v1",
        "rules": [RuleResult(rule="f1_gain", passed=True, detail="ok", values={"low": 0.202})],
        "reason": "a reason",
        "main_commit": "b" * 40,
        "pr": 1,
        "run_url": "https://example.invalid/run/1",
        "approver": "someone",
        "time": datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
        "prev_sha256": ledger.head_sha256(),
    }
    return ledger.append(Decision(**(values | fields)))


@pytest.fixture
def ledger():
    """Bootstrap, refusal, promotion, rollback."""
    x = add(Ledger.parse(""), "bootstrap", REGEX, REGEX)
    x = add(x, "refused", BASE, REGEX)
    x = add(x, "promoted", SEED1, SEED1)
    return add(x, "rollback", REGEX, REGEX)


def test_empty_ledger():
    x = Ledger.parse("")
    assert x.champion() is None
    assert x.decided() == set()
    assert x.dump() == ""


def test_round_trip(ledger):
    again = Ledger.parse(ledger.dump())
    assert again.decisions == ledger.decisions
    assert again.dump() == ledger.dump()


def test_champion_follows_decisions():
    x = add(Ledger.parse(""), "bootstrap", REGEX, REGEX)
    assert x.champion() == REGEX
    x = add(x, "refused", BASE, REGEX)
    assert x.champion() == REGEX
    x = add(x, "promoted", SEED1, SEED1)
    assert (x.champion(), x.former_champions()) == (SEED1, {REGEX})
    x = add(x, "rollback", REGEX, REGEX)
    assert (x.champion(), x.former_champions()) == (REGEX, {SEED1})
    assert x.decided() == {REGEX, BASE, SEED1}


def test_append_leaves_the_old_ledger_alone(ledger):
    add(ledger, "rollback", SEED1, SEED1)
    assert len(ledger.decisions) == 4


def test_reason_with_unusual_line_breaks_survives():
    x = add(Ledger.parse(""), "bootstrap", REGEX, REGEX, reason="one two\nthree ção")
    assert Ledger.parse(x.dump()).decisions[0].reason == "one two\nthree ção"


def test_edited_line_detected(ledger):
    lines = ledger.dump().split("\n")
    lines[1] = lines[1].replace("a reason", "another reason")
    with pytest.raises(LedgerError, match="line 2"):
        Ledger.parse("\n".join(lines))


def test_removed_line_detected(ledger):
    lines = ledger.dump().split("\n")
    del lines[1]
    with pytest.raises(LedgerError, match="line 2"):
        Ledger.parse("\n".join(lines))


@pytest.mark.parametrize("damage", [lambda t: t[:-20], lambda t: t[:-1], lambda t: t + "\n"])
def test_truncated_or_padded_file_detected(ledger, damage):
    with pytest.raises(LedgerError, match="line"):
        Ledger.parse(damage(ledger.dump()))


def test_unknown_field_detected(ledger):
    first = json.loads(ledger.dump().split("\n")[0]) | {"note": "x"}
    with pytest.raises(LedgerError, match="note"):
        Ledger.parse(json.dumps(first) + "\n")


@pytest.mark.parametrize(
    ("kind", "candidate", "after", "fields"),
    [
        ("promoted", "x", "x", {"champion_before": SEED1}),  # not the current champion
        ("promoted", "x", REGEX, {}),  # promoted, but the champion did not move
        ("refused", "x", "x", {}),  # refused, but the champion moved
        ("declined", "x", "x", {}),
        ("bootstrap", "x", "x", {}),  # the ledger is not empty
        ("refused", BASE, REGEX, {}),  # already decided
        ("promoted", BASE, BASE, {}),
        ("rollback", BASE, BASE, {}),  # never champion
        ("rollback", REGEX, REGEX, {}),  # already champion
        ("rollback", SEED1, SEED1, {"reason": "  "}),
        ("promoted", "x", "x", {"seq": 9}),
        ("promoted", "x", "x", {"prev_sha256": "0" * 64}),
    ],
)
def test_inconsistent_decision_rejected(ledger, kind, candidate, after, fields):
    with pytest.raises(LedgerError, match="line 5"):
        add(ledger, kind, candidate, after, **fields)


@pytest.mark.parametrize("kind", ["refused", "promoted", "declined", "rollback"])
def test_first_decision_must_be_bootstrap(kind):
    with pytest.raises(LedgerError, match="line 1"):
        add(Ledger.parse(""), kind, REGEX, REGEX)


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "-C", repo, *identity, *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "commit", "--allow-empty", "-m", "start")
    return tmp_path


def commit_ledger(repo, text):
    (repo / "decisions.jsonl").write_text(text, encoding="utf-8")
    git(repo, "add", "decisions.jsonl")
    git(repo, "commit", "-m", "ledger")


def test_missing_ref_is_an_error(repo):
    with pytest.raises(LedgerError) as e:
        read_ref(repo)
    assert "git fetch origin ledger:refs/remotes/origin/ledger" in str(e.value)


def test_missing_file_is_an_error(repo):
    with pytest.raises(LedgerError, match="decisions.jsonl"):
        read_ref(repo, "main")


def test_empty_file_is_an_empty_ledger(repo):
    commit_ledger(repo, "")
    assert read_ref(repo, "main").decisions == ()


def test_read_ref_reads_the_commit_not_the_working_tree(repo, ledger):
    commit_ledger(repo, ledger.dump())
    (repo / "decisions.jsonl").write_text("local edit")
    assert read_ref(repo, "main").dump() == ledger.dump()
