"""Two promotions that start from the same ledger: git lets exactly one of them in."""

import subprocess

import pytest

from lifecycle import decide
from lifecycle.decide import Meta
from lifecycle.errors import StaleChampion
from lifecycle.ledger import FILE, Ledger, read_ref

REGEX, SEED1, SEED3 = "regex-r0", "lora-c2-s1", "lora-c2-s3"


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "-C", repo, *identity, *args], check=True, capture_output=True)


def commit(repo, ledger):
    (repo / FILE).write_text(ledger.dump(), encoding="utf-8")
    git(repo, "add", FILE)
    git(repo, "commit", "-m", "decision")


def test_two_promotions_one_wins(context, tmp_path):
    ctx, meta = context(), Meta()
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "ledger", remote], check=True)
    start = tmp_path / "start"
    subprocess.run(["git", "clone", "-q", remote, start], check=True, capture_output=True)
    commit(start, decide.bootstrap(ctx, Ledger(), REGEX, None, meta))
    git(start, "push", "origin", "HEAD:ledger")

    clones = {}
    for candidate in (SEED1, SEED3):  # both pass the gate against regex
        clone = clones[candidate] = tmp_path / candidate
        subprocess.run(["git", "clone", "-q", remote, clone], check=True)
        commit(clone, decide.promote(ctx, read_ref(clone), candidate, REGEX, meta))

    pushes = {
        c: subprocess.Popen(
            ["git", "-C", path, "push", "-q", "origin", "HEAD:ledger"], stderr=subprocess.DEVNULL
        )
        for c, path in clones.items()
    }
    won = [c for c, push in pushes.items() if push.wait() == 0]
    assert len(won) == 1

    loser = next(c for c in clones if c not in won)
    git(clones[loser], "fetch", "origin")
    now = read_ref(clones[loser])
    assert (len(now.decisions), now.champion()) == (2, won[0])
    with pytest.raises(StaleChampion):
        decide.promote(ctx, now, loser, REGEX, meta)
