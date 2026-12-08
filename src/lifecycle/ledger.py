"""The decision ledger: one JSON line per decision, append-only, on its own git branch.

Each line holds the hash of the line before it, so editing or removing an earlier line is detected.
The hash cannot protect the last line, or stop someone from rewriting the whole file; the branch
blocks force-pushes for that.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, ValidationError

from lifecycle.candidate import Commit, Sha256, Strict
from lifecycle.errors import LedgerError

FILE = "decisions.jsonl"
START = "0" * 64
MOVES = ("bootstrap", "promoted", "rollback")


class RuleResult(Strict):
    rule: str
    passed: bool
    detail: str
    values: dict[str, float]


class Decision(Strict):
    seq: int
    kind: Literal["bootstrap", "refused", "promoted", "declined", "rollback"]
    candidate: str
    candidate_sha256: Sha256
    champion_before: str | None
    champion_after: str
    gate: str | None
    rules: list[RuleResult]
    reason: str
    main_commit: Commit
    pr: int | None
    run_url: str | None
    approver: str | None
    time: AwareDatetime
    prev_sha256: Sha256


@dataclass(frozen=True)
class Ledger:
    decisions: tuple[Decision, ...] = ()
    lines: tuple[str, ...] = ()

    @classmethod
    def parse(cls, text: str) -> Ledger:
        ledger = cls()
        # Not splitlines(): it also splits on characters that are legal inside a JSON string.
        *lines, rest = text.split("\n")
        for number, line in enumerate(lines, 1):
            try:
                decision = Decision.model_validate_json(line)
            except ValidationError as e:
                raise LedgerError(f"{FILE} line {number} is not a valid decision: {e}") from None
            ledger = ledger._add(decision, line)
        if rest:
            raise LedgerError(f"{FILE} line {len(lines) + 1} is incomplete")
        return ledger

    def dump(self) -> str:
        return "".join(f"{line}\n" for line in self.lines)

    def append(self, decision: Decision) -> Ledger:
        return self._add(decision, decision.model_dump_json())

    def head_sha256(self) -> str:
        """What the next decision must store as `prev_sha256`."""
        return hashlib.sha256(self.lines[-1].encode()).hexdigest() if self.lines else START

    def champion(self) -> str | None:
        return self.decisions[-1].champion_after if self.decisions else None

    def former_champions(self) -> set[str]:
        return {d.champion_after for d in self.decisions} - {self.champion()}

    def decided(self) -> set[str]:
        return {d.candidate for d in self.decisions if d.kind != "rollback"}

    def _add(self, d: Decision, line: str) -> Ledger:
        number = len(self.decisions) + 1
        if problem := self._problem(d, number):
            raise LedgerError(f"{FILE} line {number}: {problem}")
        return Ledger((*self.decisions, d), (*self.lines, line))

    def _problem(self, d: Decision, number: int) -> str | None:
        champion = self.champion()
        if d.seq != number:
            return f"has seq {d.seq}; a line was removed, added or moved"
        if d.prev_sha256 != self.head_sha256():
            return f"does not follow from line {number - 1}, which was changed"
        if d.champion_before != champion:
            return f"says the champion was {d.champion_before}, but it was {champion}"
        if (d.kind == "bootstrap") != (champion is None):
            return "bootstrap must be the first decision, and only the first"
        if d.champion_after != (d.candidate if d.kind in MOVES else champion):
            return f"a {d.kind} decision cannot make {d.champion_after} the champion"
        if d.kind != "rollback" and d.candidate in self.decided():
            return f"{d.candidate} was already decided"
        if d.kind == "rollback" and d.candidate not in self.former_champions():
            return f"cannot roll back to {d.candidate}, which is not a former champion"
        if d.kind == "rollback" and not d.reason.strip():
            return "a rollback needs a reason"
        return None


def read_ref(repo: Path, ref: str = "origin/ledger") -> Ledger:
    """The ledger as committed on `ref`. A missing branch is an error, never an empty ledger."""

    def git(*args: str) -> subprocess.CompletedProcess[bytes]:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)

    if git("rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}").returncode:
        raise LedgerError(
            f"the ledger branch {ref} is not in this clone. "
            "Run: git fetch origin ledger:refs/remotes/origin/ledger"
        )
    shown = git("show", "--end-of-options", f"{ref}:{FILE}")
    if shown.returncode:
        raise LedgerError(f"{ref} has no {FILE}: {shown.stderr.decode().strip()}")
    return Ledger.parse(shown.stdout.decode("utf-8"))
