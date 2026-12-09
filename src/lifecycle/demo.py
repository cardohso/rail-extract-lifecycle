"""The worked example: every way the champion can change, on a ledger and database of its own.

It uses the five example candidates and never touches `registry/` or the real ledger. Nobody
approves anything here: promotions record no approver, unlike the ones CI makes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lifecycle import decide
from lifecycle.decide import Context, Meta
from lifecycle.errors import DriftError
from lifecycle.ledger import Ledger

EXAMPLES = "examples/candidates"
LEDGER = "decisions.jsonl"
DATABASE = "mlflow.db"
ROLLBACK = (
    "demo: suppose seed 1 gave wrong answers in use; return to the regex baseline while it is "
    "checked"
)
RESTORE = "demo: the check cleared seed 1; restore it"

# (what happens, candidate or rollback target, expected kind, expected champion afterwards)
PLAN = [
    ("add", "regex-r0", "bootstrap", "regex-r0"),
    ("add", "base-b1", "refused", "regex-r0"),
    ("add", "lora-c2-s1", "promoted", "lora-c2-s1"),
    ("add", "lora-c2-s3", "refused", "lora-c2-s1"),
    ("add", "lora-c2-s1-4bit", "refused", "lora-c2-s1"),
    ("roll back to", "regex-r0", "rollback", "regex-r0"),
    ("restore", "lora-c2-s1", "rollback", "lora-c2-s1"),
]


@dataclass(frozen=True)
class Step:
    action: str
    expected_kind: str
    kind: str
    expected_champion: str
    champion: str
    reason: str

    @property
    def ok(self) -> bool:
        return (self.kind, self.champion) == (self.expected_kind, self.expected_champion)


def run_demo(workdir: Path, repo: Path = Path(".")) -> list[Step]:
    """Run the plan, save the ledger and an MLflow database in `workdir`, and check that MLflow
    matches the ledger."""
    from lifecycle import registry  # MLflow takes seconds to import
    from lifecycle.cli import build_context

    ctx = build_context(repo, repo / EXAMPLES)
    ledger, steps = Ledger(), []
    for action, cid, expected_kind, expected_champion in PLAN:
        ledger = _decide(ctx, ledger, action, cid)
        last = ledger.decisions[-1]
        steps.append(
            Step(
                f"{action} {cid}",
                expected_kind,
                last.kind,
                expected_champion,
                last.champion_after,
                last.reason,
            )
        )
    (workdir / LEDGER).write_text(ledger.dump(), encoding="utf-8")
    uri = f"sqlite:///{workdir / DATABASE}"
    registry.rebuild(ctx, ledger, uri)
    if found := registry.check(ctx, ledger, uri):
        raise DriftError("MLflow differs from the demo ledger: " + "; ".join(found))
    return steps


def _decide(ctx: Context, ledger: Ledger, action: str, cid: str) -> Ledger:
    if action == "roll back to":
        return decide.rollback(ctx, ledger, cid, ROLLBACK, Meta())
    if action == "restore":
        return decide.rollback(ctx, ledger, cid, RESTORE, Meta())
    result = decide.evaluate(ctx, ledger, cid)
    record = {"bootstrap": decide.bootstrap, "pass": decide.promote, "refuse": decide.refuse}
    return record[result.verdict](ctx, ledger, cid, result.champion, Meta())


def table(steps: list[Step]) -> str:
    rows = ["| Step | Expected | Actual | Champion after | | Reason |", "|---|---|---|---|---|---|"]
    for s in steps:
        champion = s.champion if s.ok else f"{s.champion} (expected {s.expected_champion})"
        mark = "ok" if s.ok else "**DIFFERENT**"
        cells = [s.action, s.expected_kind, s.kind, champion, mark, s.reason]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)
