"""Every way the champion can change, and the replay that checks past decisions.

These functions take a ledger and return a new one. They write nothing: the caller saves the result,
and git accepts it only if nobody else wrote first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from rail_extract.analysis import load_groups

from lifecycle.candidate import Candidate
from lifecycle.errors import LedgerError, LifecycleError, StaleChampion, VerificationError
from lifecycle.gate import Gate, run_gate
from lifecycle.ledger import Decision, Ledger, RuleResult
from lifecycle.scoring import score
from lifecycle.study import Study
from lifecycle.verify import AdapterFetcher, verify_candidate

Verdict = Literal["bootstrap", "pass", "refuse"]


@dataclass(frozen=True)
class Context:
    """What a decision is based on: the state of `main` and the pinned study."""

    study: Study
    candidates: dict[str, Candidate]
    shas: dict[str, str]
    gates_dir: Path
    gate: Gate
    main_commit: str
    now: Callable[[], datetime]
    fetch: AdapterFetcher | None


@dataclass(frozen=True)
class Meta:
    """Where a decision was made, and who approved it."""

    pr: int | None = None
    run_url: str | None = None
    approver: str | None = None


@dataclass(frozen=True)
class Evaluation:
    candidate: str
    verdict: Verdict
    champion: str | None
    rules: list[RuleResult]


def next_undecided(ctx: Context, ledger: Ledger) -> str | None:
    waiting = [c for c in ctx.candidates.values() if c.id not in ledger.decided()]
    return min(waiting, key=lambda c: c.version).id if waiting else None


def evaluate(ctx: Context, ledger: Ledger, cid: str) -> Evaluation:
    """Verify the candidate and the champion, score both now, and run the gate."""
    candidate = _candidate(ctx, cid)
    if cid in ledger.decided():
        raise LedgerError(f"{cid} was already decided")
    verify_candidate(candidate, ctx.study, ctx.fetch)
    champion = ledger.champion()
    if champion is None:
        return Evaluation(cid, "bootstrap", None, [])
    verify_registered(ctx, ledger, champion)
    rules = _gate(ctx, ctx.gate, cid, champion)
    return Evaluation(cid, "pass" if all(r.passed for r in rules) else "refuse", champion, rules)


def bootstrap(
    ctx: Context, ledger: Ledger, cid: str, expected_champion: str | None, meta: Meta
) -> Ledger:
    _evaluate_for("bootstrap", ctx, ledger, cid, expected_champion)
    reason = "first champion; there was no model to compare with"
    return _append(ctx, ledger, "bootstrap", cid, reason, meta)


def promote(
    ctx: Context, ledger: Ledger, cid: str, expected_champion: str | None, meta: Meta
) -> Ledger:
    """Reruns the gate, so no caller can skip it."""
    result = _evaluate_for("pass", ctx, ledger, cid, expected_champion)
    reason = f"passed every rule of gate {ctx.gate.version}"
    return _append(ctx, ledger, "promoted", cid, reason, meta, result.rules)


def refuse(
    ctx: Context, ledger: Ledger, cid: str, expected_champion: str | None, meta: Meta
) -> Ledger:
    result = _evaluate_for("refuse", ctx, ledger, cid, expected_champion)
    reason = "failed: " + ", ".join(r.rule for r in result.rules if not r.passed)
    return _append(ctx, ledger, "refused", cid, reason, meta, result.rules)


def decline(
    ctx: Context,
    ledger: Ledger,
    cid: str,
    expected_champion: str | None,
    meta: Meta,
    reason: str,
) -> Ledger:
    """The gate passed, but the reviewer said no."""
    if not reason.strip():
        raise LifecycleError("declining a candidate needs a reason")
    result = _evaluate_for("pass", ctx, ledger, cid, expected_champion)
    return _append(ctx, ledger, "declined", cid, reason, meta, result.rules)


def rollback(ctx: Context, ledger: Ledger, to: str, reason: str, meta: Meta) -> Ledger:
    """Return to a former champion. The gate is not run: the target already passed it, or was the
    bootstrap. The ledger rejects any other target, and a blank reason."""
    after = _append(ctx, ledger, "rollback", to, reason, meta)
    verify_registered(ctx, ledger, to)
    return after


def replay(ctx: Context, ledger: Ledger) -> list[str]:
    """Recompute every gated decision and list what differs from the record."""
    differences = []
    for d in ledger.decisions:
        try:
            verify_registered(ctx, ledger, d.candidate)
            found = _replay_one(ctx, d)
        except LifecycleError as e:
            found = [str(e)]
        differences += [f"decision {d.seq} ({d.kind} {d.candidate}): {x}" for x in found]
    return differences


def _replay_one(ctx: Context, d: Decision) -> list[str]:
    if d.kind in ("bootstrap", "rollback"):
        return ["has gate results, but this kind has no gate"] if d.gate or d.rules else []
    if d.gate is None or d.champion_before is None:
        return ["has no gate"]
    gate = Gate.load(ctx.gates_dir / f"{d.gate}.yaml")
    rules = _gate(ctx, gate, d.candidate, d.champion_before)
    found = []
    if all(r.passed for r in rules) == (d.kind == "refused"):
        found.append(f"the gate does not support this decision: {_summary(rules)}")
    recorded = {r.rule: _comparable(r) for r in d.rules}
    recomputed = {r.rule: _comparable(r) for r in rules}
    found += [
        f"{rule}: recorded {recorded.get(rule)}, recomputed {recomputed.get(rule)}"
        for rule in sorted(recorded.keys() | recomputed.keys())
        if recorded.get(rule) != recomputed.get(rule)
    ]
    return found


def _comparable(r: RuleResult) -> tuple[bool, dict[str, float]]:
    """Six decimals: more than any decision needs, and the same on every platform."""
    return r.passed, {k: round(v, 6) for k, v in r.values.items()}


def _summary(rules: list[RuleResult]) -> str:
    return ", ".join(f"{r.rule} {'passed' if r.passed else 'failed'}" for r in rules)


def _candidate(ctx: Context, cid: str) -> Candidate:
    if cid not in ctx.candidates:
        raise LifecycleError(f"there is no candidate {cid}")
    return ctx.candidates[cid]


def verify_registered(ctx: Context, ledger: Ledger, cid: str) -> None:
    """A model that is already in the registry. Its files must still match, and if it was decided,
    its candidate file must be the one that was decided on."""
    candidate = _candidate(ctx, cid)
    if any(d.candidate_sha256 != ctx.shas[cid] for d in ledger.decisions if d.candidate == cid):
        raise VerificationError(f"the candidate file of {cid} was changed after its decision")
    verify_candidate(candidate, ctx.study, ctx.fetch, any_commit=True)


def _gate(ctx: Context, gate: Gate, cid: str, champion: str) -> list[RuleResult]:
    new, old = (score(_candidate(ctx, x), ctx.study) for x in (cid, champion))
    return run_gate(gate, new, old, load_groups(ctx.study.root))


def _evaluate_for(
    needed: Verdict, ctx: Context, ledger: Ledger, cid: str, expected_champion: str | None
) -> Evaluation:
    """Evaluate against the champion as it is now, and insist on the verdict the caller needs."""
    if cid in ledger.decided():  # first, so that re-running a finished job says what happened
        raise LedgerError(f"{cid} was already decided")
    if ledger.champion() != expected_champion:
        raise StaleChampion(
            f"{cid} was evaluated against {expected_champion}, "
            f"but the champion is now {ledger.champion()}. Evaluate it again."
        )
    result = evaluate(ctx, ledger, cid)
    if result.verdict != needed:
        raise LifecycleError(
            f"{cid}: this needs the verdict '{needed}', but it is '{result.verdict}'. "
            f"{_summary(result.rules)}"
        )
    return result


def _append(
    ctx: Context,
    ledger: Ledger,
    kind: Literal["bootstrap", "refused", "promoted", "declined", "rollback"],
    cid: str,
    reason: str,
    meta: Meta,
    rules: list[RuleResult] | None = None,
) -> Ledger:
    _candidate(ctx, cid)
    moves = kind in ("bootstrap", "promoted", "rollback")
    champion = ledger.champion()
    return ledger.append(
        Decision(
            seq=len(ledger.decisions) + 1,
            kind=kind,
            candidate=cid,
            candidate_sha256=ctx.shas[cid],
            champion_before=champion,
            champion_after=cid if moves or champion is None else champion,
            gate=ctx.gate.version if rules else None,
            rules=rules or [],
            reason=reason,
            main_commit=ctx.main_commit,
            pr=meta.pr,
            run_url=meta.run_url,
            approver=meta.approver,
            time=ctx.now(),
            prev_sha256=ledger.head_sha256(),
        )
    )
