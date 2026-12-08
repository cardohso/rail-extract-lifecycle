"""The written gate: four rules, read from a file, applied to a candidate and the champion.

Every rule always runs, so a refusal lists everything that failed.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, ValidationError
from rail_extract import analysis

from lifecycle.candidate import Strict
from lifecycle.errors import LifecycleError
from lifecycle.ledger import RuleResult
from lifecycle.scoring import Scored


class Bootstrap(Strict):
    resamples: Annotated[int, Field(ge=1)]
    seed: int
    units: Annotated[list[Literal["passage", "group"]], Field(min_length=1)]


class F1Gain(Strict):
    lower_bound_above: float


class Fidelity(Strict):
    max_increase: float


class SchemaValid(Strict):
    min_rate: float


class SameData(Strict):
    pass


class Rules(Strict):
    f1_gain: F1Gain
    fidelity: Fidelity
    schema_valid: SchemaValid
    same_data: SameData


class Gate(Strict):
    version: str
    written_after_seeing_scores: bool
    bootstrap: Bootstrap
    rules: Rules

    @classmethod
    def load(cls, path: Path) -> Gate:
        path = Path(path)
        try:
            gate = cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError, ValidationError) as e:
            raise LifecycleError(f"cannot load gate {path.name}: {e}") from None
        if gate.version != path.stem:
            raise LifecycleError(f"{path.name} says it is version {gate.version}")
        return gate


def run_gate(
    gate: Gate, candidate: Scored, champion: Scored, groups: dict[str, str]
) -> list[RuleResult]:
    """`groups` maps a passage id to its section group, for the second bootstrap."""
    return [
        _f1_gain(gate, candidate, champion, groups),
        _fidelity(gate.rules.fidelity, candidate, champion),
        _schema_valid(gate.rules.schema_valid, candidate),
        _same_data(candidate, champion),
    ]


def _f1_gain(gate: Gate, new: Scored, old: Scored, groups: dict[str, str]) -> RuleResult:
    if new.scores.ids != old.scores.ids:
        detail = "not comparable: the two models were scored on different passages"
        return RuleResult(rule="f1_gain", passed=False, detail=detail, values={})
    limit = gate.rules.f1_gain.lower_bound_above
    values: dict[str, float] = {}
    intervals = []
    for unit in gate.bootstrap.units:
        draws = analysis.resample_indices(
            new.scores.ids,
            groups if unit == "group" else None,
            gate.bootstrap.resamples,
            gate.bootstrap.seed,
        )
        result = analysis.compare(new.scores, old.scores, "f1", draws=draws)
        values |= {
            "estimate": result["estimate"],
            f"{unit}_low": result["low"],
            f"{unit}_high": result["high"],
        }
        intervals.append(f"[{result['low']:+.3f}, {result['high']:+.3f}] by {unit}")
    return RuleResult(
        rule="f1_gain",
        passed=all(values[f"{unit}_low"] > limit for unit in gate.bootstrap.units),
        detail=f"F1 gain {values['estimate']:+.3f}, 95% interval {' and '.join(intervals)}; "
        f"each lower bound must be above {limit:g}",
        values=values,
    )


def _exact(limit: float) -> Fraction:
    """0.03 as 3/100. Rates are compared exactly, so rounding cannot flip a decision."""
    return Fraction(str(limit))


def _fidelity(rule: Fidelity, new: Scored, old: Scored) -> RuleResult:
    increase = Fraction(new.fidelity_errors, new.n) - Fraction(old.fidelity_errors, old.n)
    return RuleResult(
        rule="fidelity",
        passed=increase <= _exact(rule.max_increase),
        detail=f"passages with a number not in the text: {new.fidelity_errors}/{new.n}, "
        f"champion {old.fidelity_errors}/{old.n}; may be at most {rule.max_increase:g} worse",
        values={"increase": float(increase)},
    )


def _schema_valid(rule: SchemaValid, new: Scored) -> RuleResult:
    rate = Fraction(new.schema_valid, new.n)
    return RuleResult(
        rule="schema_valid",
        passed=rate >= _exact(rule.min_rate),
        detail=f"schema-valid outputs: {new.schema_valid}/{new.n}; "
        f"the rate must be at least {rule.min_rate:g}",
        values={"rate": float(rate)},
    )


def _same_data(new: Scored, old: Scored) -> RuleResult:
    keys = sorted(new.data.keys() | old.data.keys())
    differ = [k for k in keys if new.data.get(k) != old.data.get(k)]
    if new.scores.ids != old.scores.ids:
        differ.append("passage ids")
    detail = f"different from the champion: {', '.join(differ)}" if differ else "same as champion"
    return RuleResult(rule="same_data", passed=not differ, detail=detail, values={})
