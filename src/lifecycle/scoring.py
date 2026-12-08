"""Score a candidate with the study's own scorer, on the validation split only."""

from __future__ import annotations

from dataclasses import dataclass

from rail_extract import evaluate as study_evaluate
from rail_extract.analysis import Scores
from rail_extract.scoring import FIELDS

from lifecycle.candidate import Candidate
from lifecycle.errors import LifecycleError, SplitRefused
from lifecycle.study import Study

SPLIT = "val"


@dataclass(frozen=True)
class Scored:
    n: int
    f1: float
    fidelity_errors: int
    schema_valid: int
    scores: Scores
    data: dict[str, str]


def score(c: Candidate, study: Study, split: str = SPLIT) -> Scored:
    """Call after `verify_candidate`: the study's scorer trusts the flags in the predictions."""
    if split != SPLIT:
        raise SplitRefused(f"refusing split {split!r}: only {SPLIT!r} may be scored here")
    try:
        result = study_evaluate.evaluate(c.predictions.system, split, root=study.root)
    except SystemExit as e:  # the study exits on errors; CI must not mistake that for success
        raise LifecycleError(f"the study could not score {c.id}: {e}") from None
    passages = sorted(result["passages"], key=lambda p: p["id"])
    return Scored(
        n=len(passages),
        f1=result["summary"]["f1"],
        fidelity_errors=sum(p["fidelity_error"] for p in passages),
        schema_valid=sum(p["schema_valid"] for p in passages),
        scores=_scores(passages),
        data=study.data_hashes(),
    )


def _scores(passages: list[dict]) -> Scores:
    """The study's per-passage table, as `analysis.load_system` builds it from its saved files."""

    def total(p: dict, slot: int) -> int:
        return sum(p["counts"][f][slot] for f in FIELDS)

    return Scores(
        ids=[p["id"] for p in passages],
        tp=[total(p, 0) for p in passages],
        fp=[total(p, 1) for p in passages],
        fn=[total(p, 2) for p in passages],
        fidelity=[float(p["fidelity_error"]) for p in passages],
        exact=[float(p["exact"]) for p in passages],
        empty=[p["n_gold"] == 0 for p in passages],
        extracted=[float(p["n_pred"] > 0) for p in passages],
    )
