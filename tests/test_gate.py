from dataclasses import replace

import pytest
from rail_extract.analysis import Scores, load_groups

from conftest import REPO
from lifecycle.errors import LifecycleError
from lifecycle.gate import Gate, run_gate
from lifecycle.scoring import Scored

V1 = Gate.load(REPO / "gates/v1.yaml")
# Synthetic cases have clear margins, so fewer resamples give the same answer faster.
QUICK = V1.model_copy(update={"bootstrap": V1.bootstrap.model_copy(update={"resamples": 500})})
RULES = ["f1_gain", "fidelity", "schema_valid", "same_data"]
DATA = {"labels": "a", "passages": "b", "manifest": "c"}


def scored(good, *, fidelity_errors=0, schema_valid=None, data=DATA):
    """`good[i]`: whether passage i is fully right (2 correct fields) or half right."""
    n = len(good)
    scores = Scores(
        ids=[f"p{i:03}" for i in range(n)],
        tp=[2 if g else 1 for g in good],
        fp=[0 if g else 1 for g in good],
        fn=[0 if g else 1 for g in good],
        fidelity=[float(i < fidelity_errors) for i in range(n)],
        exact=[float(g) for g in good],
        empty=[False] * n,
        extracted=[1.0] * n,
    )
    valid = n if schema_valid is None else schema_valid
    return Scored(n, 0.0, fidelity_errors, valid, scores, data)


def failed(candidate, champion, groups=None, gate=QUICK):
    groups = groups or {i: i for i in candidate.scores.ids + champion.scores.ids}
    results = run_gate(gate, candidate, champion, groups)
    assert [r.rule for r in results] == RULES
    return [r.rule for r in results if not r.passed]


WEAK, STRONG = scored([False] * 50), scored([True] * 50)


def test_clear_improvement_passes():
    assert failed(STRONG, WEAK) == []


def test_f1_gain_alone_refuses():
    assert failed(WEAK, STRONG) == ["f1_gain"]


def test_lower_bound_of_zero_refuses():
    assert failed(STRONG, STRONG) == ["f1_gain"]


def test_group_interval_alone_refuses():
    """The gain comes from one large section. Drawing passages hides that; drawing sections
    does not."""
    champion = scored([False] * 30 + [True] * 10 + [False] * 10)
    candidate = scored([True] * 30 + [False] * 10 + [False] * 10)
    ids = candidate.scores.ids
    groups = {pid: "large" if i < 30 else f"small{i // 5}" for i, pid in enumerate(ids)}
    result = run_gate(QUICK, candidate, champion, groups)[0]
    assert result.values["passage_low"] > 0
    assert result.values["group_low"] <= 0
    assert failed(candidate, champion, groups) == ["f1_gain"]
    assert failed(candidate, champion) == []


def test_fidelity_alone_refuses():
    assert failed(scored([True] * 50, fidelity_errors=5), WEAK) == ["fidelity"]


def test_schema_alone_refuses():
    assert failed(scored([True] * 50, schema_valid=40), WEAK) == ["schema_valid"]


@pytest.mark.parametrize("key", DATA)
def test_same_data_alone_refuses(key):
    assert failed(scored([True] * 50, data=DATA | {key: "other"}), WEAK) == ["same_data"]


def test_different_passages_are_not_comparable():
    ids = ["other", *STRONG.scores.ids[1:]]
    candidate = replace(STRONG, scores=replace(STRONG.scores, ids=ids))
    assert failed(candidate, WEAK) == ["f1_gain", "same_data"]


@pytest.mark.parametrize(
    ("n", "fidelity_errors", "schema_valid", "expected"),
    [
        (50, 1, 50, []),
        (50, 2, 50, ["fidelity"]),
        (50, 0, 48, []),
        (50, 0, 47, ["schema_valid"]),
        (100, 3, 100, []),  # exactly 0.03 worse
        (100, 4, 100, ["fidelity"]),
        (100, 0, 95, []),  # exactly 0.95
        (100, 0, 94, ["schema_valid"]),
    ],
)
def test_boundaries(n, fidelity_errors, schema_valid, expected):
    c = scored([True] * n, fidelity_errors=fidelity_errors, schema_valid=schema_valid)
    assert failed(c, scored([False] * n)) == expected


def test_fidelity_is_relative_to_the_champion():
    """0.10 against 0.07 is exactly 0.03 worse, which floating point gets wrong."""
    champion = scored([False] * 100, fidelity_errors=7)
    assert failed(scored([True] * 100, fidelity_errors=10), champion) == []


@pytest.mark.parametrize(
    ("candidate", "champion", "expected"),
    [
        ("base-b1", "regex-r0", ["f1_gain", "schema_valid"]),
        ("lora-c2-s1", "regex-r0", []),
        ("lora-c2-s3", "regex-r0", []),
        ("lora-c2-s3", "lora-c2-s1", ["f1_gain"]),
        ("lora-c2-s1-4bit", "lora-c2-s1", ["f1_gain", "schema_valid"]),
    ],
)
def test_real_outcomes(real_scores, candidate, champion, expected):
    assert failed(real_scores[candidate], real_scores[champion], load_groups(), V1) == expected


def test_real_interval_matches_the_design(real_scores):
    results = run_gate(V1, real_scores["lora-c2-s1"], real_scores["regex-r0"], load_groups())
    assert {k: round(v, 3) for k, v in results[0].values.items()} == {
        "estimate": 0.282,
        "passage_low": 0.202,
        "passage_high": 0.360,
        "group_low": 0.194,
        "group_high": 0.367,
    }


def test_gate_is_the_studys_bootstrap():
    from rail_extract.analysis import GUARDRAIL, RESAMPLES, SEED

    assert (V1.bootstrap.resamples, V1.bootstrap.seed) == (RESAMPLES, SEED)
    assert V1.rules.fidelity.max_increase == GUARDRAIL


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("version: v1", "version: v2"),
        ("  same_data: {}", ""),
        ("min_rate", "minimum"),
        ("[passage, group]", "[]"),
    ],
)
def test_bad_gate_file_fails(tmp_path, old, new):
    text = (REPO / "gates/v1.yaml").read_text()
    assert old in text
    (tmp_path / "v1.yaml").write_text(text.replace(old, new))
    with pytest.raises(LifecycleError, match="v1.yaml"):
        Gate.load(tmp_path / "v1.yaml")


def test_missing_gate_file_fails(tmp_path):
    with pytest.raises(LifecycleError, match="v9.yaml"):
        Gate.load(tmp_path / "v9.yaml")
