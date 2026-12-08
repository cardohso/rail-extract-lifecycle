import pytest

from conftest import EXAMPLES, REPO
from lifecycle.candidate import load_candidate
from lifecycle.errors import LifecycleError, SplitRefused
from lifecycle.scoring import score
from lifecycle.study import Study

REGEX = load_candidate(EXAMPLES / "regex-r0.yaml")


@pytest.mark.parametrize(
    ("name", "f1", "fidelity_errors", "schema_valid"),
    [
        ("regex-r0", 0.357, 0, 50),
        ("base-b1", 0.447, 1, 46),
        ("lora-c2-s1", 0.639, 1, 48),
        ("lora-c2-s3", 0.702, 1, 49),
        ("lora-c2-s1-4bit", 0.545, 1, 47),
    ],
)
def test_reproduces_study_table(real_scores, name, f1, fidelity_errors, schema_valid):
    s = real_scores[name]
    assert (s.n, round(s.f1, 3)) == (50, f1)
    assert (s.fidelity_errors, s.schema_valid) == (fidelity_errors, schema_valid)


def test_scores_carry_the_data_hashes(real_scores):
    assert real_scores["regex-r0"].data == Study().data_hashes()


@pytest.mark.parametrize("split", ["test", "heldout", "train", "", "VAL", "val "])
def test_other_splits_refused(monkeypatch, split):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the study's scorer was called")

    monkeypatch.setattr("rail_extract.evaluate.evaluate", must_not_run)
    with pytest.raises(SplitRefused):
        score(REGEX, Study(), split)


def test_final_never_used():
    for path in (REPO / "src/lifecycle").rglob("*.py"):
        assert "final=" not in path.read_text(), path


def test_study_exit_becomes_error(study_copy):
    study_copy.predictions_path("R0").unlink()
    with pytest.raises(LifecycleError, match="no predictions"):
        score(REGEX, study_copy)
