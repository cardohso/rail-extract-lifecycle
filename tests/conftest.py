import shutil
from pathlib import Path

import pytest

from lifecycle.candidate import load_candidates
from lifecycle.scoring import score
from lifecycle.study import DEFAULT, Study

REPO = Path(__file__).resolve().parents[1]
EXAMPLES = REPO / "examples/candidates"
SYSTEMS = ("R0", "B1", "L1-C2-s1", "L1-C2-s3", "bench-L1-4bit", "bench-L1-none")


class StudyCopy(Study):
    """A plain copy has no git history, so it reports the commit it was copied from."""

    def commit(self) -> str:
        return Study().commit()


@pytest.fixture
def study_copy(tmp_path) -> Study:
    """The parts of the study we read, safe to tamper with. Only `val` and `train` labels."""
    root = tmp_path / "study"
    files = ["data/passages.jsonl", "data/splits/manifest.jsonl", "results/freeze.json"]
    files += [f"data/labels/{s}.jsonl" for s in ("train", "val")]
    files += [f"predictions/{s}/val{ext}" for s in SYSTEMS for ext in (".jsonl", ".meta.json")]
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DEFAULT / f, root / f)
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(DEFAULT / "src/rail_extract", root / "src/rail_extract", ignore=ignore)
    return StudyCopy(root)


@pytest.fixture
def candidate_dir(tmp_path) -> Path:
    """A copy of the five example candidates."""
    return shutil.copytree(EXAMPLES, tmp_path / "candidates")


@pytest.fixture(scope="session")
def real_scores():
    """The five examples, scored once by the study's scorer."""
    study = Study()
    return {c.id: score(c, study) for c in load_candidates(EXAMPLES)}
