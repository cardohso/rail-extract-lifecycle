import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lifecycle.candidate import candidate_sha, load_candidates
from lifecycle.decide import Context
from lifecycle.gate import Gate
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


@pytest.fixture
def context():
    """Build a Context from a candidate folder and a study. Time stands still."""

    def build(directory=EXAMPLES, study=None, **fields) -> Context:
        candidates = load_candidates(directory)
        values = {
            "study": study or Study(),
            "candidates": {c.id: c for c in candidates},
            "shas": {c.id: candidate_sha(directory / f"{c.id}.yaml") for c in candidates},
            "gates_dir": REPO / "gates",
            "gate": Gate.load(REPO / "gates/v1.yaml"),
            "main_commit": "b" * 40,
            "now": lambda: datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
            "fetch": None,
        }
        return Context(**(values | fields))

    return build
