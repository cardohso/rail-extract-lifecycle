"""Read-only access to the pinned study: where its files are, and their hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from lifecycle.errors import LifecycleError

DEFAULT = Path(__file__).resolve().parents[2] / "third_party/rail-extract-lora"
# The study modules that can change a score.
SCORER_MODULES = (
    "analysis",
    "benchmark",
    "candidates",
    "data",
    "evaluate",
    "labels",
    "numbers",
    "schema",
    "scoring",
    "splits",
)


def sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        raise LifecycleError(f"missing file: {path}") from None


class Study:
    def __init__(self, root: Path = DEFAULT) -> None:
        self.root = Path(root)
        if not (self.root / "src/rail_extract").is_dir():
            raise LifecycleError(
                f"the study is not checked out at {self.root}. Run: git submodule update --init"
            )

    def commit(self) -> str:
        cmd = ["git", "-C", str(self.root), "rev-parse", "HEAD"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            raise LifecycleError(f"cannot read the study commit: {done.stderr.strip()}")
        return done.stdout.strip()

    def module_path(self, name: str) -> Path:
        return self.root / "src/rail_extract" / f"{name}.py"

    def labels_path(self, split: str) -> Path:
        return self.root / "data/labels" / f"{split}.jsonl"

    def predictions_path(self, system: str) -> Path:
        return self.root / "predictions" / system / "val.jsonl"

    def data_hashes(self) -> dict[str, str]:
        """The three files the scorer reads besides the predictions."""
        return {
            "labels": sha256_file(self.labels_path("val")),
            "passages": sha256_file(self.root / "data/passages.jsonl"),
            "manifest": sha256_file(self.root / "data/splits/manifest.jsonl"),
        }

    def scorer_hash(self) -> str:
        lines = (f"{m}:{sha256_file(self.module_path(m))}\n" for m in SCORER_MODULES)
        return hashlib.sha256("".join(lines).encode()).hexdigest()

    def freeze(self) -> dict:
        return json.loads((self.root / "results/freeze.json").read_text(encoding="utf-8"))

    def run_record(self, system: str) -> dict:
        """What the prediction run wrote down about itself. Older runs recorded less."""
        path = self.predictions_path(system).with_suffix(".meta.json")
        if not path.exists():
            raise LifecycleError(f"missing file: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
