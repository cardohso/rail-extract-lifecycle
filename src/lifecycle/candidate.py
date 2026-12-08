"""Candidate files: one YAML file per model version, holding its full lineage."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from lifecycle.errors import VerificationError
from lifecycle.study import sha256_file

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]*$")]
HfRepo = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Predictions(Strict):
    system: Name
    sha256: Sha256


class DataHashes(Strict):
    labels: Sha256
    passages: Sha256
    manifest: Sha256


class Prompt(Strict):
    version: Name
    hash: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{12}$")]


class Base(Strict):
    model: HfRepo
    revision: Commit
    precision: Literal["fp16"]
    quantisation: Literal["none", "4bit"]


class AdapterRef(Strict):
    """A pointer to the adapter. `evidence` says how we know the predictions came from it."""

    repo: HfRepo
    revision: Commit
    path: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]+/adapter_model\.safetensors$")]
    sha256: Sha256
    evidence: Literal["stamped", "reproduced", "by-name"]
    reproduced_by: Name | None = None

    @property
    def run(self) -> str:
        return self.path.split("/")[0]

    @model_validator(mode="after")
    def _reproduced_names_its_run(self) -> AdapterRef:
        if (self.evidence == "reproduced") != (self.reproduced_by is not None):
            raise ValueError("reproduced_by is required for evidence 'reproduced', and only then")
        return self


class Training(Strict):
    config: Name
    seed: int
    labels_sha256: Sha256


class _Common(Strict):
    id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    version: Annotated[int, Field(ge=1)]
    study_commit: Commit
    scorer_sha256: Sha256
    predictions: Predictions
    data: DataHashes


class RegexCandidate(_Common):
    kind: Literal["regex"]
    code_sha256: Sha256


class PromptedCandidate(_Common):
    kind: Literal["prompted"]
    prompt: Prompt
    constrained: bool
    base: Base


class LoraCandidate(_Common):
    kind: Literal["lora"]
    prompt: Prompt
    constrained: bool
    base: Base
    adapter: AdapterRef
    training: Training


Candidate = RegexCandidate | PromptedCandidate | LoraCandidate
_ADAPTER: TypeAdapter[Candidate] = TypeAdapter(Annotated[Candidate, Field(discriminator="kind")])


def _problem(error: dict) -> str:
    field = ".".join(str(x) for x in error["loc"][1:])  # loc[0] is the kind
    return f"{field}: {error['msg']}" if field else error["msg"]


def load_candidate(path: Path) -> Candidate:
    path = Path(path)
    try:
        candidate = _ADAPTER.validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))
    except ValidationError as e:
        problems = "\n".join(f"  {_problem(x)}" for x in e.errors())
        raise VerificationError(f"{path.name} is not a valid candidate:\n{problems}") from None
    except yaml.YAMLError as e:
        raise VerificationError(f"{path.name} is not valid YAML: {e}") from None
    if path.stem != candidate.id:
        raise VerificationError(f"{path.name} must be named {candidate.id}.yaml, after its id")
    return candidate


def load_candidates(directory: Path) -> list[Candidate]:
    """All candidates in version order. Versions must be 1, 2, 3, ... so that MLflow, which numbers
    versions itself, gives the same numbers on every rebuild."""
    files: dict[int, str] = {}
    loaded = []
    for path in sorted(Path(directory).glob("*.yaml")):
        c = load_candidate(path)
        if c.version in files:
            raise VerificationError(
                f"version {c.version} is used by both {files[c.version]} and {path.name}"
            )
        files[c.version] = path.name
        loaded.append(c)
    for expected in range(1, len(files) + 1):
        if expected not in files:
            raise VerificationError(f"version {expected} is missing; versions have no gaps")
    return sorted(loaded, key=lambda c: c.version)


def candidate_sha(path: Path) -> str:
    return sha256_file(Path(path))
