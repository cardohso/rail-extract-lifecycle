"""Check a candidate's claims against the pinned study, and the adapter against Hugging Face.

MLflow stores whatever it is told, so every check happens here, before registration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
from rail_extract import prompts
from rail_extract.scoring import make_prediction

from lifecycle.candidate import (
    AdapterRef,
    Candidate,
    LoraCandidate,
    PromptedCandidate,
    RegexCandidate,
)
from lifecycle.errors import LifecycleError, UnverifiableError, VerificationError
from lifecycle.study import SCORER_MODULES, Study, sha256_file

AdapterFetcher = Callable[[AdapterRef], Iterator[bytes]]


def hf_fetcher(adapter: AdapterRef) -> Iterator[bytes]:
    """The adapter file at its pinned revision, in chunks. Never the base weights."""
    url = f"https://huggingface.co/{adapter.repo}/resolve/{adapter.revision}/{adapter.path}"
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        yield from response.iter_bytes()


def verify_candidate(
    c: Candidate,
    study: Study,
    fetch: AdapterFetcher | None = None,
    *,
    any_commit: bool = False,
) -> None:
    """Raise one VerificationError that lists every problem. With `fetch`, also hash the adapter.

    `any_commit` is for models that were already decided: the study's pin may have moved since, but
    every file they depend on, the scorer included, must still have the same hash."""
    problems = _common(c, study)
    if not any_commit and c.study_commit != study.commit():
        problems.append(f"study_commit is {c.study_commit}, the study is at {study.commit()}")
    if isinstance(c, RegexCandidate):
        problems += _file(study, study.module_path("regex_baseline"), c.code_sha256)
    else:
        problems += _run_claims(c, study)
    if isinstance(c, LoraCandidate):
        problems += _adapter(c, study)
        problems += _file(study, study.labels_path("train"), c.training.labels_sha256)
    if not problems and fetch and isinstance(c, LoraCandidate):
        problems += _download(c.adapter, fetch)
    if problems:
        listed = "\n".join(f"  - {p}" for p in problems)
        raise VerificationError(f"{c.id} failed verification:\n{listed}")


def _file(study: Study, path: Path, expected: str) -> list[str]:
    try:
        actual = sha256_file(path)
    except LifecycleError as e:
        return [str(e)]
    if actual == expected:
        return []
    return [f"{path.relative_to(study.root)} has hash {actual}, the candidate says {expected}"]


def _common(c: Candidate, study: Study) -> list[str]:
    problems = []
    if c.scorer_sha256 != study.scorer_hash():
        files = ", ".join(f"{m}.py" for m in SCORER_MODULES)
        problems.append(f"scorer_sha256 does not match the scorer files ({files})")
    problems += _file(study, study.labels_path("val"), c.data.labels)
    problems += _file(study, study.root / "data/passages.jsonl", c.data.passages)
    problems += _file(study, study.root / "data/splits/manifest.jsonl", c.data.manifest)
    predictions = study.predictions_path(c.predictions.system)
    problems += _file(study, predictions, c.predictions.sha256)
    if predictions.exists():
        problems += _reparse(c.predictions.system, predictions)
    return problems


def _records(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _reparse(system: str, path: Path) -> list[str]:
    """The scorer trusts the stored `schema_valid` and `requirements`, so derive them again."""
    return [
        f"record {r['id']} does not match its raw output"
        for r in _records(path)
        if make_prediction(r["id"], system, r["raw"]) != r
    ]


def _run_claims(c: PromptedCandidate | LoraCandidate, study: Study) -> list[str]:
    """Compare the candidate with what the run recorded. Older runs recorded less, so a field the
    run did not write is skipped, except quantisation: only full-precision runs left it out."""
    if c.prompt.version not in prompts.PROMPTS:
        return [f"prompt.version {c.prompt.version} is not in the study"]
    try:
        record = study.run_record(c.predictions.system)
    except LifecycleError as e:
        return [str(e)]
    problems = []
    if c.prompt.hash != prompts.prompt_hash(c.prompt.version, None):
        problems.append(f"prompt.hash is not the hash of prompt {c.prompt.version}")
    if record["k"] != 0:
        problems.append(f"the run was few-shot (k={record['k']}), which candidates do not support")
    claims = {
        "prompt.version": (c.prompt.version, record["prompt"]),
        "prompt.hash": (c.prompt.hash, record.get("prompt_hash", c.prompt.hash)),
        "constrained": (c.constrained, record["constrained"]),
        "base.precision": (c.base.precision, record.get("precision", c.base.precision)),
        "base.quantisation": (c.base.quantisation, record.get("quant") or "none"),
    }
    problems += [
        f"{field} is {claimed}, the run recorded {recorded}"
        for field, (claimed, recorded) in claims.items()
        if claimed != recorded
    ]
    return problems + _backend(c, record["backend"])


def _backend(c: PromptedCandidate | LoraCandidate, backend: str) -> list[str]:
    """`hf:<model>@<8 characters of the revision>[+<adapter folder>][+4bit]`. The first LoRA runs
    recorded only the run name; those are linked through freeze.json instead."""
    expected = f"hf:{c.base.model}@{c.base.revision[:8]}"
    actual = backend.removesuffix("+4bit")
    if isinstance(c, PromptedCandidate):
        ok = actual == expected
    elif backend.startswith("hf:"):
        ok = actual.startswith(f"{expected}+") and actual.endswith(f"/{c.adapter.run}")
    else:
        ok = backend == c.predictions.system
    if ok:
        return []
    return [f"base.model and base.revision do not match the run's backend ({backend})"]


def _adapter(c: LoraCandidate, study: Study) -> list[str]:
    a, system = c.adapter, c.predictions.system
    problems = []
    if a.run != f"{c.training.config}-s{c.training.seed}":
        problems.append(f"training.config and training.seed do not match adapter {a.run}")
    systems = study.freeze()["systems"]
    frozen = {s["adapter_sha256"] for s in systems.values() if s.get("adapter") == a.run}
    if frozen != {a.sha256}:
        problems.append(f"adapter.sha256 is not the one in freeze.json for {a.run}")
    if a.evidence == "stamped":
        problems += _stamp(a, study, system)
    elif systems.get(system, {}).get("adapter") != a.run:
        problems.append(f"freeze.json does not link the predictions {system} to {a.run}")
    if a.reproduced_by:
        problems += _stamp(a, study, a.reproduced_by)
        problems += _same_output(c, study, a.reproduced_by)
    return problems


def _stamp(a: AdapterRef, study: Study, system: str) -> list[str]:
    try:
        recorded = study.run_record(system).get("adapter_sha256")
    except LifecycleError as e:
        return [str(e)]
    if recorded == a.sha256:
        return []
    return [f"the run {system} did not record this adapter hash (it recorded {recorded})"]


def _same_output(c: LoraCandidate, study: Study, other: str) -> list[str]:
    paths = [study.predictions_path(s) for s in (c.predictions.system, other)]
    missing = [f"missing file: {p}" for p in paths if not p.exists()]
    if missing:
        return missing
    mine, theirs = ({r["id"]: r["raw"] for r in _records(p)} for p in paths)
    if mine == theirs:
        return []
    return [f"{other} did not give the same output as {c.predictions.system}"]


def _download(a: AdapterRef, fetch: AdapterFetcher) -> list[str]:
    digest = hashlib.sha256()
    try:
        for chunk in fetch(a):
            digest.update(chunk)
    except httpx.HTTPError as e:
        raise UnverifiableError(f"could not verify {a.repo}/{a.path}: {e}") from e
    if digest.hexdigest() == a.sha256:
        return []
    return [f"the downloaded adapter has hash {digest.hexdigest()}, not {a.sha256}"]
