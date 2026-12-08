"""MLflow as a view of git: rebuild it from the candidates and the ledger, or compare the two.

Lineage, source and metrics never change once a version exists, so a difference there means that
someone edited MLflow, and `rebuild` stops. The status tags and the aliases follow the ledger, so
`rebuild` sets them to what git says.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Metric
from mlflow.exceptions import MlflowException

from lifecycle.candidate import Candidate, LoraCandidate, PromptedCandidate
from lifecycle.decide import Context, next_undecided, verify_registered
from lifecycle.errors import DriftError
from lifecycle.ledger import Ledger
from lifecycle.scoring import score

MODEL_NAME = "rail-extract"
STUDY_URL = "https://github.com/cardohso/rail-extract-lora"
FOLLOWS_LEDGER = ("status", "decision_seq")
FIXED = ("source", "lineage", "metrics")


def expected_state(ctx: Context, ledger: Ledger) -> dict:
    """What git says MLflow should hold. Every candidate is verified first."""
    decided = {d.candidate: d for d in ledger.decisions if d.kind != "rollback"}
    for cid in decided.keys() | ctx.candidates.keys():
        verify_registered(ctx, ledger, cid)
    versions = {}
    for c in sorted(ctx.candidates.values(), key=lambda c: c.version):
        decision = decided.get(c.id)
        versions[str(c.version)] = {
            "source": _source(c),
            "lineage": _lineage(ctx, c),
            "metrics": _metrics(ctx, c),
            "status": decision.kind if decision else "pending",
            "decision_seq": str(decision.seq) if decision else None,
        }
    named = {"champion": ledger.champion(), "challenger": next_undecided(ctx, ledger)}
    aliases = {a: str(ctx.candidates[cid].version) for a, cid in named.items() if cid}
    return {"versions": versions, "aliases": aliases}


def actual_state(uri: str) -> dict:
    """What MLflow holds, without its random run ids and its timestamps."""
    client = MlflowClient(uri, uri)
    if not (model := _model(client)):
        return {"versions": {}, "aliases": {}}
    versions = {}
    for v in client.search_model_versions(f"name='{MODEL_NAME}'"):
        tags = dict(v.tags)
        status, seq = (tags.pop(k, None) for k in FOLLOWS_LEDGER)
        metrics = client.get_run(v.run_id).data.metrics if v.run_id else {}
        versions[str(v.version)] = {
            "source": v.source,
            "lineage": tags,
            "metrics": dict(metrics),
            "status": status,
            "decision_seq": seq,
        }
    return {"versions": versions, "aliases": {a: str(v) for a, v in model.aliases.items()}}


def check(ctx: Context, ledger: Ledger, uri: str) -> list[str]:
    """Every difference between git and MLflow."""
    expected, actual = expected_state(ctx, ledger), actual_state(uri)
    return [
        *_version_differences(expected, actual, (*FIXED, *FOLLOWS_LEDGER)),
        *(f"version {v} is missing from MLflow" for v in _missing(expected, actual)),
        *_compare("alias", expected["aliases"], actual["aliases"]),
    ]


def rebuild(ctx: Context, ledger: Ledger, uri: str) -> None:
    """Bring MLflow to the state git describes. Stops before any change if git cannot explain
    what MLflow already holds."""
    expected, actual = expected_state(ctx, ledger), actual_state(uri)
    problems = _version_differences(expected, actual, FIXED)
    last = max(map(int, actual["versions"]), default=0)
    missing = _missing(expected, actual)
    problems += [f"version {v} was deleted from MLflow" for v in missing if int(v) < last]
    if problems:
        listed = "\n".join(f"  - {p}" for p in problems)
        raise DriftError(
            f"MLflow holds something git does not explain:\n{listed}\n"
            "Git is the source of truth: delete the MLflow database and rebuild it."
        )
    client = MlflowClient(uri, uri)
    if not _model(client):
        client.create_registered_model(MODEL_NAME)
    for number in missing:
        _create_version(client, number, expected["versions"][number])
    _follow_ledger(client, expected, actual_state(uri))


def _model(client: MlflowClient) -> Any | None:
    try:
        return client.get_registered_model(MODEL_NAME)
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def _create_version(client: MlflowClient, number: str, version: dict) -> None:
    experiment = client.get_experiment_by_name(MODEL_NAME)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(MODEL_NAME)
    run = client.create_run(experiment_id, run_name=version["lineage"]["id"])
    metrics = [Metric(k, v, run.info.start_time, 0) for k, v in version["metrics"].items()]
    client.log_batch(run.info.run_id, metrics=metrics)
    client.set_terminated(run.info.run_id)
    created = client.create_model_version(
        MODEL_NAME, version["source"], run.info.run_id, tags=version["lineage"]
    )
    if str(created.version) != number:
        raise DriftError(f"MLflow gave number {created.version} to version {number}")


def _follow_ledger(client: MlflowClient, expected: dict, actual: dict) -> None:
    for number, version in expected["versions"].items():
        for key in FOLLOWS_LEDGER:
            if version[key] == actual["versions"][number][key]:
                continue
            if version[key] is None:
                client.delete_model_version_tag(MODEL_NAME, number, key)
            else:
                client.set_model_version_tag(MODEL_NAME, number, key, version[key])
    for alias in actual["aliases"].keys() - expected["aliases"].keys():
        client.delete_registered_model_alias(MODEL_NAME, alias)
    for alias, number in expected["aliases"].items():
        if actual["aliases"].get(alias) != number:
            client.set_registered_model_alias(MODEL_NAME, alias, number)


def _missing(expected: dict, actual: dict) -> list[str]:
    return sorted(expected["versions"].keys() - actual["versions"].keys(), key=int)


def _version_differences(expected: dict, actual: dict, fields: tuple[str, ...]) -> list[str]:
    """Differences in the versions that MLflow holds."""
    found = []
    for number in sorted(actual["versions"], key=int):
        if number not in expected["versions"]:
            found.append(f"version {number} is in MLflow but not in git")
            continue
        want, have = expected["versions"][number], actual["versions"][number]
        for field in fields:
            a, b = want[field], have[field]
            if not isinstance(a, dict):
                a, b = {field: a}, {field: b}
            found += _compare(f"version {number}", a, b)
    return found


def _compare(where: str, git: dict, mlflow: dict) -> Iterator[str]:
    for key in sorted(git.keys() | mlflow.keys()):
        if git.get(key) != mlflow.get(key):
            yield f"{where} {key}: git says {git.get(key)}, MLflow says {mlflow.get(key)}"


def _source(c: Candidate) -> str:
    """A pointer. Nothing is downloaded or uploaded."""
    if isinstance(c, LoraCandidate):
        return f"hf://{c.adapter.repo}@{c.adapter.revision}/{c.adapter.path}"
    if isinstance(c, PromptedCandidate):
        return f"hf://{c.base.model}@{c.base.revision}"
    return f"git+{STUDY_URL}@{c.study_commit}#src/rail_extract/regex_baseline.py"


def _lineage(ctx: Context, c: Candidate) -> dict[str, str]:
    """The candidate file as flat tags, for example `adapter.sha256`, plus the file's own hash."""

    def flatten(node: dict, prefix: str = "") -> Iterator[tuple[str, str]]:
        for key, value in node.items():
            if isinstance(value, dict):
                yield from flatten(value, f"{prefix}{key}.")
            elif value is not None:
                yield (
                    f"{prefix}{key}",
                    str(value).lower() if isinstance(value, bool) else str(value),
                )

    fields = c.model_dump(exclude={"version"})
    return dict(flatten(fields)) | {"candidate_sha256": ctx.shas[c.id]}


def _metrics(ctx: Context, c: Candidate) -> dict[str, float]:
    s = score(c, ctx.study)
    values = {
        "f1": s.f1,
        "fidelity_error": s.fidelity_errors / s.n,
        "schema_valid": s.schema_valid / s.n,
    }
    return {k: round(v, 6) for k, v in values.items()}
