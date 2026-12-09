"""An endpoint that answers with the champion, and says how.

The champion is read from MLflow once, at startup, so every answer comes from the same version until
a restart. The regex model runs live. Trained models need a GPU that this machine does not have, so
they only replay their saved outputs for the 50 validation passages, and every answer says
`mode: replay`. Any other text gets an error; there is no silent fallback to regex.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import BaseModel

from lifecycle.errors import LifecycleError
from lifecycle.registry import MODEL_NAME
from lifecycle.study import Study

HOST = "127.0.0.1"


class Passage(BaseModel):
    heading: str
    text: str


@dataclass(frozen=True)
class Champion:
    id: str
    version: str
    kind: str
    system: str
    adapter_sha256: str | None

    @property
    def mode(self) -> str:
        return "live" if self.kind == "regex" else "replay"


def create_app(uri: str, study: Study) -> FastAPI:
    champion = _champion(uri)
    saved = _saved_outputs(study, champion.system) if champion.mode == "replay" else {}
    app = FastAPI(title="rail-extract champion")

    @app.get("/model")
    def model() -> dict:
        return {
            "id": champion.id,
            "version": champion.version,
            "kind": champion.kind,
            "mode": champion.mode,
            "adapter_sha256": champion.adapter_sha256,
        }

    @app.post("/extract")
    def extract(passage: Passage) -> dict:
        about = {"model": {"id": champion.id, "version": champion.version}, "mode": champion.mode}
        if champion.mode == "live":
            from rail_extract.regex_baseline import extract as regex

            found = regex(passage.heading, passage.text)
            return {"requirements": [r.model_dump() for r in found.requirements]} | about
        row = saved.get((passage.heading, passage.text))
        if row is None:
            raise HTTPException(
                503,
                f"{champion.id} needs a GPU to read new text. Without one, it can only replay its "
                "saved outputs for the 50 validation passages, matched by exact heading and text.",
            )
        if not row["schema_valid"]:
            raise HTTPException(
                502, f"{champion.id}'s saved output for this passage was not schema-valid"
            )
        return {"requirements": row["requirements"]} | about

    return app


def run(app: FastAPI, host: str, port: int) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


def _champion(uri: str) -> Champion:
    try:
        version = MlflowClient(uri, uri).get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        raise LifecycleError(
            f"there is no champion in {uri}. Run `lifecycle rebuild` first."
        ) from None
    tags = version.tags
    return Champion(
        id=tags["id"],
        version=str(version.version),
        kind=tags["kind"],
        system=tags["predictions.system"],
        adapter_sha256=tags.get("adapter.sha256"),
    )


def _saved_outputs(study: Study, system: str) -> dict[tuple[str, str], dict]:
    """The system's saved validation outputs, by the heading and text they were made from."""
    passages = {}
    for line in (study.root / "data/passages.jsonl").read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        passages[p["id"]] = (p["heading"], p["text"])
    rows = study.predictions_path(system).read_text(encoding="utf-8").splitlines()
    return {passages[r["id"]]: r for r in map(json.loads, rows)}
