import json
import shutil

import pytest
from fastapi.testclient import TestClient

from lifecycle import cli, decide, registry, serve
from lifecycle.decide import Meta
from lifecycle.errors import LifecycleError
from lifecycle.ledger import Ledger
from lifecycle.study import Study

NEW_TEXT = "The maximum speed shall be 160 km/h on the new line."


@pytest.fixture(scope="module")
def databases(tmp_path_factory, request):
    """Two MLflow databases: one with regex as champion, one with seed 1."""
    build = request.getfixturevalue("module_context")
    ctx = build()
    folder = tmp_path_factory.mktemp("serve")
    started = decide.bootstrap(ctx, Ledger(), "regex-r0", None, Meta())
    refused = decide.refuse(ctx, started, "base-b1", "regex-r0", Meta())
    promoted = decide.promote(ctx, refused, "lora-c2-s1", "regex-r0", Meta())
    uris = {}
    for name, ledger in {"regex": started, "lora": promoted}.items():
        uri = f"sqlite:///{folder / name}.db"
        registry.rebuild(ctx, ledger, uri)
        uris[name] = uri
    return uris


@pytest.fixture(scope="module")
def module_context():
    from conftest import EXAMPLES, REPO

    def build():
        return cli.build_context(REPO, EXAMPLES)

    return build


def _val_passage(study: Study, system: str, schema_valid: bool = True) -> dict:
    """A validation passage whose saved output for `system` has the given schema validity."""
    passages = {}
    for line in (study.root / "data/passages.jsonl").read_text().splitlines():
        p = json.loads(line)
        passages[p["id"]] = p
    for line in study.predictions_path(system).read_text().splitlines():
        row = json.loads(line)
        if row["schema_valid"] == schema_valid and (schema_valid is False or row["requirements"]):
            return passages[row["id"]] | {"saved": row}
    raise AssertionError(f"no such passage for {system}")


def test_regex_champion_runs_live_on_new_text(databases):
    client = TestClient(serve.create_app(databases["regex"], Study()))
    answer = client.post("/extract", json={"heading": "Speed", "text": NEW_TEXT})
    assert answer.status_code == 200
    body = answer.json()
    assert body["mode"] == "live"
    assert body["model"] == {"id": "regex-r0", "version": "1"}
    assert any(r["value"] == 160 for r in body["requirements"])


def test_lora_champion_replays_a_validation_passage(databases):
    study = Study()
    p = _val_passage(study, "L1-C2-s1")
    client = TestClient(serve.create_app(databases["lora"], study))
    answer = client.post("/extract", json={"heading": p["heading"], "text": p["text"]})
    assert answer.status_code == 200
    body = answer.json()
    assert body["mode"] == "replay"
    assert body["model"] == {"id": "lora-c2-s1", "version": "3"}
    assert body["requirements"] == p["saved"]["requirements"]


def test_lora_champion_on_other_text_needs_a_gpu(databases):
    client = TestClient(serve.create_app(databases["lora"], Study()))
    answer = client.post("/extract", json={"heading": "Speed", "text": NEW_TEXT})
    assert answer.status_code == 503
    body = answer.json()
    assert "GPU" in body["detail"]
    assert "requirements" not in body


def test_a_changed_heading_is_not_replayed(databases):
    study = Study()
    p = _val_passage(study, "L1-C2-s1")
    client = TestClient(serve.create_app(databases["lora"], study))
    answer = client.post("/extract", json={"heading": p["heading"] + " ", "text": p["text"]})
    assert answer.status_code == 503


def test_a_saved_output_that_was_not_schema_valid_is_an_error(databases, tmp_path):
    """Seed 1's saved outputs are all schema-valid, so one is made invalid in a copy."""
    study = Study()
    p = _val_passage(study, "L1-C2-s1")
    copy = tmp_path / "study"
    shutil.copytree(study.root / "data", copy / "data")
    shutil.copytree(study.root / "src", copy / "src")
    rows = []
    for line in study.predictions_path("L1-C2-s1").read_text().splitlines():
        row = json.loads(line)
        if row["id"] == p["id"]:
            row |= {"schema_valid": False, "requirements": []}
        rows.append(json.dumps(row))
    target = copy / "predictions/L1-C2-s1/val.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text("\n".join(rows) + "\n")
    client = TestClient(serve.create_app(databases["lora"], Study(copy)))
    answer = client.post("/extract", json={"heading": p["heading"], "text": p["text"]})
    assert answer.status_code == 502
    assert "requirements" not in answer.json()


def test_no_champion_stops_startup(tmp_path):
    with pytest.raises(LifecycleError, match="no champion"):
        serve.create_app(f"sqlite:///{tmp_path / 'empty.db'}", Study())


def test_model_endpoint(databases):
    client = TestClient(serve.create_app(databases["lora"], Study()))
    body = client.get("/model").json()
    assert body["id"] == "lora-c2-s1" and body["version"] == "3" and body["mode"] == "replay"
    assert body["adapter_sha256"].startswith("a14c3873")


def test_the_version_does_not_change_until_restart(databases, tmp_path):
    uri = f"sqlite:///{shutil.copy(databases['lora'].removeprefix('sqlite:///'), tmp_path)}"
    client = TestClient(serve.create_app(uri, Study()))
    registry_client = registry.MlflowClient(uri, uri)
    registry_client.set_registered_model_alias(registry.MODEL_NAME, "champion", "1")
    assert client.get("/model").json()["version"] == "3"
    assert TestClient(serve.create_app(uri, Study())).get("/model").json()["version"] == "1"


def test_serve_command_starts_uvicorn(monkeypatch, tmp_path, databases):
    seen = {}
    monkeypatch.setattr(serve, "run", lambda app, host, port: seen.update(host=host, port=port))
    assert cli.main(["serve", "--mlflow-uri", databases["regex"], "--port", "8123"]) == 0
    assert seen == {"host": "127.0.0.1", "port": 8123}
