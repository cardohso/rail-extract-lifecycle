import re
import shutil
import subprocess

import pytest
from mlflow import MlflowClient

from conftest import EXAMPLES, REPO
from lifecycle import decide
from lifecycle.decide import Meta
from lifecycle.errors import DriftError, VerificationError
from lifecycle.ledger import FILE, Ledger, read_ref
from lifecycle.registry import MODEL_NAME, actual_state, check, expected_state, rebuild

REGEX, BASE, SEED1, SEED3 = "regex-r0", "base-b1", "lora-c2-s1", "lora-c2-s3"
META = Meta()


@pytest.fixture(scope="session")
def empty_database(tmp_path_factory):
    """Creating MLflow's tables is slow, so it happens once and each test copies the file."""
    path = tmp_path_factory.mktemp("mlflow") / "empty.db"
    actual_state(f"sqlite:///{path}")
    return path


@pytest.fixture
def uri(empty_database, tmp_path):
    return f"sqlite:///{shutil.copy(empty_database, tmp_path / 'mlflow.db')}"


@pytest.fixture
def ctx(context):
    return context()


@pytest.fixture
def ledger(ctx):
    """Regex is champion, the base model was refused, the others are undecided."""
    started = decide.bootstrap(ctx, Ledger(), REGEX, None, META)
    return decide.refuse(ctx, started, BASE, REGEX, META)


def client(uri):
    return MlflowClient(uri, uri)


def counts(uri):
    c = client(uri)
    runs = c.search_runs([e.experiment_id for e in c.search_experiments()])
    return len(runs), len(c.search_model_versions(f"name='{MODEL_NAME}'"))


def test_state_after_rebuild(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    state = actual_state(uri)
    assert state["aliases"] == {"champion": "1", "challenger": "3"}
    statuses = {v: x["status"] for v, x in state["versions"].items()}
    assert statuses == {
        "1": "bootstrap",
        "2": "refused",
        "3": "pending",
        "4": "pending",
        "5": "pending",
    }
    seed1 = state["versions"]["3"]
    adapter = ctx.candidates[SEED1].adapter
    assert seed1["lineage"]["adapter.sha256"] == adapter.sha256
    assert seed1["lineage"]["adapter.evidence"] == "reproduced"
    assert seed1["source"] == f"hf://{adapter.repo}@{adapter.revision}/{adapter.path}"
    rounded = {k: round(v, 3) for k, v in seed1["metrics"].items()}
    assert rounded == {"f1": 0.639, "fidelity_error": 0.02, "schema_valid": 0.96}
    assert check(ctx, ledger, uri) == []


def test_decision_is_linked(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    versions = actual_state(uri)["versions"]
    assert [versions[v]["decision_seq"] for v in ("1", "2", "3")] == ["1", "2", None]


def test_rollback_keeps_the_status_and_moves_the_alias(ctx, ledger, uri):
    ledger = decide.promote(ctx, ledger, SEED1, REGEX, META)
    ledger = decide.rollback(ctx, ledger, REGEX, "reason", META)
    rebuild(ctx, ledger, uri)
    state = actual_state(uri)
    assert state["aliases"]["champion"] == "1"
    assert state["versions"]["3"]["status"] == "promoted"
    assert state["versions"]["3"]["decision_seq"] == "3"


def test_rebuild_twice_same_state(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    before, size = actual_state(uri), counts(uri)
    rebuild(ctx, ledger, uri)
    assert actual_state(uri) == before
    assert counts(uri) == size == (5, 5)


def test_old_database_catches_up(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    later = decide.promote(ctx, ledger, SEED1, REGEX, META)
    assert check(ctx, later, uri) != []
    rebuild(ctx, later, uri)
    assert actual_state(uri)["aliases"] == {"champion": "3", "challenger": "4"}
    assert counts(uri) == (5, 5)
    assert check(ctx, later, uri) == []


def test_new_candidate_is_added(context, candidate_dir, ledger, uri):
    (candidate_dir / "lora-c2-s1-4bit.yaml").rename(candidate_dir / "later")
    rebuild(context(candidate_dir), ledger, uri)
    assert counts(uri) == (4, 4)
    (candidate_dir / "later").rename(candidate_dir / "lora-c2-s1-4bit.yaml")
    rebuild(context(candidate_dir), ledger, uri)
    assert counts(uri) == (5, 5)


def test_challenger_absent_when_all_decided(context, candidate_dir, ledger, uri):
    for name in (SEED1, SEED3, "lora-c2-s1-4bit"):
        (candidate_dir / f"{name}.yaml").unlink()
    rebuild(context(candidate_dir), ledger, uri)
    assert actual_state(uri)["aliases"] == {"champion": "1"}


def test_no_champion_before_the_bootstrap(ctx, uri):
    rebuild(ctx, Ledger(), uri)
    assert actual_state(uri)["aliases"] == {"challenger": "1"}


def test_no_candidates_yet(context, tmp_path, uri):
    """The state of the real repo before its first candidate."""
    empty = tmp_path / "none"
    empty.mkdir()
    rebuild(context(empty), Ledger(), uri)
    assert actual_state(uri) == {"versions": {}, "aliases": {}}


# ------------------------------------------------------------------ changes made by hand


def test_hand_edited_lineage_stops_rebuild(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    client(uri).set_model_version_tag(MODEL_NAME, "3", "adapter.sha256", "0" * 64)
    before = actual_state(uri)
    later = decide.promote(ctx, ledger, SEED1, REGEX, META)
    with pytest.raises(DriftError, match="adapter.sha256"):
        rebuild(ctx, later, uri)
    assert actual_state(uri) == before  # it stopped before changing anything


def test_hand_added_lineage_stops_rebuild(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    client(uri).set_model_version_tag(MODEL_NAME, "3", "approved", "yes")
    with pytest.raises(DriftError, match="approved"):
        rebuild(ctx, ledger, uri)


def test_hand_edited_metric_stops_rebuild(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    c = client(uri)
    c.log_metric(c.get_model_version(MODEL_NAME, "2").run_id, "f1", 0.99)
    with pytest.raises(DriftError, match="f1"):
        rebuild(ctx, ledger, uri)


def test_hand_moved_alias_found_by_check(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    c = client(uri)
    c.set_registered_model_alias(MODEL_NAME, "champion", "2")
    c.set_registered_model_alias(MODEL_NAME, "production", "2")
    c.set_model_version_tag(MODEL_NAME, "2", "status", "promoted")
    differences = "\n".join(check(ctx, ledger, uri))
    assert "champion" in differences
    assert "production" in differences
    assert "status" in differences
    rebuild(ctx, ledger, uri)  # git wins
    assert check(ctx, ledger, uri) == []


def test_unknown_version_stops_rebuild(ctx, ledger, uri):
    rebuild(ctx, ledger, uri)
    client(uri).create_model_version(MODEL_NAME, source="hf://someone/else")
    assert any("version 6" in x for x in check(ctx, ledger, uri))
    with pytest.raises(DriftError, match="version 6"):
        rebuild(ctx, ledger, uri)


def test_deleted_version_stops_rebuild(ctx, ledger, uri):
    """MLflow numbers versions itself, so a hole cannot be filled with the same number."""
    rebuild(ctx, ledger, uri)
    client(uri).delete_model_version(MODEL_NAME, "2")
    assert any("version 2" in x for x in check(ctx, ledger, uri))
    before, size = actual_state(uri), counts(uri)
    with pytest.raises(DriftError, match="version 2"):
        rebuild(ctx, ledger, uri)
    assert (actual_state(uri), counts(uri)) == (before, size)  # no stray version was added


# ------------------------------------------------------------------ git is the source


def test_tampered_candidate_is_not_registered(context, study_copy, ledger, uri):
    with study_copy.predictions_path("L1-C2-s3").open("a") as f:
        f.write("\n")
    with pytest.raises(VerificationError, match=SEED3):
        rebuild(context(study=study_copy), ledger, uri)
    assert actual_state(uri)["versions"] == {}


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "-C", repo, *identity, *args], check=True, capture_output=True)


def test_fresh_clone_same_champion(context, ledger, empty_database, tmp_path):
    origin = tmp_path / "origin"
    shutil.copytree(EXAMPLES, origin / "registry/candidates")
    git(origin, "init", "-b", "main")
    git(origin, "add", ".")
    git(origin, "commit", "-m", "candidates")
    git(origin, "switch", "--orphan", "ledger")
    (origin / FILE).write_text(ledger.dump(), encoding="utf-8")
    git(origin, "add", FILE)
    git(origin, "commit", "-m", "decisions")
    git(origin, "switch", "main")

    states = []
    for name in ("one", "two"):
        clone = tmp_path / name
        subprocess.run(["git", "clone", "-q", origin, clone], check=True)
        uri = f"sqlite:///{shutil.copy(empty_database, clone / 'mlflow.db')}"
        ctx, decisions = context(clone / "registry/candidates"), read_ref(clone)
        rebuild(ctx, decisions, uri)
        states.append(actual_state(uri))
        assert states[-1] == expected_state(ctx, decisions)
    assert states[0] == states[1]
    assert states[0]["aliases"]["champion"] == "1"


def test_no_stages_used():
    for path in (REPO / "src/lifecycle").rglob("*.py"):
        assert not re.search(r"stage", path.read_text(), re.IGNORECASE), path


def test_mlflow_sends_no_usage_data():
    from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY

    assert MLFLOW_DISABLE_TELEMETRY.get()
