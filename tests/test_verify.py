import hashlib
import json

import httpx
import pytest
from rail_extract.data import load_split
from rail_extract.regex_baseline import run

from conftest import EXAMPLES
from lifecycle.candidate import load_candidate, load_candidates
from lifecycle.errors import UnverifiableError, VerificationError
from lifecycle.study import Study, sha256_file
from lifecycle.verify import verify_candidate


def example(name):
    return load_candidate(EXAMPLES / f"{name}.yaml")


def changed(candidate, path, value):
    """The candidate with one nested field changed."""
    data = candidate.model_dump()
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return type(candidate).model_validate(data)


def edit_record(study, system, **fields):
    path = study.predictions_path(system).with_suffix(".meta.json")
    path.write_text(json.dumps(json.loads(path.read_text()) | fields))


def problems(candidate, study, fetch=None):
    with pytest.raises(VerificationError) as e:
        verify_candidate(candidate, study, fetch)
    return str(e.value)


@pytest.mark.parametrize("candidate", load_candidates(EXAMPLES), ids=lambda c: c.id)
def test_all_examples_verify(candidate):
    verify_candidate(candidate, Study())


@pytest.mark.parametrize("candidate", load_candidates(EXAMPLES), ids=lambda c: c.id)
def test_untouched_copy_verifies(candidate, study_copy):
    verify_candidate(candidate, study_copy)


@pytest.mark.parametrize(
    ("name", "file"),
    [
        ("lora-c2-s1", "predictions/L1-C2-s1/val.jsonl"),
        ("lora-c2-s1", "data/labels/val.jsonl"),
        ("lora-c2-s1", "data/labels/train.jsonl"),
        ("lora-c2-s1", "data/passages.jsonl"),
        ("lora-c2-s1", "data/splits/manifest.jsonl"),
        ("lora-c2-s1", "src/rail_extract/scoring.py"),
        ("regex-r0", "src/rail_extract/regex_baseline.py"),
    ],
)
def test_tampered_file_fails(study_copy, name, file):
    with (study_copy.root / file).open("ab") as f:
        f.write(b"\n")
    assert file.rsplit("rail_extract/")[-1] in problems(example(name), study_copy)


def test_missing_file_fails(study_copy):
    study_copy.predictions_path("B1").unlink()
    assert "predictions/B1/val.jsonl" in problems(example("base-b1"), study_copy)


def test_wrong_study_commit_fails():
    assert "study_commit" in problems(
        changed(example("regex-r0"), ["study_commit"], "0" * 40), Study()
    )


def test_every_problem_is_listed():
    c = changed(example("regex-r0"), ["study_commit"], "0" * 40)
    text = problems(changed(c, ["code_sha256"], "0" * 64), Study())
    assert "study_commit" in text
    assert "regex_baseline.py" in text


def test_forged_schema_valid_fails(study_copy):
    """Even when the candidate's own hash is updated to match the forged file."""
    path = study_copy.predictions_path("B1")
    records = [json.loads(x) for x in path.read_text().splitlines()]
    forged = next(r for r in records if not r["schema_valid"])
    forged["schema_valid"] = True
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    c = changed(example("base-b1"), ["predictions", "sha256"], sha256_file(path))
    text = problems(c, study_copy)
    assert "does not match its raw output" in text
    assert forged["id"] in text


@pytest.mark.parametrize(
    ("name", "path", "value"),
    [
        ("lora-c2-s1-4bit", ["base", "quantisation"], "none"),
        ("lora-c2-s1", ["base", "quantisation"], "4bit"),
        ("base-b1", ["prompt", "version"], "v1"),
        ("base-b1", ["prompt", "version"], "v99"),
        ("base-b1", ["prompt", "hash"], "0" * 12),
        ("base-b1", ["constrained"], True),
        ("base-b1", ["base", "revision"], "0" * 40),
        ("base-b1", ["base", "model"], "someone/else"),
        ("lora-c2-s1", ["prompt", "hash"], "0" * 12),  # this run recorded no prompt hash
        ("lora-c2-s1", ["training", "seed"], 2),
        ("lora-c2-s1", ["training", "config"], "C3"),
    ],
)
def test_claim_must_match_the_run_record(name, path, value):
    assert path[-1] in problems(changed(example(name), path, value), Study())


@pytest.mark.parametrize(
    ("recorded", "field"),
    [({"prompt_hash": "0" * 12}, "prompt.hash"), ({"precision": "bf16"}, "base.precision")],
)
def test_run_record_must_match_the_claim(study_copy, recorded, field):
    edit_record(study_copy, "B1", **recorded)
    assert f"{field} is" in problems(example("base-b1"), study_copy)


def test_few_shot_run_is_not_registered_as_zero_shot(study_copy):
    edit_record(study_copy, "B1", k=5)
    assert "few-shot" in problems(example("base-b1"), study_copy)


def test_lora_run_is_not_registered_as_the_base_model():
    path = Study().predictions_path("L1-C2-s1")
    c = changed(example("base-b1"), ["predictions", "system"], "L1-C2-s1")
    c = changed(c, ["predictions", "sha256"], sha256_file(path))
    assert "backend" in problems(c, Study())


def test_adapter_hash_must_match_freeze():
    c = changed(example("lora-c2-s3"), ["adapter", "sha256"], "0" * 64)
    assert "freeze.json" in problems(c, Study())


def test_adapter_must_belong_to_the_predictions():
    """Seed 3's adapter with seed 1's predictions."""
    s1, s3 = example("lora-c2-s1"), example("lora-c2-s3")
    c = changed(s3, ["predictions"], s1.predictions.model_dump())
    assert "L1-C2-s1" in problems(c, Study())


def test_stamped_evidence_needs_a_stamp():
    c = changed(example("lora-c2-s3"), ["adapter", "evidence"], "stamped")
    assert "adapter hash" in problems(c, Study())


def test_stamp_must_be_this_adapter(study_copy):
    edit_record(study_copy, "bench-L1-4bit", adapter_sha256="0" * 64)
    assert "adapter hash" in problems(example("lora-c2-s1-4bit"), study_copy)


def test_reproduced_evidence_needs_identical_output(study_copy):
    path = study_copy.predictions_path("bench-L1-none")
    records = [json.loads(x) for x in path.read_text().splitlines()]
    records[0]["raw"] += " "
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert "bench-L1-none" in problems(example("lora-c2-s1"), study_copy)


def test_reproduced_by_must_be_stamped():
    c = changed(example("lora-c2-s1"), ["adapter", "reproduced_by"], "L1-C2-s1")
    assert "L1-C2-s1" in problems(c, Study())


def test_adapter_bytes_checked():
    assert "downloaded" in problems(example("lora-c2-s1"), Study(), lambda a: iter([b"wrong"]))


def test_matching_adapter_bytes_pass(study_copy):
    """The adapter hash is replaced everywhere by the hash of a small fake file."""
    c = example("lora-c2-s1")
    fake = hashlib.sha256(b"fake adapter").hexdigest()
    freeze = study_copy.root / "results/freeze.json"
    freeze.write_text(freeze.read_text().replace(c.adapter.sha256, fake))
    edit_record(study_copy, "bench-L1-none", adapter_sha256=fake)
    c = changed(c, ["adapter", "sha256"], fake)
    verify_candidate(c, study_copy, lambda a: iter([b"fake ", b"adapter"]))


def test_fetch_failure_is_unverifiable():
    def offline(adapter):
        raise httpx.ConnectError("no network")
        yield b""

    with pytest.raises(UnverifiableError, match="could not verify"):
        verify_candidate(example("lora-c2-s1"), Study(), offline)


def test_regex_live_matches_saved():
    lines = Study().predictions_path("R0").read_text().splitlines()
    saved = {r["id"]: r["raw"] for r in map(json.loads, lines)}
    rows = load_split("val")
    assert len(rows) == 50
    assert [r["id"] for r in rows if run(r) != saved[r["id"]]] == []
