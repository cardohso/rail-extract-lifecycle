import copy

import pytest
import yaml

from conftest import EXAMPLES
from lifecycle.candidate import load_candidate, load_candidates
from lifecycle.errors import LifecycleError, VerificationError
from lifecycle.study import Study


def paths(node, prefix=()):
    """Every key in a nested mapping, as a path."""
    for key, value in node.items():
        yield (*prefix, key)
        if isinstance(value, dict):
            yield from paths(value, (*prefix, key))


def all_fields():
    for file in sorted(EXAMPLES.glob("*.yaml")):
        for path in paths(yaml.safe_load(file.read_text())):
            yield pytest.param(file.name, path, id=f"{file.stem}:{'.'.join(path)}")


def edit(directory, name, change):
    file = directory / name
    data = yaml.safe_load(file.read_text())
    change(data)
    file.write_text(yaml.safe_dump(data))
    return file


def put(path, value):
    def change(data):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    return change


def test_examples_load():
    loaded = load_candidates(EXAMPLES)
    assert [(c.version, c.id) for c in loaded] == [
        (1, "regex-r0"),
        (2, "base-b1"),
        (3, "lora-c2-s1"),
        (4, "lora-c2-s3"),
        (5, "lora-c2-s1-4bit"),
    ]


def test_empty_directory_has_no_candidates(tmp_path):
    assert load_candidates(tmp_path) == []


@pytest.mark.parametrize(("name", "path"), list(all_fields()))
def test_missing_field_fails(candidate_dir, name, path):
    def drop(data):
        for key in path[:-1]:
            data = data[key]
        del data[path[-1]]

    file = edit(candidate_dir, name, drop)
    with pytest.raises(VerificationError) as e:
        load_candidate(file)
    assert name in str(e.value)
    assert path[-1] in str(e.value)


@pytest.mark.parametrize("path", [("note",), ("adapter", "note")])
def test_unknown_field_fails(candidate_dir, path):
    file = edit(candidate_dir, "lora-c2-s1.yaml", put(path, "x"))
    with pytest.raises(VerificationError, match="note"):
        load_candidate(file)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("study_commit",), "6d505ea"),
        (("base", "revision"), "main"),
        (("adapter", "revision"), "35475698"),
        (("adapter", "sha256"), "a14c3873"),
        (("predictions", "sha256"), "A" * 64),
        (("predictions", "system"), "../R0"),
        (("adapter", "path"), "../x/adapter_model.safetensors"),
        (("version",), 0),
    ],
)
def test_bad_value_fails(candidate_dir, path, value):
    file = edit(candidate_dir, "lora-c2-s1.yaml", put(path, value))
    with pytest.raises(VerificationError, match=path[-1]):
        load_candidate(file)


def test_file_name_must_be_the_id(candidate_dir):
    file = (candidate_dir / "regex-r0.yaml").rename(candidate_dir / "other.yaml")
    with pytest.raises(VerificationError, match="regex-r0"):
        load_candidate(file)


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "id: [unclosed"])
def test_not_a_mapping_fails(tmp_path, text):
    file = tmp_path / "x.yaml"
    file.write_text(text)
    with pytest.raises(VerificationError, match="x.yaml"):
        load_candidate(file)


def test_duplicate_version_names_both_files(candidate_dir):
    edit(candidate_dir, "lora-c2-s1-4bit.yaml", put(("version",), 4))
    with pytest.raises(VerificationError) as e:
        load_candidates(candidate_dir)
    assert "lora-c2-s3.yaml" in str(e.value)
    assert "lora-c2-s1-4bit.yaml" in str(e.value)


def test_version_gap_fails(candidate_dir):
    (candidate_dir / "base-b1.yaml").unlink()
    with pytest.raises(VerificationError, match="version 2"):
        load_candidates(candidate_dir)


def test_reproduced_by_only_with_reproduced_evidence(candidate_dir):
    def change(data):
        data["adapter"] = copy.deepcopy(data["adapter"]) | {"evidence": "by-name"}

    with pytest.raises(VerificationError, match="reproduced_by"):
        load_candidate(edit(candidate_dir, "lora-c2-s1.yaml", change))


def test_uninitialised_submodule(tmp_path):
    with pytest.raises(LifecycleError, match="git submodule update --init"):
        Study(tmp_path)


def test_study_commit_is_the_pin():
    assert Study().commit() == "6d505eab30eb520d009d993a83ce8e35d54f5767"
