import subprocess

STUDY_COMMIT = "6d505eab30eb520d009d993a83ce8e35d54f5767"


def test_study_is_pinned_and_importable():
    from rail_extract.labels import ROOT

    assert ROOT.name == "rail-extract-lora"
    head = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    assert head == STUDY_COMMIT
