from pathlib import Path

import pytest
import torch

from inksweep.readers import canonical, villa


@pytest.mark.parametrize("reader, count, expected", [
    ("ink9_s42", 0, 1),
    ("ink9_s42", 2, 1),
    ("ink9_s43_50-75k", 2, 3),
    ("ink9_s43_50-75k", 4, 3),
    ("ink9_s43_50-75k", 6, 3),
    ("dnative", 1, 2),
    ("dnative", 3, 2),
    ("ink9_soup42", 3, 2),
    ("canonical_2um", 0, 1),
    ("canonical_2um", 2, 1),
])
def test_wrong_file_count_fails_before_loading(monkeypatch, reader, count, expected):
    def unexpected(*args):
        pytest.fail("started loading a malformed checkpoint list")

    monkeypatch.setattr(villa, "payload_from_files", unexpected)
    monkeypatch.setattr(canonical, "_import_decoder_module", unexpected)
    spec = (villa.builtin_readers() | canonical.builtin_readers())[reader]
    with pytest.raises(ValueError, match=rf"expected {expected} checkpoint file.*got {count}"):
        spec.load([f"file{i}" for i in range(count)], "cpu")


@pytest.mark.parametrize("kind, members, paths, groups", [
    ("pth", 1, Path("a"), [["a"]]),
    ("pth", 3, ["a", "b", "c"], [["a"], ["b"], ["c"]]),
    ("safetensors+json", 2, ["a", "b", "c", "d"], [["a", "b"], ["c", "d"]]),
    ("safetensors+pth", 1, ["a", "b"], [["a", "b"]]),
])
def test_villa_checkpoint_groups(monkeypatch, kind, members, paths, groups):
    seen = []

    def payload(files, format_name):
        assert format_name == kind
        seen.append(files)
        return {}

    def build(data, source):
        return torch.nn.Identity(), dict(crop_size=[17, 128, 128], preprocessing="tifxyz_robust", amp_dtype=None)

    monkeypatch.setattr(villa, "payload_from_files", payload)
    monkeypatch.setattr(villa, "build_villa_model", build)
    spec = villa.villa_reader("test", [], kind=kind, members=members)
    spec.load(paths, "cpu")
    assert seen == groups
