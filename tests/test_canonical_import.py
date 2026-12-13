"""Exercise the two Python files selected by INKSWEEP_VILLA_DIR without weights."""
import os
import sys
from types import ModuleType

import pytest

from inksweep.readers import canonical


def checkout(root, version):
    folder = root / "ink-detection/optimized_inference"
    (folder / "models").mkdir(parents=True)
    (folder / "models/__init__.py").touch()
    (folder / "model_resnet3d_3d_decoder.py").write_text(
        f"from models.resnetall import generate_model\nversion = {version}\n"
    )
    helper = folder / "models/resnetall.py"
    helper.write_text(f"def generate_model(): return {version}\n")
    return helper


@pytest.fixture
def imports(monkeypatch):
    keys = ("models", "models.resnetall", "model_resnet3d_3d_decoder")
    for key in keys:
        monkeypatch.setitem(sys.modules, key, ModuleType(key))
        del sys.modules[key]
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return keys


def test_switch_villa_checkouts(tmp_path, monkeypatch, imports):
    a, b = tmp_path / "a", tmp_path / "b"
    checkout(a, 1)
    helper = checkout(b, 2)
    original = sys.path.copy()
    for root, version in [(a, 1), (b, 2), (a, 1)]:
        monkeypatch.setenv("INKSWEEP_VILLA_DIR", str(root))
        decoder = canonical._import_decoder_module()
        assert (decoder.version, decoder.generate_model()) == (version, version)
    stamp = helper.stat().st_mtime_ns
    helper.write_text("def generate_model(): return 3\n")
    os.utime(helper, ns=(stamp, stamp))
    monkeypatch.setenv("INKSWEEP_VILLA_DIR", str(b))
    decoder = canonical._import_decoder_module()
    assert (decoder.version, decoder.generate_model()) == (2, 3)
    assert sys.path == original
    assert all(key not in sys.modules for key in imports)


def test_respect_existing_modules(tmp_path, monkeypatch, imports):
    checkout(tmp_path, 1)
    monkeypatch.setenv("INKSWEEP_VILLA_DIR", str(tmp_path))
    other = {key: ModuleType(key) for key in imports}
    sys.modules.update(other)
    decoder = canonical._import_decoder_module()
    assert decoder.version == decoder.generate_model() == 1
    assert all(sys.modules[key] is module for key, module in other.items())


def test_missing_local_backbone(tmp_path, monkeypatch, imports):
    checkout(tmp_path, 1).unlink()
    monkeypatch.setenv("INKSWEEP_VILLA_DIR", str(tmp_path))
    foreign = ModuleType("models.resnetall")
    foreign.generate_model = lambda: 0
    sys.modules["models.resnetall"] = foreign
    original = sys.path.copy()
    with pytest.raises(FileNotFoundError, match="resnetall"):
        canonical._import_decoder_module()
    assert sys.path == original
    assert sys.modules["models.resnetall"] is foreign
