"""Local v8-in packages, without a network request or the released weights."""
import os
import py_compile
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

from inksweep.readers.v8in import V8IN_FILES, v8in_reader
from inksweep.runner import resolve_checkpoints


def package(root, version):
    (root / "ink8um").mkdir(parents=True)
    paths = [root / Path(key).relative_to("v8in") for key in V8IN_FILES]
    for path in paths:
        path.touch()
    (root / "ink8um/__init__.py").write_text("from .modeling import InkDetector\n")
    (root / "ink8um/modeling.py").write_text(f"""
from torch import nn

class InkDetector(nn.Module):
    in_depth, tile_size, stride, clip_max = 24, 64, 21, 200
    version = {version}

    @classmethod
    def from_pretrained(cls, folder):
        return cls()
""")
    return paths


@pytest.mark.parametrize("released", [False, True])
def test_v8in_explicit_weights_record_whole_package(tmp_path, released):
    spec = v8in_reader(released)
    paths = package(tmp_path, 1)
    given = {spec.name: paths[:1]}
    files, records = resolve_checkpoints([spec], ".", False, given)
    assert files[spec.name] == list(map(str, paths))
    assert [r["path"] for r in records[spec.name]] == [p.name for p in paths]
    assert given == {spec.name: paths[:1]}


@pytest.mark.parametrize("kind", ["mixed", "duplicate", "wrong", "empty"])
def test_v8in_invalid_package(tmp_path, kind):
    spec = v8in_reader()
    a, b = package(tmp_path / "a", 1), package(tmp_path / "b", 2)
    bad = {"mixed": [a[0], *b[1:]], "duplicate": [*a[:-1], a[1]], "wrong": a[1:2], "empty": []}[kind]
    with pytest.raises(ValueError, match="v8-in"):
        resolve_checkpoints([spec], ".", False, {spec.name: bad})
    with pytest.raises(ValueError, match="v8-in"):
        spec.load(bad, "cpu")


def test_v8in_plugin_with_same_name(tmp_path):
    spec = replace(v8in_reader(), load=lambda *args: None)
    weight = tmp_path / "plugin.bin"
    weight.touch()
    files, _ = resolve_checkpoints([spec], ".", False, {spec.name: [weight]})
    assert files[spec.name] == [str(weight)]


def test_v8in_uses_local_source_on_every_load(tmp_path, monkeypatch):
    spec = v8in_reader()
    a, b = package(tmp_path / "a", 1), package(tmp_path / "b", 2)
    # A notebook may already have imported a different installation.
    other = ModuleType("ink8um")
    monkeypatch.setitem(sys.modules, "ink8um", other)
    original = sys.path.copy()
    monkeypatch.setattr(sys, "path", original.copy())
    assert spec.load(a, "cpu").version == 1
    assert spec.load(b, "cpu").version == 2
    # A same-size edit within one second must not hit a stale .pyc.
    source = b[0].parent / "ink8um/modeling.py"
    py_compile.compile(str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    stamp = source.stat().st_mtime_ns
    source.write_text(source.read_text().replace("version = 2", "version = 3"))
    os.utime(source, ns=(stamp, stamp))
    assert spec.load(b[:1], "cpu").version == 3
    assert sys.modules["ink8um"] is other
    assert sys.path == original
