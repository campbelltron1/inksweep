"""Hecate source selection without downloading the release or weights."""
import hashlib
import os
import py_compile
import sys
from types import ModuleType

import pytest

from inksweep.readers import hecate


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "hecate.py"
    path.write_bytes(b"version = 1\n")
    monkeypatch.setattr(hecate, "CODE_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.delitem(sys.modules, "hecate_released", raising=False)
    return path


def test_hecate_preserves_unrelated_module(source, monkeypatch):
    other = ModuleType("hecate_released")
    monkeypatch.setitem(sys.modules, "hecate_released", other)
    module = hecate.import_hecate(source)
    assert module.version == 1
    assert sys.modules["hecate_released"] is other


def test_hecate_ignores_stale_bytecode(source):
    source.write_bytes(b"version = 0\n")
    stamp = source.stat().st_mtime_ns
    py_compile.compile(str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    source.write_bytes(b"version = 1\n")
    os.utime(source, ns=(stamp, stamp))
    assert hecate.import_hecate(source).version == 1


def test_hecate_checks_source_on_every_load(source):
    module = hecate.import_hecate(source)
    assert module.__file__ == str(source)
    assert "hecate_released" not in sys.modules
    source.write_bytes(b"raise AssertionError\n")
    with pytest.raises(RuntimeError, match="!= pinned"):
        hecate.import_hecate(source)
