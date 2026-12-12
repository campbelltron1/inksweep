import os
import py_compile
import sys
from hashlib import sha256

import pytest

from inksweep.readers import load_plugin

PLUGIN = """from dataclasses import replace
from test_sweep import fake_spec
from .label import LABEL
READER = replace(fake_spec(), notes=LABEL + 'one')
"""


@pytest.mark.parametrize("is_package", [False, True])
def test_dotted_plugin_executes_and_hashes_source(tmp_path, monkeypatch, is_package):
    package = tmp_path / "ink_test_package"
    package.mkdir()
    (package / "__init__.py").touch()
    target = package / "variant.py"
    name = "ink_test_package.variant"
    if is_package:
        target = package / "__init__.py"
        name = "ink_test_package"
    (package / "label.py").write_text("LABEL = 'relative-'\n")
    target.write_text(PLUGIN)
    py_compile.compile(str(target), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    before = target.stat()
    edited = PLUGIN.replace("'one'", "'two'")
    target.write_text(edited)
    os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        reader = load_plugin(name)
        assert reader.notes == "relative-two"
        assert reader._plugin_source_sha256 == sha256(edited.encode()).hexdigest()
        target.write_text(PLUGIN)  # a cached module still runs the previously loaded code
        assert load_plugin(name)._plugin_source_sha256 == reader._plugin_source_sha256
        if not is_package:
            assert sys.modules["ink_test_package"].variant is sys.modules[name]
    finally:
        for key in list(sys.modules):
            if key == "ink_test_package" or key.startswith("ink_test_package."):
                sys.modules.pop(key)


@pytest.mark.parametrize("as_file", [True, False])
def test_sourceless_plugin_still_imports(tmp_path, monkeypatch, as_file):
    source = tmp_path / "ink_test_bytecode.py"
    source.write_text("from test_sweep import fake_spec\nREADER = fake_spec()\n")
    py_compile.compile(str(source), cfile=str(source.with_suffix(".pyc")), doraise=True)
    source.unlink()
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        reader = load_plugin(str(source.with_suffix(".pyc")) if as_file else "ink_test_bytecode")
        assert reader.name == "fake"
        assert reader._plugin_source_sha256 is None
    finally:
        sys.modules.pop("inksweep_plugin_ink_test_bytecode" if as_file else "ink_test_bytecode", None)


def test_failed_import_cleans_up_module_and_finder(tmp_path, monkeypatch):
    (tmp_path / "ink_test_bad.py").write_text("raise ValueError('plugin failure')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    finders = list(sys.meta_path)
    with pytest.raises(ValueError, match="plugin failure"):
        load_plugin("ink_test_bad")
    assert "ink_test_bad" not in sys.modules
    assert sys.meta_path == finders


def test_preloaded_plugin_does_not_claim_current_source(tmp_path, monkeypatch):
    import importlib

    path = tmp_path / "ink_test_preloaded.py"
    path.write_text("from test_sweep import fake_spec\nREADER = fake_spec()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module = importlib.import_module("ink_test_preloaded")
        path.write_text("raise AssertionError\n")
        assert load_plugin("ink_test_preloaded") is module.READER
        assert module.READER._plugin_source_sha256 is None
    finally:
        sys.modules.pop("ink_test_preloaded", None)
