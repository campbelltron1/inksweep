"""Readers: the :class:`ReaderSpec` contract, the built-in adapters and plugin loading.

A plugin is a Python module (dotted name or ``.py`` file) that defines ``READER: inksweep.readers.ReaderSpec``; pass it
with ``inksweep run --plugin path/to/reader.py`` and its checkpoint with ``--checkpoint NAME=PATH``.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from hashlib import sha256
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
from typing import Callable

from .spec import ReaderSpec, as_probability_batch

__all__ = ["ReaderSpec", "as_probability_batch", "builtin_readers", "get_reader", "load_plugin", "RECIPES"]

#: Reader lists of named recipes. ``pherc0343``: the four models of the PHerc. 343 First Letters image, in the order
#: of its ensemble (that order fixes the float32 summation of the z-scores).
RECIPES: dict[str, list[str]] = {
    "pherc0343": ["dnative", "hecate", "ink9_s42", "ink9_s43"],
    "best9um": ["readerv3", "d9v4c", "dnative", "hecate", "v8in", "ink9_s43_50-75k"],
}

_FACTORIES: list[Callable[[], dict[str, ReaderSpec]]] = []


def _factories() -> list[Callable[[], dict[str, ReaderSpec]]]:
    if not _FACTORIES:
        from . import canonical, hecate, v8in, villa

        _FACTORIES.extend([villa.builtin_readers, hecate.builtin_readers, v8in.builtin_readers,
                           canonical.builtin_readers])
    return _FACTORIES


def builtin_readers() -> dict[str, ReaderSpec]:
    """Every built-in reader by name (building a spec is cheap: no weights are loaded)."""
    out: dict[str, ReaderSpec] = {}
    for factory in _factories():
        out.update(factory())
    return out


def get_reader(name: str) -> ReaderSpec:
    readers = builtin_readers()
    if name not in readers:
        raise KeyError(f"unknown reader {name!r}; built-in: {', '.join(sorted(readers))}")
    return readers[name]


class _PluginLoader(SourceFileLoader):
    def exec_module(self, module):
        # Hash and compile the same bytes, even if a timestamp-based .pyc looks current.
        source = self.get_data(self.path)
        code = self.source_to_code(source, self.path)
        self.source_hash = sha256(source).hexdigest()
        exec(code, module.__dict__)


def _track_source(spec):
    if spec is not None and type(spec.loader) is SourceFileLoader:
        spec.loader = _PluginLoader(spec.name, spec.loader.path)
    return spec


class _PluginFinder:
    def __init__(self, name: str):
        self.name = name

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name:
            return _track_source(PathFinder.find_spec(fullname, path, target))
        return None


def _import_plugin(name: str):
    # Let Python handle packages, circular imports and caching. Only intercept the
    # requested entry module at the standard path finder's position.
    if name in sys.modules or PathFinder not in sys.meta_path:
        return importlib.import_module(name)
    finder = _PluginFinder(name)
    sys.meta_path.insert(sys.meta_path.index(PathFinder), finder)
    try:
        return importlib.import_module(name)
    finally:
        sys.meta_path.remove(finder)


def load_plugin(target: str) -> ReaderSpec:
    """Import a plugin module (``pkg.module`` or ``/path/reader.py``) and return its ``READER``."""
    if target.endswith(".py") or Path(target).is_file():
        path = Path(target).resolve()
        name = f"inksweep_plugin_{path.stem}"
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {path}")
        _track_source(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    else:
        module = _import_plugin(target)
    reader = getattr(module, "READER", None)
    if not isinstance(reader, ReaderSpec):
        raise TypeError(f"{target}: READER must be an inksweep.readers.ReaderSpec, got {type(reader).__name__}")
    loader = getattr(getattr(module, "__spec__", None), "loader", None)
    source_hash = loader.source_hash if isinstance(loader, _PluginLoader) else None
    key = getattr(module, "READER_RESUME_KEY", None)
    if key is not None:
        if not isinstance(key, str) or not key:
            raise TypeError(f"{target}: READER_RESUME_KEY must be a non-empty string")
        fingerprint = f"inksweep-plugin-key\0{source_hash or ''}\0{key}"
        source_hash = sha256(fingerprint.encode("utf-8", errors="surrogatepass")).hexdigest()
    if source_hash is not None:
        return reader.with_options(_plugin_source_sha256=source_hash)
    return reader
