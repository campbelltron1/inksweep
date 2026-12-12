"""A plugin's callbacks can change while its public settings stay the same."""

import json
import os
import py_compile
from hashlib import sha256

import pytest

from inksweep import io
from inksweep.readers import load_plugin
from inksweep.sweep import Sweep, SweepConfig
from test_sweep import fake_spec, surface_of, synthetic_volume

SOURCE = """from test_sweep import fake_spec
READER = fake_spec().with_options(forward=lambda m, x: m(x) + 0)
"""


def test_file_plugin_hashes_the_executed_source(tmp_path):
    path = tmp_path / "reader.py"
    path.write_text(SOURCE)
    py_compile.compile(str(path), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    stamp = path.stat()
    path.write_text(SOURCE.replace("+ 0", "+ 2"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    reader = load_plugin(str(path))
    assert reader.forward(lambda x: x, 1) == 3
    assert reader._plugin_source_sha256 == sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("interrupt", [False, True])
def test_changed_plugin_cannot_reuse_or_repair_maps(tmp_path, monkeypatch, interrupt):
    path = tmp_path / "reader.py"
    path.write_text(SOURCE)
    spec = load_plugin(str(path))
    cfg = SweepConfig(depths=[0], orientations=("reverse",))
    out = tmp_path / "out"
    sweep = Sweep(surface_of(synthetic_volume()), out, cfg, device="cpu")
    marker = sweep.done_path(spec, "reading", 0)
    if interrupt:
        write = io.write_json

        def stop_before_completion(p, record):
            if p == marker and not record.get("write_pending"):
                raise InterruptedError
            return write(p, record)

        with monkeypatch.context() as fault:
            fault.setattr(io, "write_json", stop_before_completion)
            with pytest.raises(InterruptedError):
                sweep.run_reader(spec, None)
    else:
        assert len(sweep.run_reader(spec, None)) == 1
        assert sweep.run_reader(load_plugin(str(path)), None) == []

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.rglob("*") if p.is_file()}

    before = snapshot()
    path.write_text(SOURCE.replace("+ 0", "+ 2"))
    changed = load_plugin(str(path))
    assert spec.describe() == changed.describe()
    for other in (changed, fake_spec()):
        with pytest.raises(RuntimeError, match="different reader plugin"):
            sweep.run_reader(other, None)
        assert snapshot() == before
    assert len(sweep.run_reader(spec, None)) == int(interrupt)
    assert sweep.run_reader(spec, None) == []


def test_file_plugin_rebuilds_unverified_map_once(tmp_path):
    path = tmp_path / "reader.py"
    path.write_text(SOURCE)
    cfg = SweepConfig(depths=[0], orientations=("reverse",))
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path / "out", cfg, device="cpu")
    spec = fake_spec()
    marker = sweep.done_path(spec, "reading", 0)
    assert len(sweep.run_reader(spec, None)) == 1
    assert "plugin_source_sha256" not in json.loads(marker.read_text())
    assert sweep.run_reader(spec, None) == []
    plugin = load_plugin(str(path)).with_options(stride=spec.stride)
    assert len(sweep.run_reader(plugin, None)) == 1
    assert json.loads(marker.read_text())["plugin_source_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert sweep.run_reader(plugin, None) == []
