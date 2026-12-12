"""Redraw scale bars from the same uncalibrated surface used for a run."""
import json
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

from inksweep import ensemble, runner
from inksweep.cli import main


@pytest.mark.parametrize("name", [None, "w00"])
def test_run_then_redraw_relative_surface(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(123)
    tifffile.imwrite("scan.tif", rng.integers(1, 256, (5, 64, 640), dtype=np.uint8), photometric="minisblack")
    out = tmp_path / "run"
    models = ["hecate", "dnative"]
    for model in models:
        runner.iox.write_tif(ensemble.map_file(out, model, "reading", 0), rng.random((64, 640), dtype=np.float32))
    empty = {model: [] for model in models}
    monkeypatch.setattr(runner, "resolve_checkpoints", lambda *args: (empty, empty))
    monkeypatch.setattr(runner, "Sweep", Mock(return_value=Mock(load_seconds=0, run_reader=lambda *a, **kw: [])))
    monkeypatch.setattr(runner, "software", dict)
    runner.run("scan.tif", str(out), models, runner.SweepConfig(depths=[0]), devices=["cpu"], voxel_um=20, name=name,
               ensemble_cfg=dict(models=models, stat_depths=[0], write_depths=[0], display_depth=0))
    preview = out / "ink/preview_d+00.png"
    original = preview.read_bytes()
    grey = sorted((out / "ink/grey").iterdir())
    stats = (out / "ink/stats.json").read_bytes()
    manifest = (out / "ink.json").read_bytes()
    monkeypatch.chdir(out)
    assert main(["ensemble", ".", "--surface", "../scan.tif"]) == 0
    assert preview.read_bytes() == original
    assert sorted((out / "ink/grey").iterdir()) == grey
    assert (out / "ink/stats.json").read_bytes() == stats
    assert (out / "ink.json").read_bytes() == manifest


@pytest.fixture
def redraw(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "scan"
    (path / "layers").mkdir(parents=True)
    tifffile.imwrite(path / "layers/0.tif", np.ones((16, 32), dtype=np.uint8))
    compute = Mock(return_value={})
    monkeypatch.setattr(ensemble, "compute", compute)

    def run(surface, settings, *flags):
        saved = dict(readers={"hecate": {}}, surface=surface, ensemble_settings=settings)
        (tmp_path / "ink.json").write_text(json.dumps(saved))
        assert main(["ensemble", ".", "--surface", "scan", *flags]) == 0
        return compute.call_args.args[2].voxel_um

    return run, dict(path=str(path), shape=[1, 16, 32]), compute


def test_calibration_requires_matching_surface(redraw, tmp_path):
    run, scan, _ = redraw
    settings = dict(voxel_um=2.4)
    for other in (None, {}, dict(scan, path="scan"), dict(scan, path=str(tmp_path / "other/scan")),
                  dict(scan, shape=[2, 16, 32]), dict(scan, kind="zarr")):
        assert run(other, settings) is None
    assert run(scan, settings) == 2.4
    assert run(dict(scan, voxel_size_um=9), {}) == 9
    assert run(scan, {}) is None


@pytest.mark.parametrize("bad", [True, "2.4", 0, -1, float("nan"), float("inf"), 10**400])
def test_bad_saved_scale_only_matters_when_inherited(redraw, tmp_path, bad):
    run, scan, compute = redraw
    with pytest.raises(RuntimeError, match=r"ink.json.*ensemble_settings\.voxel_um"):
        run(scan, dict(voxel_um=bad))
    with pytest.raises(RuntimeError, match=r"ink.json.*surface\.voxel_size_um"):
        run(dict(scan, voxel_size_um=bad), {})
    compute.assert_not_called()
    (tmp_path / "scan/surface.json").write_text('{"voxel_size_um": 6}')
    assert run(scan, dict(voxel_um=bad)) == 6
    assert run(scan, dict(voxel_um=bad), "--voxel-um", "7") == 7


def test_conflicting_saved_scales(redraw):
    run, scan, compute = redraw
    with pytest.raises(RuntimeError, match=r"ink.json.*voxel"):
        run(dict(scan, voxel_size_um=7), dict(voxel_um=8))
    compute.assert_not_called()


def test_redraw_name_is_independent_of_voxel_override(redraw):
    run, scan, compute = redraw
    run(dict(scan, name="w00"), {}, "--voxel-um", "6")
    assert compute.call_args.args[1].name == "w00"
    run(dict(scan, name="w00", shape=[2, 16, 32]), {})
    assert compute.call_args.args[1].name == "scan"


@pytest.mark.parametrize("bad", [42, "", " ", "a/b", "a\\b", "a:b", "a\0b"])
def test_saved_name_must_be_a_filename_component(redraw, bad):
    run, scan, compute = redraw
    with pytest.raises(RuntimeError, match=r"ink.json.*surface\.name"):
        run(dict(scan, name=bad), {})
    compute.assert_not_called()
    run(dict(scan, name=bad), {}, "--name", "override")
    assert compute.call_args.args[1].name == "override"
