"""Reader geometry for InkSweep renders. Use a linear ramp so the expected planes are exact."""
import json

import numpy as np
import pytest

from inksweep import io as iox
from inksweep.bench import crop_surface
from inksweep.sweep import Sweep, SweepConfig
from test_sweep import fake_spec


def render(tmp_path, scale=1, step=1, renderer="inksweep.render (test)"):
    meta = dict(renderer=renderer, voxel_size_um=9, render_scale=scale, step=step)
    side = int(48 * scale)
    values = 112 + 4 * step * np.arange(-6, 7)
    layers = np.broadcast_to(values[:, None, None], (13, side, side)).astype(np.uint8)
    path = iox.write_zarr_layers(tmp_path / "layers.zarr", layers, attrs={"inksweep_render": meta})
    (tmp_path / "surface.json").write_text(json.dumps(meta))
    return path


def sweep(tmp_path, surface, mode="exact"):
    cfg = SweepConfig(depths=[0], orientations=("forward",), mode=mode, resample_threads=1)
    return Sweep(surface, tmp_path / "maps", cfg, device="cpu")


@pytest.mark.parametrize("scale,step,limit", [(1, 1, 4), (2, .5, 2), (.5, 2, 5), (1, -2, 5), (2, 1, 4)])
@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_render_grid_and_depth(tmp_path, scale, step, limit, mode):
    path = render(tmp_path, scale, step)
    spec = fake_spec()
    for source in (tmp_path, path):
        surface = iox.open_surface(source)
        assert surface.voxel_size_um == 9 / scale
        job = sweep(tmp_path, surface, mode)
        assert job.model_shape(spec) == (48, 48)
        for d in range(-6, 7):
            assert job.depth_ok(spec, d) == (abs(d) <= limit)
        for orientation in ("forward", "reverse"):
            canvas = job.canvas(spec, 0, orientation, (0, 0)).numpy()
            target = 112 + 4 * np.sign(step) * np.arange(-2, 3)
            if orientation == "reverse":
                target = target[::-1]
            np.testing.assert_array_equal(canvas, np.broadcast_to(target[:, None, None], (5, 48, 48)))


@pytest.mark.parametrize("ct,scale,step,xy,z", [
    (4.8, .75, 1.5, 6.4, 7.2),
    (9.6, 1.5, 1, 6.4, 9.6),
    (6.4, 1, 1.5, 6.4, 9.6),
    (3.2, .5, -3, 6.4, 9.6),
    (6., .75, 1.6, 8., 9.6),
])
def test_decimal_render_pitch(tmp_path, ct, scale, step, xy, z):
    meta = dict(renderer="inksweep.render", voxel_size_um=ct, render_scale=scale, step=step)
    layers = np.broadcast_to(np.arange(15, dtype=np.uint8)[:, None, None], (15, 40, 60)).copy()
    path = iox.write_zarr_layers(tmp_path / "layers.zarr", layers, attrs={"inksweep_render": meta})
    (tmp_path / "surface.json").write_text(json.dumps(meta))
    for source in (tmp_path, path):
        surface = iox.open_surface(source)
        assert surface.voxel_size_um == xy
        assert surface.layer_spacing_um == z
        spec = fake_spec().with_options(voxel_size_um=8., resample_tolerance=.2)
        canvas = sweep(tmp_path, surface).canvas(spec, 0, "forward", (0, 0))
        np.testing.assert_array_equal(canvas.numpy(), layers[5:10])


def test_crop_keeps_layer_spacing_and_scalar_override_wins(tmp_path):
    path = render(tmp_path, 2, 2)
    for source in (tmp_path, path):
        crop = crop_surface(iox.open_surface(source), (0, 64), (0, 64))
        job = sweep(tmp_path, crop)
        assert job.model_shape(fake_spec()) == (32, 32)
        assert job.depth_ok(fake_spec(), 5)
        manual = sweep(tmp_path, iox.open_surface(source, voxel_size_um=9))
        assert manual.model_shape(fake_spec()) == (96, 96)
        assert not manual.depth_ok(fake_spec(), 5)
        np.testing.assert_array_equal(manual.canvas(fake_spec(), 0, "forward", (0, 0)), manual.vol_cpu[4:9])


def test_only_inksweep_interprets_scale_and_step(tmp_path):
    render(tmp_path, 2, 2, renderer="other")
    job = sweep(tmp_path, iox.open_surface(tmp_path))
    np.testing.assert_array_equal(job.canvas(fake_spec(), 0, "forward", (0, 0)), job.vol_cpu[4:9])


def test_resume_checks_layer_spacing(tmp_path):
    render(tmp_path, step=2)
    spec = fake_spec()
    job = sweep(tmp_path, iox.open_surface(tmp_path))
    assert len(job.run_reader(spec, None)) == 1
    assert not job.run_reader(spec, None)
    # The layers and XY pixel size are identical. Only the layer spacing changes.
    manual = sweep(tmp_path, iox.open_surface(tmp_path, voxel_size_um=9))
    with pytest.raises(RuntimeError, match="spacing|surface"):
        manual.run_reader(spec, None)


@pytest.mark.parametrize("scale,step,shape", [(1.05, 2, (54, 56)), (2, 1.05, (50, 51))])
def test_tolerance_is_per_axis(tmp_path, scale, step, shape):
    path = render(tmp_path, scale, step)
    surface = iox.open_surface(path)
    job = sweep(tmp_path, surface)
    spec = fake_spec()
    pad = (4, 6)
    assert job.model_shape(spec, pad) == shape
    canvas = job.canvas(spec, 0, "forward", pad).numpy()
    assert canvas.shape == (5, *shape)
    assert not canvas[:, 0, :].any()
    if step == 2:
        np.testing.assert_array_equal(canvas[:, 10, 10], 112 + 4 * np.arange(-2, 3))
    else:
        np.testing.assert_array_equal(canvas[:, 10, 10], surface.read()[4:9, 0, 0])


def test_zero_step_can_be_read_but_not_swept(tmp_path):
    path = render(tmp_path, step=0)
    surface = iox.open_surface(path)
    assert surface.n_layers == 13
    with pytest.raises(ValueError, match="layer spacing"):
        sweep(tmp_path, surface)


@pytest.mark.parametrize("key,value", [("step", True), ("step", "nan"), ("render_scale", 0), ("render_scale", -1)])
def test_invalid_render_geometry(tmp_path, key, value):
    render(tmp_path)
    path = tmp_path / "surface.json"
    meta = json.loads(path.read_text())
    meta[key] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="render"):
        iox.open_surface(tmp_path)
    assert iox.open_surface(tmp_path, voxel_size_um=8).voxel_size_um == 8


@pytest.mark.parametrize("step", [1, 2])
def test_legacy_ct_pitch_marker(tmp_path, step):
    render(tmp_path, step=step)
    spec = fake_spec()
    legacy = sweep(tmp_path, iox.open_surface(tmp_path, voxel_size_um=9))
    legacy.run_reader(spec, None)
    path = legacy.done_path(spec, legacy.cfg.side("forward"), 0)
    rec = json.loads(path.read_text())
    rec.pop("spacing_um", None)
    path.write_text(json.dumps(rec))
    current = sweep(tmp_path, iox.open_surface(tmp_path))
    if step == 1:
        assert not current.run_reader(spec, None)
    else:
        with pytest.raises(RuntimeError, match="spacing|surface"):
            current.run_reader(spec, None)


@pytest.mark.parametrize("side,depth", [("reading", -1), ("reading", 0), ("blind", 1)])
@pytest.mark.parametrize("spacing", [[4.5, 9], [9, 18]])
def test_redraw_checks_selected_map_spacing_before_writing(tmp_path, side, depth, spacing):
    from inksweep import ensemble as ens

    path = render(tmp_path, scale=2, step=2)
    surface = iox.open_surface(path)
    cfg = ens.EnsembleConfig(["fake"], [-1], [1], display_depth=0, grey=False)
    values = np.full(surface.shape[1:], .5, np.float32)
    for selected in {("reading", -1), (side, depth), ("blind", -1)}:
        iox.write_tif(ens.map_file(tmp_path, "fake", *selected), values)
    marker = tmp_path / "ink" / "fake" / ".done" / f"{side}_d{depth:+03d}.json"
    iox.write_json(marker, dict(spacing_um=[4.5, 18]))
    ens.compute(tmp_path, surface, cfg)

    valid = tmp_path / "ink" / "valid.tif"
    valid.write_bytes(b"previous mask")
    iox.write_json(marker, dict(spacing_um=spacing))
    with pytest.raises(RuntimeError, match="spacing"):
        ens.compute(tmp_path, surface, cfg)
    assert valid.read_bytes() == b"previous mask"

    # A different blind depth is outside this redraw, even if its map exists.
    marker.rename(marker.with_name("blind_d-01.json"))
    ens.compute(tmp_path, surface, cfg)


@pytest.mark.parametrize("override,xy,z", [(None, 4.5, 18.0), (9.900001, 9.900001, 9.900001)])
def test_bench_reports_effective_input_spacing(tmp_path, monkeypatch, override, xy, z):
    from inksweep import bench

    path = render(tmp_path, scale=2, step=-2)
    monkeypatch.setattr(bench, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(bench, "resolve_checkpoints", lambda *args: ({"fake": None}, {}))
    report = bench.bench(str(path), ["fake"], [0], [{"mode": "exact"}], str(tmp_path / "run"),
                         ckpt_dir="", download=False, device="cpu", rows=(0, 80), voxel_um=override)
    assert report["configs"][0]["readers"]["fake"]["maps"] == 1
    assert report["voxel_size_um"] == xy
    assert report["layer_spacing_um"] == z
    assert f"{xy} µm per pixel, {z} µm per layer" in bench.markdown(report)

    del report["voxel_size_um"], report["layer_spacing_um"]
    assert "µm" not in bench.markdown(report)


@pytest.mark.parametrize("field,value", [("render_scale", 1), ("step", 1), ("voxel_size_um", 8)])
def test_stale_render_metadata(tmp_path, field, value):
    path = render(tmp_path, scale=2, step=-2)
    sidecar = tmp_path / "surface.json"
    meta = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps({**meta, field: value}))
    with pytest.raises(ValueError, match="inconsistent render spacing"):
        iox.open_surface(tmp_path)
    assert iox.open_surface(path).layer_spacing_um == 18.
    assert iox.open_surface(tmp_path, voxel_size_um=9).voxel_size_um == 9.


def test_render_spacing_with_equivalent_or_missing_manifest(tmp_path):
    path = render(tmp_path, scale=2, step=-2)
    sidecar = tmp_path / "surface.json"
    # Both describe 4.5 µm per pixel and 18 µm per layer.
    meta = dict(renderer="inksweep.render", voxel_size_um=4.5, render_scale=1, step=4, sample="renamed")
    sidecar.write_text(json.dumps(meta))
    assert iox.open_surface(tmp_path).meta == meta
    sidecar.unlink()
    for source in (tmp_path, path):
        surface = iox.open_surface(source)
        assert (surface.voxel_size_um, surface.layer_spacing_um) == (4.5, 18.)


@pytest.mark.parametrize("bad", [{}, {"voxel_size_um": True}, {"voxel_size_um": "unknown"},
                                  pytest.param({"voxel_size_um": 10**400}, id="overflow")])
def test_render_requires_ct_pitch(tmp_path, bad):
    malformed = dict(renderer="inksweep.render", **bad)
    path = iox.write_zarr_layers(tmp_path / "layers.zarr", np.ones((3, 4, 5), np.uint8),
                                 attrs={"inksweep_render": malformed})
    side = tmp_path / "surface.json"
    side.write_text(json.dumps(dict(renderer="inksweep.render", voxel_size_um=9)))
    for source in (path, tmp_path):
        with pytest.raises(ValueError, match="voxel size"):
            iox.open_surface(source)
        assert iox.open_surface(source, voxel_size_um=7).voxel_size_um == 7


def test_sidecar_only_render_defaults(tmp_path):
    iox.write_zarr_layers(tmp_path / "layers.zarr", np.ones((3, 4, 5), np.uint8))
    side = tmp_path / "surface.json"
    meta = dict(renderer="inksweep.render", voxel_size_um=True, voxel_um="9")
    side.write_text(json.dumps(meta))
    surface = iox.open_surface(tmp_path)
    assert (surface.voxel_size_um, surface.layer_spacing_um) == (9., 9.)
    del meta["voxel_um"]
    side.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="voxel size"):
        iox.open_surface(tmp_path)


@pytest.mark.parametrize("sidecar", [{"sample": "w00"}, {"volume_id": "CT", "notes": "test"}])
def test_annotation_keeps_embedded_render_spacing(tmp_path, sidecar):
    path = render(tmp_path, scale=2, step=-2)
    (tmp_path / "surface.json").write_text(json.dumps(sidecar))
    surface = iox.open_surface(tmp_path)
    assert surface.meta == sidecar
    assert (surface.voxel_size_um, surface.layer_spacing_um) == (4.5, 18.)
    assert surface.layer_spacing_um == iox.open_surface(path).layer_spacing_um
    manual = iox.open_surface(tmp_path, voxel_size_um=7)
    assert (manual.voxel_size_um, manual.layer_spacing_um) == (7, None)


@pytest.mark.parametrize("sidecar", [{"voxel_um": 8}, {"renderer": "other"}, {"render_scale": 2}, {"step": -1}])
def test_sidecar_geometry_takes_precedence(tmp_path, sidecar):
    render(tmp_path, scale=2, step=-2)
    (tmp_path / "surface.json").write_text(json.dumps(sidecar))
    surface = iox.open_surface(tmp_path)
    assert (surface.voxel_size_um, surface.layer_spacing_um) == (sidecar.get("voxel_um"), None)


@pytest.mark.parametrize("bad", [[True, 1], [1, True], [True, True]])
def test_boolean_pitch_cannot_confirm_redraw(tmp_path, bad):
    from inksweep import ensemble as ens

    path = render(tmp_path)
    surface = iox.open_surface(path, voxel_size_um=1)
    cfg = ens.EnsembleConfig(["fake"], [0], [0], display_depth=0, grey=False)
    iox.write_tif(ens.map_file(tmp_path, "fake", "reading", 0), np.full(surface.shape[1:], .5, np.float32))
    marker = tmp_path / "ink/fake/.done/reading_d+00.json"
    iox.write_json(marker, dict(spacing_um=[1, 1.]))
    ens.compute(tmp_path, surface, cfg)
    valid = tmp_path / "ink/valid.tif"
    valid.write_bytes(b"previous mask")
    iox.write_json(marker, dict(spacing_um=bad))
    with pytest.raises(RuntimeError, match="spacing"):
        ens.compute(tmp_path, surface, cfg)
    assert valid.read_bytes() == b"previous mask"


def test_resume_rejects_explicit_null_spacing(tmp_path):
    path = render(tmp_path)
    job = sweep(tmp_path, iox.open_surface(path))
    spec = fake_spec()
    assert len(job.run_reader(spec, None)) == 1
    marker = job.done_path(spec, job.cfg.side("forward"), 0)
    rec = json.loads(marker.read_text())
    rec["spacing_um"] = None
    marker.write_text(json.dumps(rec))
    with pytest.raises(RuntimeError, match="spacing"):
        job.run_reader(spec, None)


@pytest.mark.parametrize("problem", ["duplicate", "broken_link"])
def test_unreadable_map_spacing_stops_resume_and_redraw(tmp_path, problem):
    from inksweep import ensemble as ens

    surface = iox.open_surface(render(tmp_path))
    job = sweep(tmp_path, surface)
    spec = fake_spec()
    orientation = job.cfg.reading
    job.run_reader(spec, None, orientations=[orientation])
    assert job.is_done(spec, orientation, 0)
    marker = job.done_path(spec, "reading", 0)
    if problem == "duplicate":
        # The last value matches the current surface, hiding the conflicting first value.
        rec = json.loads(marker.read_text())
        rec["spacing_um"] = [job.voxel_um, job.layer_um]
        marker.write_text('{"spacing_um":[9,18],' + json.dumps(rec)[1:])
    else:
        marker.unlink()
        marker.symlink_to("missing.json")

    with pytest.raises(RuntimeError, match="completion"):
        job.is_done(spec, orientation, 0)
    cfg = ens.EnsembleConfig([spec.name], [0], [0], display_depth=0, grey=False)
    with pytest.raises(RuntimeError, match="completion"):
        ens.compute(job.out, surface, cfg)
