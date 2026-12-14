"""The ensemble statistics and images against a transcription of the PHerc. 343 ensemble_maps.py arithmetic."""
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from inksweep import ensemble as E
from inksweep import io as iox
from inksweep.cli import main
from inksweep.tiling import depth_tag


def test_pct_hist_equals_numpy_percentile():
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.integers(0, 129, size=rng.integers(10, 5000)) / 128.0
        hist = np.bincount(np.rint(v * 128).astype(int), minlength=129)
        ours = E.pct_hist(hist, np.arange(129) / 128.0, [1.0, 99.5])
        ref = np.percentile(v, [1.0, 99.5])
        assert np.allclose(ours, ref, rtol=0, atol=1e-12)


def write_case(tmp_path, rng, models, depths, h=64, w=80, n_layers=66):
    vol = rng.integers(1, 255, size=(n_layers, h, w), dtype=np.uint8)
    vol[:, :5, :] = 0                                      # invalid rows
    out = tmp_path / "run"
    maps = {}
    for m in models:
        for side in ("reading", "blind"):
            for d in depths:
                if m.startswith("v"):                      # villa-like 8-bit decoded values
                    q = rng.integers(0, 256, size=(h, w)).astype(np.uint8)
                    a = np.clip((q.astype(np.float32) - 64.0) / 128.0, 0, 1)
                else:                                       # continuous (Hecate-like)
                    a = rng.random((h, w), dtype=np.float32)
                maps[(m, side, d)] = a
                iox.write_tif(E.map_file(out, m, side, d), a)
    return vol, out, maps


def reference_stats(vol, maps, models, villa, stat_depths):
    """Transcription of ensemble_maps.py main() up to the ensemble stretch."""
    n66 = vol.shape[0]
    mid = n66 // 2
    valid = (vol > 0).all(0)
    sub = np.zeros_like(valid)
    sub[4::8, 4::8] = True
    sub &= valid
    stats = {}
    subs = {}
    for m in models:
        hist = np.zeros(129 if villa[m] else 65536, np.int64)
        s1 = s2 = 0.0
        n = 0
        sv = []
        for d in stat_depths:
            M = maps[(m, "reading", d)]
            v = M[valid]
            if villa[m]:
                hist += np.bincount(np.rint(v * 128).astype(np.int64), minlength=129)[:129]
            else:
                hist += np.bincount(np.minimum((v * 65536).astype(np.int64), 65535), minlength=65536)
            s1 += float(v.sum(dtype=np.float64))
            s2 += float(np.square(v, dtype=np.float64).sum())
            n += v.size
            sv.append(M[sub].astype(np.float32))
        values = (np.arange(129) / 128.0) if villa[m] else (np.arange(65536) / 65536)
        lo, hi = E.pct_hist(hist, values, [1.0, 99.5])
        mu = s1 / n
        sd = math.sqrt(max(s2 / n - mu * mu, 0.0)) + 1e-6
        stats[m] = dict(p1=lo, p99_5=hi, mean=mu, sd=sd)
        subs[m] = np.stack(sv)
    acc = None
    for m in models:
        z = (subs[m] - stats[m]["mean"]) / stats[m]["sd"]
        acc = z if acc is None else acc + z
    acc /= len(models)
    ens = [float(x) for x in np.percentile(acc.ravel(), [1.0, 99.5])]
    return valid, stats, ens


def test_ensemble_matches_transcription(tmp_path):
    rng = np.random.default_rng(1)
    models = ["vA", "hB", "vC"]
    depths = [-2, -1, 0, 1, 2]
    vol, out, maps = write_case(tmp_path, rng, models, depths)
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=8.64)
    bins = {"vA": "villa129", "vC": "villa129", "hB": "fine"}
    cfg = E.EnsembleConfig(models=models, stat_depths=depths, write_depths=[1], display_depth=1, bins=bins,
                           voxel_um=8.64)
    stats = E.compute(out, surface, cfg)
    villa = {m: bins[m] == "villa129" for m in models}
    valid, ref, ens = reference_stats(vol, maps, models, villa, depths)
    for m in models:
        for k in ("p1", "p99_5", "mean", "sd"):
            assert stats["models"][m][k] == ref[m][k], (m, k)
    assert [stats["ensemble"]["p1"], stats["ensemble"]["p99_5"]] == ens
    # the reading-side ensemble image at d = +1, rotated 180 degrees, invalid black
    acc = None
    for m in models:
        z = (maps[(m, "reading", 1)] - ref[m]["mean"]) / ref[m]["sd"]
        acc = z if acc is None else acc + z
    e = acc / len(models)
    b = (np.clip((e - ens[0]) / max(ens[1] - ens[0], 1e-9), 0, 1) * 255).astype(np.uint8)
    b[~valid] = 0
    img = cv2.imread(str(out / "ink" / "grey" / "syn__ensemble__d+01.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(img, b[::-1, ::-1])
    # stored z-mean and the stretched contract ensemble
    stored = iox.read_tif(out / "ink" / "ensemble" / f"{depth_tag(1)}.tif")
    assert np.array_equal(stored[valid], e.astype(np.float32)[valid])
    u = iox.read_tif(out / "ink" / "ensemble.tif")
    assert u.min() >= 0 and u.max() <= 1 and (u[~valid] == 0).all()
    assert (out / "ink" / "preview_d+01.png").is_file()


def test_blind_side_uses_reading_statistics(tmp_path):
    rng = np.random.default_rng(2)
    models = ["vA", "vB"]
    vol, out, maps = write_case(tmp_path, rng, models, [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=8.64)
    cfg = E.EnsembleConfig(models=models, stat_depths=[0], write_depths=[0], display_depth=0,
                           bins={"vA": "villa129", "vB": "villa129"})
    stats = E.compute(out, surface, cfg)
    s = stats["models"]["vA"]
    valid = (vol > 0).all(0)
    b = (np.clip((maps[("vA", "blind", 0)] - s["p1"]) / max(s["p99_5"] - s["p1"], 1e-9), 0, 1) * 255).astype(np.uint8)
    b[~valid] = 0
    img = cv2.imread(str(out / "ink" / "grey" / "syn__vA_blind__d+00.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(img, b[::-1, ::-1])


def test_depth_mean(tmp_path):
    out = tmp_path / "dm"
    for d in (-1, 0, 1):
        iox.write_tif(E.map_file(out, "hecate", "reading", d), np.full((4, 4), d + 2, np.float32))
    name = E.depth_mean(out, "hecate", [-1, 0, 1], [0])
    m = iox.read_tif(E.map_file(out, name, "reading", 0))
    assert np.allclose(m, 2.0)


def test_orientation_flags():
    a = np.arange(6).reshape(2, 3)
    assert np.array_equal(E.orient(a, E.parse_flip("reading")), a[::-1, ::-1])
    assert np.array_equal(E.orient(a, E.parse_flip("raw")), a)
    assert np.array_equal(E.orient(a, E.parse_flip("lr")), a[:, ::-1])


@pytest.mark.parametrize(
    ("invalid", "field"),
    [
        (b'{"readers":', None),
        (b'{"settings": {"reference_storage": true, "reference_storage": false}}', None),
        (br'{"ensemble_settings": {"models": [], "mo\u0064els": ["hecate"]}}', None),
        (b"null", None),
        (b"[]", None),
        (b"\xff", None),
        (b'{"ensemble_settings": ["hecate"]}', "ensemble_settings"),
        (b'{"ensemble_settings": null}', "ensemble_settings"),
        (b'{"readers": ["hecate"]}', "readers"),
        (b'{"settings": [], "readers": {"hecate": {}}}', "settings"),
        (b'{"readers": {"hecate": false}}', "readers.hecate"),
        (b'{"readers": {"hecate": {"spec": null}}}', "readers.hecate.spec"),
    ],
)
def test_ensemble_cli_reports_invalid_ink_manifest(tmp_path, monkeypatch, invalid, field):
    vol, out, _ = write_case(tmp_path, np.random.default_rng(8), ["hecate", "reader"], [0])
    manifest = out / "ink.json"
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)
    monkeypatch.setattr(iox, "open_surface", lambda *args, **kwargs: surface)
    argv = ["ensemble", str(out), "--surface", "unused", "--ensemble-models", "hecate,reader", "--no-grey"]

    assert main(argv) == 0  # explicit models still work without a manifest
    stats = out / "ink" / "stats.json"
    ensemble = out / "ink" / "ensemble.tif"
    before = (stats.read_bytes(), ensemble.read_bytes())

    manifest.write_bytes(invalid)
    with pytest.raises(RuntimeError, match="invalid ensemble manifest") as error:
        main(argv)
    assert str(manifest) in str(error.value)
    if field is not None:
        assert f"{field}: expected a JSON object" in str(error.value)
    assert manifest.read_bytes() == invalid
    assert (stats.read_bytes(), ensemble.read_bytes()) == before

    manifest.write_bytes(
        b'{"readers": {"hecate": {"spec": {}}}, "settings": {}, "ensemble_settings": {"stat_depths": [0]}}'
    )
    assert main(argv) == 0
    assert (stats.read_bytes(), ensemble.read_bytes()) == before


@pytest.mark.parametrize(("field", "value", "override", "expected"), [
    *(("models", bad, "--ensemble-models=hB", ["hB"])
      for bad in ("hecate", None, {"hecate": 1}, [7], [" "], ["hecate,hB"])),
    *(("area", bad, "--area=1,2,3,4", (1, 2, 3, 4))
      for bad in ("1234", dict.fromkeys("1234"), [], [1, 2, 3], ["1", 2, 3, 4], [True, 2, 3, 4], [1.5, 2, 3, 4], 0)),
    *((field, bad, flag, [-3, -2, -1])
      for field, flag in (("stat_depths", "--stat-depths=-3..-1"), ("write_depths", "--write-depths=-3..-1"))
      for bad in ("12", {"1": 0}, [True], ["1"], [1.5], 0, None)),
    *(("display_depth", bad, "--display-depth=0", 0) for bad in ("1", True, 1.5, None)),
    ("orientation", "sideways", "--display-orientation=raw", "raw"),
    ("orientation", [], "--display-orientation=raw", "raw"),
    ("grey", "false", "--no-grey", False),
    ("grey", 0, "--grey", True),
])
def test_saved_setting_fails_before_open_unless_overridden(tmp_path, monkeypatch, field, value, override, expected):
    manifest = tmp_path / "ink.json"
    saved = {"readers": {"hecate": {}, "hB": {}}, "ensemble_settings": {field: value}}
    original = json.dumps(saved)
    manifest.write_text(original)
    opened = Mock(return_value=SimpleNamespace(voxel_size_um=9.0))
    compute = Mock(return_value={})
    monkeypatch.setattr(iox, "open_surface", opened)
    monkeypatch.setattr(E, "compute", compute)
    argv = ["ensemble", str(tmp_path), "--surface", "unused"]

    with pytest.raises(RuntimeError, match=rf"ensemble_settings\.{field}") as error:
        main(argv)
    assert str(manifest) in str(error.value)
    opened.assert_not_called()
    compute.assert_not_called()
    assert main([*argv, override]) == 0
    assert getattr(compute.call_args.args[2], field) == expected
    assert manifest.read_text() == original


def test_saved_settings_preserve_reader_order_and_depth_semantics(tmp_path, monkeypatch):
    manifest = tmp_path / "ink.json"
    monkeypatch.setattr(iox, "open_surface", Mock(return_value=SimpleNamespace(voxel_size_um=9.0)))
    compute = Mock(return_value={})
    monkeypatch.setattr(E, "compute", compute)

    def redraw(**settings):
        manifest.write_text(json.dumps({"readers": {"hecate": {}, "hB": {}}, "ensemble_settings": settings}))
        assert main(["ensemble", str(tmp_path), "--surface", "unused"]) == 0
        return compute.call_args.args[2]

    cfg = redraw(models=["hB", "hecate"], stat_depths=[2, -1, 2], write_depths=[-1, 0], display_depth=-1,
                 area=[-20, 0, 80, 45])
    assert cfg.models == ["hB", "hecate"]
    assert (cfg.stat_depths, cfg.write_depths, cfg.display_depth) == ([-1, 2], [-1, 0], -1)
    assert cfg.area == (-20, 0, 80, 45)
    cfg = redraw(models=[], stat_depths=[], write_depths=[], area=None)
    assert cfg.models == ["hecate", "hB"]
    assert (cfg.stat_depths, cfg.write_depths, cfg.display_depth, cfg.area) == ([0], [0], 0, None)


def test_ensemble_cli_replays_image_settings(tmp_path, monkeypatch):
    vol, out, _ = write_case(tmp_path, np.random.default_rng(3), ["hecate", "hB"], [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=8.64)
    monkeypatch.setattr(iox, "open_surface", lambda *args, **kwargs: surface)
    manifest = out / "ink.json"
    manifest.write_text(json.dumps({
        "readers": {"hecate": {}, "hB": {}},
        "ensemble_settings": {"orientation": "raw", "grey": False},
    }))
    original = manifest.read_bytes()
    argv = ["ensemble", str(out), "--surface", "unused"]
    stats = out / "ink" / "stats.json"
    grey = out / "ink" / "grey" / "syn__ensemble__d+00.png"

    assert main(argv) == 0
    assert json.loads(stats.read_text())["orientation"] == "raw"
    assert not grey.exists()
    stored = (out / "ink" / "ensemble.tif").read_bytes()

    assert main([*argv, "--grey"]) == 0
    raw = cv2.imread(str(grey), cv2.IMREAD_UNCHANGED)
    assert raw is not None

    assert main([*argv, "--grey", "--display-orientation", "reading"]) == 0
    reading = cv2.imread(str(grey), cv2.IMREAD_UNCHANGED)
    assert not np.array_equal(raw, reading)
    assert np.array_equal(raw[::-1, ::-1], reading)
    assert (out / "ink" / "ensemble.tif").read_bytes() == stored
    assert manifest.read_bytes() == original

    manifest.write_text(json.dumps({"readers": {"hecate": {}, "hB": {}}}))
    prior_grey = grey.read_bytes()
    assert main([*argv, "--no-grey", "--display-orientation", "raw"]) == 0
    assert grey.read_bytes() == prior_grey
    assert main(argv) == 0
    assert json.loads(stats.read_text())["orientation"] == "reading"
    assert grey.read_bytes() == prior_grey


@pytest.mark.parametrize(("area", "explicit"), [
    ((4, 3, 4, 12), False),
    ((4, 12, 18, 3), False),
    ((80, 3, 90, 12), False),
    ((-100, 3, -90, 12), True),
    ((4, 3, 4, 12), True),
    ((4, 3, 18), True),
])
def test_ensemble_cli_rejects_empty_crop_before_publication(tmp_path, monkeypatch, area, explicit):
    vol, out, _ = write_case(tmp_path, np.random.default_rng(8), ["hecate", "hB"], [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=8.64)
    monkeypatch.setattr(iox, "open_surface", lambda *args, **kwargs: surface)
    manifest = out / "ink.json"
    saved = {"readers": {"hecate": {}, "hB": {}}, "ensemble_settings": {"area": area}}
    manifest.write_text(json.dumps(saved))
    argv = ["ensemble", str(out), "--surface", "unused"]
    invalid = [*argv, "--area=" + ",".join(map(str, area))] if explicit else argv

    def files():
        return {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}

    before = files()
    with pytest.raises(ValueError, match=r"preview area.*80.*64"):
        main(invalid)
    assert files() == before

    # Existing slice semantics permit negative starts and clip overlarge stops.
    valid = [*argv, "--area=-16,10,100,20"]
    assert main(valid) == 0
    preview = out / "ink" / f"preview_{depth_tag(0)}.png"
    assert cv2.imread(str(preview)).shape[1] == 16

    before = files()
    with pytest.raises(ValueError, match=r"preview area.*80.*64"):
        main(invalid)
    assert files() == before


@pytest.mark.parametrize("models", [["a", "a"], ["a", "b", "a"]])
def test_duplicate_ensemble_models_leave_existing_outputs_untouched(tmp_path, models):
    vol, out, _ = write_case(tmp_path, np.random.default_rng(3), ["a", "b"], [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)
    (out / "ink" / "stats.json").write_text("{}")
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    cfg = E.EnsembleConfig(models, [0], [0], display_depth=0)
    with pytest.raises(ValueError, match="duplicate ensemble model: 'a'"):
        E.compute(out, surface, cfg)
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("source", ["saved", "explicit", "run"])
def test_duplicate_ensemble_models_fail_before_open(tmp_path, monkeypatch, source):
    opened = Mock(side_effect=AssertionError("opened surface"))
    monkeypatch.setattr(iox, "open_surface", opened)
    duplicate = ["hecate", "reader", "hecate"]
    if source == "run":
        argv = ["run", "unused", "--out", str(tmp_path / "out"), "--readers", "hecate"]
    else:
        argv = ["ensemble", str(tmp_path), "--surface", "unused"]
    if source == "saved":
        (tmp_path / "ink.json").write_text(json.dumps({"ensemble_settings": {"models": duplicate}}))
    else:
        argv.extend(["--ensemble-models", ",".join(duplicate)])
    with pytest.raises(ValueError, match="duplicate ensemble model: 'hecate'"):
        main(argv)
    opened.assert_not_called()
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("depths", [[1, 0, 1], [1, -1, 0, 0]])
def test_repeated_statistics_depths_keep_first_seen_order(tmp_path, depths):
    models = ["a", "b"]
    vol, out, _ = write_case(tmp_path, np.random.default_rng(4), models, [0, 1])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)
    cfg = E.EnsembleConfig(models, [1, 0], [0], display_depth=0)
    control = E.compute(out, surface, cfg)
    path = E.map_file(out, "ensemble", "reading", 0)
    reference = iox.read_tif(path)
    cfg.stat_depths = depths
    actual = E.compute(out, surface, cfg)
    assert actual["models"]["a"]["depths"] == [1, 0]
    assert actual == control
    np.testing.assert_array_equal(iox.read_tif(path), reference)


@pytest.mark.parametrize("flag", ["false", 0, 1, None, [], {}])
def test_redraw_checks_storage_only_for_selected_villa_readers(tmp_path, monkeypatch, flag):
    from inksweep.readers import get_reader

    manifest = tmp_path / "ink.json"
    readers = {name: {"spec": get_reader(name).describe()} for name in ("readerv3", "hecate", "v8in")}
    manifest.write_text(json.dumps({"readers": readers, "settings": {"reference_storage": flag}}))
    opened = Mock(return_value=SimpleNamespace(voxel_size_um=9.0))
    compute = Mock(return_value={})
    monkeypatch.setattr(iox, "open_surface", opened)
    monkeypatch.setattr(E, "compute", compute)
    argv = ["ensemble", str(tmp_path), "--surface", "unused"]

    with pytest.raises(RuntimeError, match=r"ink.json.*settings\.reference_storage.*boolean"):
        main(argv)
    opened.assert_not_called()
    compute.assert_not_called()
    assert main([*argv, "--ensemble-models=hecate,v8in"]) == 0
    bins = compute.call_args.args[2].bins
    assert bins["hecate"] == bins["v8in"] == "fine"


@pytest.mark.parametrize(("settings", "expected"), [
    ({}, "fine"), ({"reference_storage": False}, "fine"), ({"reference_storage": True}, "villa129"),
])
def test_ensemble_bins_preserve_storage_defaults(settings, expected):
    from inksweep.readers import get_reader

    readers = {name: {"spec": get_reader(name).describe()} for name in ("readerv3", "hecate")}
    assert E.ensemble_bins({"readers": readers, "settings": settings}) == {"readerv3": expected, "hecate": "fine"}


@pytest.mark.parametrize(("models", "grey"), [
    (["a", "ensemble"], False), (["Ensemble", "a"], True),
    (["ink9_s42", "ink9-42"], False), (["ink9-43", "ink9_s43"], True),
    (["ct", "a"], True), (["a", "ensemble_blind"], True),
    (["a", "a_blind"], True), (["ink9-42_blind", "ink9_s42"], True),
])
def test_output_names_cannot_overwrite_maps_or_images(tmp_path, models, grey):
    vol, out, _ = write_case(tmp_path, np.random.default_rng(3), models, [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    cfg = E.EnsembleConfig(models, [0], [0], display_depth=0, grey=grey)
    with pytest.raises(ValueError, match="output name"):
        E.compute(out, surface, cfg)
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("command", ["run", "ensemble"])
def test_output_names_protect_unselected_reader_maps(tmp_path, monkeypatch, command):
    opened = Mock(side_effect=AssertionError("opened surface"))
    monkeypatch.setattr(iox, "open_surface", opened)
    readers = ["a", "b", "ensemble"]
    if command == "run":
        argv = ["run", "unused", "--out", str(tmp_path), "--readers", ",".join(readers)]
    else:
        (tmp_path / "ink.json").write_text(json.dumps({"readers": dict.fromkeys(readers, {})}))
        argv = ["ensemble", str(tmp_path), "--surface", "unused"]
    with pytest.raises(ValueError, match="output name.*ensemble"):
        main([*argv, "--ensemble-models=a,b", "--no-grey"])
    opened.assert_not_called()


def test_output_names_allow_grey_only_overlap_when_disabled(tmp_path, monkeypatch):
    models = ["a", "a_blind", "ct"]
    vol, out, _ = write_case(tmp_path, np.random.default_rng(3), models, [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)
    monkeypatch.setattr(iox, "open_surface", lambda *a, **kw: surface)
    argv = ["ensemble", str(out), "--surface", "unused", "--ensemble-models", ",".join(models)]
    assert main([*argv, "--no-grey"]) == 0
    assert set(json.loads((out / "ink/stats.json").read_text())["models"]) == set(models)
    with pytest.raises(ValueError, match="output name"):
        main([*argv, "--grey"])


def test_output_names_check_reader_directories_before_recipe_aliases():
    with pytest.raises(ValueError, match="duplicate ensemble model"):
        E.validate_models(["ink9_s42", "INK9_S42"])


def test_output_names_protect_runner_maps_outside_the_ensemble(tmp_path):
    vol, out, _ = write_case(tmp_path, np.random.default_rng(3), ["a", "b", "ensemble"], [0])
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    bins = E.ensemble_bins({"readers": {"a": {}, "b": {}, "ensemble": {}}})
    cfg = E.EnsembleConfig(["a", "b"], [0], [0], display_depth=0, bins=bins)
    with pytest.raises(ValueError, match="output name.*ensemble"):
        E.compute(out, surface, cfg)
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


def test_broken_ensemble_manifest_is_not_an_import(tmp_path):
    manifest = tmp_path / "ink.json"
    assert E.load_ink_json(tmp_path) == {}
    manifest.symlink_to("saved.json")
    with pytest.raises(RuntimeError, match="ink.json.*invalid ensemble manifest"):
        E.load_ink_json(tmp_path)
    (tmp_path / "saved.json").write_text('{"settings": {"reference_storage": true}}')
    assert E.load_ink_json(tmp_path)["settings"]["reference_storage"] is True


def test_directory_is_not_an_ensemble_manifest(tmp_path):
    (tmp_path / "ink.json").mkdir()
    with pytest.raises(RuntimeError, match="ink.json.*regular file"):
        E.load_ink_json(tmp_path)
