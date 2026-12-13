"""The ensemble statistics and images against a transcription of the PHerc. 343 ensemble_maps.py arithmetic."""
import math

import numpy as np
import pytest

from inksweep import ensemble as E
from inksweep import io as iox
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


@pytest.mark.parametrize("shape, points, sampled", [
    ((27, 26), [(17, 10), (17, 18), (18, 18)], [(17, 10), (17, 18)]),
    ((3, 3), [(1, 2), (2, 2)], [(1, 2)]),
    ((18, 20), [(1, 2), (2, 2), (9, 10)], [(1, 2), (9, 10)]),
])
def test_ensemble_without_valid_pixels_on_default_grid(tmp_path, shape, points, sampled):
    models = ["hecate", "other"]
    vol, out, maps = write_case(tmp_path, np.random.default_rng(42), models, [0], *shape)
    vol.fill(0)
    y, x = zip(*points)
    vol[:, y, x] = 80
    surface = iox.SurfaceVolume(path=None, name="sparse", layers=vol, kind="mem")
    cfg = E.EnsembleConfig(models, [0], [0], display_depth=0, grey=False)
    stats = E.compute(out, surface, cfg)

    z = []
    for model in models:
        s = stats["models"][model]
        z.append((maps[model, "reading", 0] - s["mean"]) / s["sd"])
    expected = (z[0] + z[1]) / 2
    sy, sx = zip(*sampled)
    ensemble = stats["ensemble"]
    assert ensemble["n_grid"] == len(sampled)
    np.testing.assert_array_equal(
        [ensemble["p1"], ensemble["p99_5"]],
        np.percentile(expected[sy, sx], [E.P_LO, E.P_HI]),
    )
    stored = iox.read_tif(out / "ink" / "ensemble" / f"{depth_tag(0)}.tif")
    np.testing.assert_array_equal(stored[y, x], expected[y, x])
    assert np.count_nonzero(stored[~surface.valid_mask()]) == 0


def test_ensemble_without_valid_pixels_fails_before_writing(tmp_path):
    vol = np.zeros((3, 9, 9), dtype=np.uint8)
    out = tmp_path / "run"
    surface = iox.SurfaceVolume(path=None, name="empty", layers=vol, kind="mem")
    cfg = E.EnsembleConfig(["hecate"], [0], [0], display_depth=0)
    with pytest.raises(ValueError, match="contains no valid pixels"):
        E.compute(out, surface, cfg)
    assert not out.exists()


@pytest.mark.parametrize("block", [-1, np.int8(-2), 0])
def test_surface_row_blocks_reject_nonpositive_sizes(block):
    vol = np.ones((2, 7, 5), dtype=np.uint8)
    surface = iox.SurfaceVolume(path=None, name="valid", layers=vol, kind="mem")
    with pytest.raises(ValueError):
        list(surface.iter_row_blocks(block))
    with pytest.raises(ValueError):
        surface.valid_mask(block)


@pytest.mark.parametrize("block", [np.uint8(128), np.int8(100)])
def test_surface_row_blocks_use_full_width_indices(block):
    vol = np.ones((2, 259, 5), dtype=np.uint8)
    vol[0, 0, 0] = vol[1, -1, -1] = 0
    surface = iox.SurfaceVolume(path=None, name="tall", layers=vol, kind="mem")
    rows, blocks = zip(*surface.iter_row_blocks(block))
    assert rows == tuple(range(0, 259, int(block)))
    np.testing.assert_array_equal(np.concatenate(blocks, axis=1), vol)
    np.testing.assert_array_equal(surface.valid_mask(block), vol.all(0))


def test_ct_histogram_uses_center_window_but_validity_uses_all_layers():
    pixels = np.arange(1, 34, dtype=np.uint8)[:, None, None]
    vol = np.broadcast_to(pixels, (33, 259, 5)).copy()
    vol[0, 128:256] = 0  # An empty block, invalidated outside the histogram window.
    vol[-1, 256:, 0] = 0
    surface = iox.SurfaceVolume(path=None, name="window", layers=vol, kind="mem")

    valid, stretch, ctx = E._ct_stats(surface, [0])
    expected = (vol > 0).all(0)
    np.testing.assert_array_equal(surface.valid_mask(block=128), expected)
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_allclose(stretch, np.percentile(vol[1:-1, expected], [E.P_LO, E.P_HI]))
    np.testing.assert_array_equal(ctx["ct"][0], vol[16])


def test_ct_planes_survive_reused_row_buffer(monkeypatch):
    rng = np.random.default_rng(19)
    vol = rng.integers(0, 65536, (5, 271, 13), dtype=np.uint16)
    surface = iox.SurfaceVolume(path=None, name="tall", layers=vol, kind="mem")

    def blocks(block):
        buf = np.empty((5, block, surface.width), dtype=np.uint8)
        for row in range(0, surface.height, block):
            data = surface.read(rows=(row, row + block))
            view = buf[:, :data.shape[1]]
            view[:] = data
            yield row, view

    monkeypatch.setattr(surface, "iter_row_blocks", blocks)
    valid, stretch, ctx = E._ct_stats(surface, [-2, 1])
    pixels = (vol >> 8).astype(np.uint8)
    np.testing.assert_array_equal(valid, (pixels > 0).all(0))
    np.testing.assert_allclose(stretch, np.percentile(pixels[:, valid], [E.P_LO, E.P_HI]))
    for d in (-2, 1):
        np.testing.assert_array_equal(ctx["ct"][d], pixels[2 + d])


@pytest.mark.parametrize("models", [["vA"], ["vA", "hB", "vC"]])
def test_release_reader_maps_between_reads(tmp_path, monkeypatch, models):
    import weakref

    import tifffile

    depths = [0, 1]
    vol, out, _ = write_case(tmp_path, np.random.default_rng(7), models, depths)
    E.map_file(out, models[-1], "blind", 1).unlink()
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem")
    # Track the decoded array for both imread and explicit TiffFile reads.
    read = tifffile.TiffFile.asarray
    decoded = []

    def track(tif, *args, **kwargs):
        assert all(ref() is None for ref in decoded)
        plane = read(tif, *args, **kwargs)
        decoded.append(weakref.ref(plane))
        return plane

    add_histogram = E._add_reader_histogram

    def check_release(hist, values, villa):
        # Only the valid pixels and grid samples are needed during the reductions.
        assert decoded[-1]() is None
        add_histogram(hist, values, villa)

    monkeypatch.setattr(E, "_add_reader_histogram", check_release)
    monkeypatch.setattr(tifffile.TiffFile, "asarray", track)
    E.compute(out, surface, E.EnsembleConfig(models, depths, depths, display_depth=0))
    assert len(decoded) > 1
    assert not E.map_file(out, "ensemble", "blind", 1).exists()
    for side in ("reading", "blind"):
        assert E.map_file(out, "ensemble", side, 0).exists() == (len(models) > 1)


@pytest.mark.parametrize("bins", ["fine", "villa129"])
def test_reader_histogram_blocks(tmp_path, monkeypatch, bins):
    vol, out, maps = write_case(tmp_path, np.random.default_rng(42), ["reader"], [0], 262, 511, 3)
    surface = iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem")
    cfg = E.EnsembleConfig(["reader"], [0], [0], bins={"reader": bins}, grey=False)
    v = maps["reader", "reading", 0][surface.valid_mask()]
    values = np.rint(v * 128) / 128 if bins == "villa129" else np.minimum(np.floor(v * E.FINE), E.FINE - 1) / E.FINE
    expected = np.percentile(values.astype(np.float64), [E.P_LO, E.P_HI])
    bincount = np.bincount

    def bounded(indices, **kwargs):
        assert indices.size <= 65536
        return bincount(indices, **kwargs)

    monkeypatch.setattr(np, "bincount", bounded)
    stats = E.compute(out, surface, cfg)["models"]["reader"]
    np.testing.assert_allclose([stats["p1"], stats["p99_5"]], expected, rtol=0, atol=1e-12)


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
    import cv2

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
    import cv2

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
