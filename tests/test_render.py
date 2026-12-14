"""The clean-room renderer on a synthetic plane through a synthetic volume (layer order and normal sign)."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

from inksweep import io as iox
from inksweep import render as R


@pytest.mark.parametrize("points, message", [
    ([], "at least one"),
    ([{"x": "NaN", "y": 0, "z": 1}], "finite"),
    ([{"x": 0, "y": 0, "z": "Infinity"}], "finite"),
    ([{"x": 20, "y": 0, "z": 40}, {"x": 40, "y": 0, "z": 40}], "same z"),
    ([{"x": 40, "y": 0, "z": 40}, {"x": 20, "y": 0, "z": 40}], "same z"),
    ([{"x": 20, "y": 1, "z": 40}, {"x": 20, "y": 2, "z": 40}], "same z"),
])
def test_load_umbilicus_rejects_invalid_axis(tmp_path, points, message):
    path = tmp_path / "axis.json"
    path.write_text(json.dumps({"control_points": points}))
    with pytest.raises(ValueError, match=message):
        R.load_umbilicus(path)


@pytest.mark.parametrize("points, expected", [
    ([(40, 6, 8), (0, 2, 4), (40, 6, 8)], ([0, 40], [2, 6], [4, 8])),
    ([(40, 6, 8)], ([40], [6], [8])),
])
def test_load_umbilicus_sorts_and_collapses_identical_points(tmp_path, points, expected):
    path = tmp_path / "axis.json"
    path.write_text(json.dumps({"control_points": [
        {"z": z, "x": x, "y": y} for z, x, y in points
    ]}))
    for actual, wanted in zip(R.load_umbilicus(path), expected):
        np.testing.assert_array_equal(actual, wanted)


def make_mesh(tmp_path, z0=30.0, rows=8, cols=10, step=20.0):
    import tifffile

    d = tmp_path / "plane.tifxyz"
    d.mkdir()
    r, c = np.mgrid[0:rows, 0:cols].astype(np.float32)
    x = 40 + step * c
    y = 40 + step * r
    z = np.full_like(x, z0)
    for name, a in (("x", x), ("y", y), ("z", z)):
        tifffile.imwrite(d / f"{name}.tif", a.astype(np.float32))
    (d / "meta.json").write_text(json.dumps({"scale": [1 / step, 1 / step], "format": "tifxyz"}))
    return d


def make_volume(tmp_path, shape=(64, 256, 300)):
    z = np.arange(shape[0], dtype=np.uint8)[:, None, None]
    vol = np.broadcast_to(z, shape).copy()
    return iox.write_zarr_layers(tmp_path / "vol.zarr", vol)


def test_last_grid_node_belongs_to_the_final_cell():
    y, x = np.mgrid[:6, :8].astype(np.float32)
    p = np.stack((x, y, np.ones_like(x)), axis=-1)
    pts, _ = R.surface_at_pixels(p, R.vertex_normals(p), np.array([2, 3]), np.array([3, 4]), 2.0)
    np.testing.assert_array_equal(pts[0, 0], [7, 5, 1])
    assert np.isnan(pts[1, 1]).all()


def test_normals_point_along_z(tmp_path):
    p, valid, meta = R.load_tifxyz(make_mesh(tmp_path))
    n = R.vertex_normals(p)
    inner = n[1:-1, 1:-1]
    assert np.allclose(inner[..., :2], 0) and (inner[..., 2] > 0).all()
    assert np.isnan(n[0]).all()


def test_layer_order_and_flip(tmp_path):
    mesh = make_mesh(tmp_path)
    vol = make_volume(tmp_path)
    p, _, meta = R.load_tifxyz(mesh)
    n = R.vertex_normals(p)
    gs = float(meta["scale"][0])
    H, W = R.render_shape(p, gs)
    pts, nrm = R.surface_at_pixels(p, n, np.arange(H), np.arange(W), gs)
    store_args = (str(vol), str(tmp_path / "cache"), 2)
    store = R.ChunkStore(*store_args)
    offs = (np.arange(7) - 3.0)
    store.ensure(R.plan_chunks(pts, nrm, offs, store))
    layers = R.render_layers(pts, nrm, 7, store_args, procs=1)
    ok = np.isfinite(pts).all(-1) & np.isfinite(nrm).all(-1)
    assert ok.sum() > 0
    for i in range(7):                       # layer i samples z = 30 + (i - 3): the ramp value itself
        assert (layers[i][ok] == 27 + i).all(), i
    flipped = R.render_layers(pts, nrm, 7, store_args, flip=True, procs=1)
    assert np.array_equal(flipped[:, ok], layers[::-1][:, ok])


def test_outward_fraction(tmp_path):
    pts = np.zeros((2, 2, 3), np.float32)
    pts[..., 0] = 10.0                       # points at x = 10 around an axis at x = 0
    nrm = np.zeros_like(pts)
    nrm[..., 0] = 1.0                        # normals along +x: outward
    umb = (np.array([0.0, 100.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    f, n = R.outward_fraction(pts, nrm, umb, every=1)
    assert f == 1.0 and n == 4
    f2, _ = R.outward_fraction(pts, -nrm, umb, every=1)
    assert f2 == 0.0


def test_outward_fraction_uses_only_radial_votes():
    pts = np.zeros((1, 5, 3), np.float32)
    pts[0, :4, 0] = 10
    nrm = np.array([[[1, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [1, 0, 0]]], np.float32)
    axis = (np.array([0.0, 100.0]), np.zeros(2), np.zeros(2))

    assert R.outward_fraction(pts, nrm, axis, every=1) == (2 / 3, 3)
    assert R.outward_fraction(pts, -nrm, axis, every=1) == (1 / 3, 3)


def test_absent_chunks_are_not_cached_as_zero(tmp_path):
    vol = make_volume(tmp_path)
    store = R.ChunkStore(str(vol), tmp_path / "c2")
    store.ensure([(5, 5, 5)])                # outside the volume: absent
    assert store.key((5, 5, 5)) in store.absent
    assert not store.path((5, 5, 5)).exists()


@pytest.mark.parametrize(("field", "dimensions"), [
    ("chunks", [0, 1, 2]),
    ("chunks", [1, 2]),
    ("chunks", [1, 2, 1.5]),
    ("chunks", [int(np.iinfo(np.intp).max), 2, 1]),
    ("shape", [-1, 1, 2]),
    ("shape", [True, 1, 2]),
    ("shape", [1, 1, 2, 3]),
    ("shape", [1, 1, int(np.iinfo(np.intp).max) + 1]),
])
def test_ct_cache_rejects_invalid_dimensions_before_claiming_cache(tmp_path, field, dimensions):
    level = tmp_path / "volume" / "0"
    level.mkdir(parents=True)
    metadata = dict(dtype="|u1", shape=[1, 1, 2], chunks=[1, 1, 2])
    zarray = level / ".zarray"
    zarray.write_text(json.dumps({**metadata, field: dimensions}))
    cache = tmp_path / "cache"

    with pytest.raises(ValueError, match=f"invalid CT {field}"):
        R.ChunkStore(str(level.parent), cache)

    assert not cache.exists()
    zarray.write_text(json.dumps(metadata))
    assert R.ChunkStore(str(level.parent), cache).chunk_bytes == 2


@pytest.mark.parametrize("failure", ["write", "replace"])
def test_chunk_cache_cleans_up_failed_publication(tmp_path, monkeypatch, failure):
    level = tmp_path / "volume" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps(dict(dtype="|u1", shape=[1, 1, 2], chunks=[1, 1, 2])))
    (level / "0.0.0").write_bytes(b"ab")
    store = R.ChunkStore(str(level.parent), tmp_path / "cache", workers=1)
    key = (0, 0, 0)
    dest = store.path(key)
    write_bytes = type(dest).write_bytes

    def fail_write(path, data):
        write_bytes(path, data[:1])
        raise OSError("injected cache write error")

    def fail_replace(source, target):
        assert source.read_bytes() == b"ab"
        assert target == dest
        raise OSError("injected cache replace error")

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(type(dest), "write_bytes", fail_write)
        else:
            patch.setattr(iox.os, "replace", fail_replace)
        with pytest.raises(OSError, match=f"injected cache {failure} error"):
            store.ensure([key])

    assert list(dest.parent.iterdir()) == []
    assert store.fetched_bytes == 0
    assert store.ensure([key]) == 1
    assert dest.read_bytes() == b"ab"
    assert store.ensure([key]) == 0
    assert list(dest.parent.iterdir()) == [dest]
    assert store.fetched_bytes == 2


@pytest.mark.parametrize("second_procs", [1, 2])
def test_render_uses_current_volume(tmp_path, second_procs):
    points = np.zeros((3, 3, 3))
    for value, procs in ((29, 1), (71, second_procs)):
        volume = iox.write_zarr_layers(
            tmp_path / f"vol-{value}.zarr", np.full((2, 2, 2), value, dtype=np.uint8)
        )
        store_args = (str(volume), tmp_path / f"cache-{value}", 1)
        R.ChunkStore(*store_args).ensure([(0, 0, 0)])
        layers = R.render_layers(points, points, 1, store_args, tile=1, procs=procs)
        np.testing.assert_array_equal(layers, np.full((1, 3, 3), value, dtype=np.uint8))


@pytest.mark.parametrize("tile", [0, -1])
@pytest.mark.parametrize("operation", ["plan", "render"])
def test_render_rejects_nonpositive_tile_sizes(tmp_path, tile, operation):
    points = np.zeros((1, 1, 3))
    volume = make_volume(tmp_path, shape=(2, 2, 2))
    store_args = (str(volume), tmp_path / "cache", 1)

    with pytest.raises(ValueError, match="tile size must be positive"):
        if operation == "plan":
            store = R.ChunkStore(*store_args)
            R.plan_chunks(points, points, np.array([0.]), store, tile=tile)
        else:
            R.render_layers(points, points, 1, store_args, tile=tile, procs=1)


@pytest.mark.parametrize("procs", [1, 2])
def test_sampling_skips_fetch_history(tmp_path, monkeypatch, procs):
    from pathlib import Path

    volume = make_volume(tmp_path, shape=(4, 4, 4))
    args = (str(volume), tmp_path / "cache", 1)
    store = R.ChunkStore(*args)
    store.ensure([(0, 0, 0)])
    store.absent_file.write_text("0.0.1\n")
    assert R.ChunkStore(*args).absent == {"0.0.1"}
    open_file = Path.open

    def checked_open(path, *args, **kwargs):
        assert path != store.absent_file
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    points = np.array([[[1., 1., 1.], [1., 1., 2.]]])
    layers = R.render_layers(points, np.zeros_like(points), 1, args, tile=1, procs=procs)
    np.testing.assert_array_equal(layers, [[[1, 2]]])


def test_parallel_render_preserves_layer_samples(tmp_path):
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    points = np.array([[[40., 40., 22.], [41., 40., 23.], [42., 40., 24.], [-2., 40., 22.]],
                       [[40., 41., 25.], [41., 41., 26.], [42., 41., np.nan], [63.5, 41., 24.]]])
    normals = np.broadcast_to([0., 0., 1.], points.shape)
    store_args = (str(volume), tmp_path / "cache", 1)
    store = R.ChunkStore(*store_args)
    store.ensure(R.plan_chunks(points, normals, np.array([-1., 1.]), store, tile=1))

    serial = R.render_layers(points, normals, 3, store_args, tile=1, procs=1)
    parallel = R.render_layers(points, normals, 3, store_args, tile=1, procs=2)

    np.testing.assert_array_equal(serial[1], [[22, 23, 24, 0], [25, 26, 0, 12]])
    np.testing.assert_array_equal(parallel, serial)


@pytest.mark.parametrize("operation", ["serial", "fork", "export"])
def test_ct_cache_rejects_a_different_volume(tmp_path, operation):
    first = iox.write_zarr_layers(tmp_path / "first.zarr", np.full((2, 2, 2), 29, dtype=np.uint8))
    second = iox.write_zarr_layers(tmp_path / "second.zarr", np.full((2, 2, 2), 71, dtype=np.uint8))
    cache = tmp_path / "cache"
    key = (0, 0, 0)
    store = R.ChunkStore(str(first), cache)
    store.ensure([key])
    cached = store.path(key).read_bytes()
    points = np.zeros((2, 2, 3))
    dest = tmp_path / "export.zarr"

    with pytest.raises(ValueError, match="different CT volume or level"):
        if operation == "export":
            R.export_level(str(second), cache, dest)
        else:
            R.render_layers(points, points, 1, (str(second), cache), tile=1,
                            procs=2 if operation == "fork" else 1)

    assert not dest.exists()
    assert store.path(key).read_bytes() == cached
    alias = tmp_path / "alias.zarr"
    alias.symlink_to(first, target_is_directory=True)
    assert R.export_level(str(alias), cache, dest)["chunks"] == 1
    np.testing.assert_array_equal(iox.open_surface(dest).read(), np.full((2, 2, 2), 29))


@pytest.mark.parametrize("move", ["volume", "cache", "cwd"])
def test_ct_store_keeps_the_roots_that_claimed_the_cache(tmp_path, monkeypatch, move):
    first, second = tmp_path / "a", tmp_path / "b"
    for root, value in ((first, 29), (second, 71)):
        root.mkdir()
        iox.write_zarr_layers(root / "ct", np.full((1, 1, 2), value, np.uint8), chunks=(1, 1))
    alias = tmp_path / "current"
    alias.symlink_to(first, target_is_directory=True)
    monkeypatch.chdir(first)
    if move == "cwd":
        store = R.ChunkStore("ct", "cache")
    else:
        volume = alias if move == "volume" else first
        cache = alias if move == "cache" else first
        store = R.ChunkStore(str(volume / "ct"), cache / "cache")
    store.ensure([(0, 0, 0)])
    R.ChunkStore(str(second / "ct"), second / "cache").ensure([(0, 0, 0)])

    if move == "cwd":
        monkeypatch.chdir(second)
    else:
        alias.unlink()
        alias.symlink_to(second, target_is_directory=True)
    store.ensure([(0, 0, 1)])
    np.testing.assert_array_equal(store.read_box(0, 1, 0, 1, 0, 2), [[[29, 29]]])
    assert (first / "cache/0/0/1").read_bytes() == bytes([29])
    assert not (second / "cache/0/0/1").exists()


@pytest.mark.parametrize("level", ["0", "02"])
def test_ct_store_keeps_the_level_that_claimed_the_cache(tmp_path, level):
    volume = tmp_path / "ct"
    volume.mkdir()
    link = volume / level
    cache = tmp_path / "cache"
    first, second = [
        iox.write_zarr_layers(tmp_path / str(value), np.full((1, 1, 2), value, np.uint8), chunks=(1, 1))
        for value in (29, 71)
    ]
    link.symlink_to(first / "0", target_is_directory=True)
    store = R.ChunkStore(str(volume), cache, level=level)
    store.ensure([(0, 0, 0)])
    link.unlink()
    link.symlink_to(second / "0", target_is_directory=True)
    store.ensure([(0, 0, 1)])

    np.testing.assert_array_equal(store.read_box(0, 1, 0, 1, 0, 2), [[[29, 29]]])
    with pytest.raises(ValueError, match="different CT volume or level"):
        R.ChunkStore(str(volume), cache, level=level)
    fresh = R.ChunkStore(str(volume), tmp_path / "fresh", level=level)
    fresh.ensure([(0, 0, 0), (0, 0, 1)])
    np.testing.assert_array_equal(fresh.read_box(0, 1, 0, 1, 0, 2), [[[71, 71]]])


def test_ct_cache_rejects_a_different_level(tmp_path):
    vol = iox.write_zarr_layers(tmp_path / "volume.zarr", np.zeros((2, 2, 2), dtype=np.uint8))
    (vol / "1").mkdir()
    (vol / "1" / ".zarray").write_bytes((vol / "0" / ".zarray").read_bytes())
    cache = tmp_path / "cache"
    R.ChunkStore(str(vol), cache, level="0")
    with pytest.raises(ValueError, match="different CT volume or level"):
        R.ChunkStore(str(vol), cache, level="1")


@pytest.mark.parametrize("entry", [".absent", "0/0/0"])
def test_ct_cache_refuses_to_claim_legacy_entries(tmp_path, entry):
    vol = iox.write_zarr_layers(tmp_path / "volume.zarr", np.zeros((2, 2, 2), dtype=np.uint8))
    cache = tmp_path / "cache"
    existing = cache / entry
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"legacy data")
    with pytest.raises(ValueError, match="no CT source marker"):
        R.ChunkStore(str(vol), cache)
    assert existing.read_bytes() == b"legacy data"
    assert not (cache / ".ct-source").exists()


def test_ct_cache_has_one_source_when_claimed_concurrently(tmp_path, monkeypatch):
    volumes = [
        iox.write_zarr_layers(tmp_path / f"vol-{value}.zarr", np.full((2, 2, 2), value, dtype=np.uint8))
        for value in (29, 71)
    ]
    link = R.os.link
    ready = Barrier(2, timeout=5)

    def concurrent_link(source, target):
        if target.name == ".ct-source":
            ready.wait()
        link(source, target)

    monkeypatch.setattr(R.os, "link", concurrent_link)
    cache = tmp_path / "cache"

    def open_cache(volume):
        try:
            return R.ChunkStore(str(volume), cache).volume
        except ValueError as exc:
            assert "different CT volume or level" in str(exc)
            return None

    with ThreadPoolExecutor(2) as pool:
        winners = [volume for volume in pool.map(open_cache, volumes) if volume is not None]
    assert len(winners) == 1
    assert R.ChunkStore(winners[0], cache).volume == winners[0]
    assert sorted(p.name for p in cache.iterdir()) == [".ct-source"]


@pytest.mark.parametrize("operation", ["render", "export"])
def test_ct_cache_rejects_a_changed_chunk_layout(tmp_path, operation):
    voxels = np.arange(8, dtype=np.uint8).reshape((2, 2, 2))
    vol = iox.write_zarr_layers(tmp_path / "volume.zarr", voxels)
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(vol), cache)
    key = (0, 0, 0)
    store.ensure([key])
    saved = store.path(key).read_bytes()
    marker = cache / ".ct-source"
    claim = marker.read_bytes()
    zarray = vol / "0" / ".zarray"
    meta = json.loads(zarray.read_bytes())
    zarray.write_text(json.dumps({**meta, "order": "F"}))
    (vol / "0" / store.key(key)).write_bytes(bytes(store.codec.encode(voxels.tobytes(order="F"))))
    dest = tmp_path / "export.zarr"

    with pytest.raises(ValueError, match="CT volume.*array layout"):
        if operation == "export":
            R.export_level(str(vol), cache, dest)
        else:
            points = np.zeros((2, 2, 3))
            R.render_layers(points, points, 1, (str(vol), cache), tile=1, procs=1)

    assert not dest.exists()
    assert store.path(key).read_bytes() == saved
    assert marker.read_bytes() == claim
    fresh = R.ChunkStore(str(vol), tmp_path / "fresh")
    fresh.ensure([key])
    np.testing.assert_array_equal(fresh.chunk(key), voxels)


def test_ct_cache_ignores_equivalent_metadata(tmp_path):
    voxels = np.arange(8, dtype=np.uint8).reshape((2, 2, 2))
    vol = iox.write_zarr_layers(tmp_path / "volume.zarr", voxels)
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(vol), cache)
    key = (0, 0, 0)
    store.ensure([key])
    zarray = vol / "0" / ".zarray"
    meta = json.loads(zarray.read_bytes())
    meta["description"] = "Edited without changing the array"
    zarray.write_text(json.dumps(meta, sort_keys=True, indent=2))
    reused = R.ChunkStore(str(vol), cache)
    assert reused.ensure([key]) == 0
    dest = tmp_path / "export.zarr"
    assert R.export_level(str(vol), cache, dest)["chunks"] == 1
    np.testing.assert_array_equal(iox.open_surface(dest).read(), voxels)


@pytest.mark.parametrize("which", [".ct-source", ".ct-export-source", "0/.ct-export-layout"])
def test_ct_marker_read_limit(tmp_path, monkeypatch, which):
    from io import BytesIO
    from pathlib import Path

    vol = iox.write_zarr_layers(tmp_path / "vol.zarr", np.zeros((2, 2, 2), dtype=np.uint8))
    cache, dest = tmp_path / "cache", tmp_path / "export"
    R.ChunkStore(str(vol), cache).ensure([(0, 0, 0)])
    R.export_level(str(vol), cache, dest)
    marker = (cache if which == ".ct-source" else dest) / which
    identity = marker.read_bytes()
    original_open = Path.open

    class OversizedMarker(BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= len(identity) + 1
            return super().read(size)

    def open_marker(path, *args, **kwargs):
        if path == marker:
            return OversizedMarker(identity + b"!")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_marker)
    with pytest.raises(ValueError, match="different .*volume"):
        R.export_level(str(vol), cache, dest)


def test_ct_cache_preserves_source_only_claim(tmp_path):
    voxels = np.full((2, 2, 2), 29, dtype=np.uint8)
    vol = iox.write_zarr_layers(tmp_path / "volume.zarr", voxels)
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(vol), cache)
    key = (0, 0, 0)
    store.ensure([key])
    saved = store.path(key).read_bytes()
    marker = cache / ".ct-source"
    legacy = hashlib.sha256(json.dumps([str(vol.resolve()), "0"]).encode()).hexdigest() + "\n"
    marker.write_text(legacy)
    with pytest.raises(ValueError, match="no array layout"):
        R.ChunkStore(str(vol), cache)
    assert marker.read_text() == legacy
    assert store.path(key).read_bytes() == saved


@pytest.mark.parametrize("load_absent", [False, True])
def test_unclaimed_cache_rejects_offline_history(tmp_path, load_absent):
    level = tmp_path / "ct" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1],
    }))
    (level / "0.0.0").write_bytes(b"*")
    cache = tmp_path / "cache"
    cache.mkdir()
    history = cache / ".absent"
    target = tmp_path / "previous"
    history.symlink_to(target)
    with pytest.raises(ValueError, match="no CT source marker"):
        R.ChunkStore(str(level.parent), cache, load_absent=load_absent)
    assert history.is_symlink() and not (cache / ".ct-source").exists()
    target.write_text("0.0.0\n")
    with pytest.raises(ValueError, match="no CT source marker"):
        R.ChunkStore(str(level.parent), cache, load_absent=load_absent)
    history.unlink()
    store = R.ChunkStore(str(level.parent), cache, load_absent=load_absent)
    assert store.ensure([(0, 0, 0)]) == 1
    assert store.chunk((0, 0, 0)).item() == 42
    assert target.read_text() == "0.0.0\n"


def test_claimed_cache_rejects_offline_history(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    def missing(store, key):
        if key == "0/.zarray":
            return json.dumps(dict(dtype="|u1", shape=[1, 1, 2], chunks=[1, 1, 1])).encode()
        raise HTTPError(key, 404, "missing", None, None)

    monkeypatch.setattr(R.ChunkStore, "_get_bytes", missing)
    args = ("https://example.invalid/ct.zarr", tmp_path / "cache", 1)
    history = R.ChunkStore(*args).absent_file
    target = tmp_path / "history"
    target.write_bytes(b"0.0.0")
    history.symlink_to(target)
    store = R.ChunkStore(*args)
    assert store.absent == {"0.0.0"}

    saved = target.rename(tmp_path / "offline")
    key = (0, 0, 1)
    with pytest.raises(FileNotFoundError):
        store.ensure([key])
    assert history.is_symlink() and not target.exists()
    assert store.absent == {"0.0.0"}
    with pytest.raises(FileNotFoundError):
        R.ChunkStore(*args)
    assert not R.ChunkStore(*args, load_absent=False).absent

    saved.rename(target)
    assert store.ensure([key]) == 1
    assert target.read_bytes() == b"0.0.0\n0.0.1\n"
    assert R.ChunkStore(*args).absent == {"0.0.0", "0.0.1"}


def test_absent_history_reopen_after_404(tmp_path, monkeypatch):
    from urllib.error import HTTPError

    def missing(store, key):
        if key == "0/.zarray":
            return json.dumps(dict(dtype="|u1", shape=[1, 1, 4], chunks=[1, 1, 1])).encode()
        raise HTTPError(key, 404, "missing", None, None)

    monkeypatch.setattr(R.ChunkStore, "_get_bytes", missing)
    args = ("https://example.invalid/ct.zarr", tmp_path, 1)
    history = R.ChunkStore(*args).absent_file
    # The second distinct key crosses a read boundary. The final key has no trailing newline.
    original = b"0.0.0\r\n" * 10922 + b"0.0.1\t0.0.2"
    history.write_bytes(original)
    store = R.ChunkStore(*args)
    assert store.absent == {"0.0.0", "0.0.1", "0.0.2"}
    assert history.read_bytes() == original
    assert store.ensure([(0, 0, 3)]) == 1
    assert R.ChunkStore(*args).absent == {"0.0.0", "0.0.1", "0.0.2", "0.0.3"}


@pytest.mark.parametrize("error", [IsADirectoryError, NotADirectoryError, PermissionError])
def test_ct_path_errors_need_repair_before_retry(tmp_path, monkeypatch, error):
    from unittest.mock import Mock

    store = R.ChunkStore(str(make_volume(tmp_path, (2, 1, 1))), tmp_path / "cache")
    key = (0, 0, 0)
    sleep = Mock()
    monkeypatch.setattr(R.time, "sleep", sleep)
    with monkeypatch.context() as patch:
        read = Mock(side_effect=error("bad chunk path"))
        patch.setattr(store, "_get_bytes", read)
        with pytest.raises(error, match="bad chunk path"):
            store.ensure([key])
        read.assert_called_once()
    sleep.assert_not_called()
    assert not store.absent and not store.absent_file.exists() and not store.path(key).exists()
    assert store.ensure([key]) == 1
    assert store.chunk(key).ravel().tolist() == [0, 1]


def test_remote_ct_file_error_does_not_mark_chunk_absent(tmp_path, monkeypatch):
    from io import BytesIO
    from unittest.mock import Mock

    meta = json.dumps(dict(dtype="|u1", shape=[1, 1, 1], chunks=[1, 1, 1])).encode()
    responses = [BytesIO(meta), FileNotFoundError("transport failure"), BytesIO(b"*")]
    monkeypatch.setattr(R.urllib.request, "urlopen", Mock(side_effect=responses))
    store = R.ChunkStore("https://example.invalid/ct", tmp_path)
    key = (0, 0, 0)
    with pytest.raises(FileNotFoundError, match="transport failure"):
        store.ensure([key])
    assert not store.absent and not store.absent_file.exists()
    assert store.ensure([key]) == 1
    assert store.chunk(key).item() == 42


@pytest.mark.parametrize("status", [403, 404])
def test_remote_ct_cache_distinguishes_forbidden_and_missing_chunks(tmp_path, monkeypatch, status):
    from urllib.error import HTTPError

    error = HTTPError("0/0.0.0", status, "injected CT response", None, None)
    readable = False

    def read(store, key):
        if key == "0/.zarray":
            return json.dumps(dict(dtype="|u1", shape=[1, 1, 1], chunks=[1, 1, 1])).encode()
        if readable:
            return bytes([71])
        raise error

    monkeypatch.setattr(R.ChunkStore, "_get_bytes", read)
    url = "https://example.invalid/ct.zarr"
    store = R.ChunkStore(url, tmp_path)
    key = (0, 0, 0)
    if status == 403:
        with pytest.raises(HTTPError) as caught:
            store.ensure([key])
        assert caught.value is error
        assert not store.absent_file.exists()
    else:
        assert store.ensure([key]) == 1
        assert store.absent_file.read_text() == "0.0.0\n"

    readable = True
    reopened = R.ChunkStore(url, tmp_path)
    reopened.ensure([key])
    expected = 71 if status == 403 else 0
    assert reopened.read_box(0, 1, 0, 1, 0, 1).item() == expected


def test_render_bounds_zero_padding_without_changing_rounding(tmp_path, monkeypatch):
    volume = np.array([[[0, 255]]], dtype=np.uint8)
    path = iox.write_zarr_layers(tmp_path / "volume.zarr", volume, chunks=(2, 2))
    args = (str(path), tmp_path / "cache", 1)
    R.ChunkStore(*args).ensure([(0, 0, 0)])
    points = np.array([[[-200., 0., 0.], [0.5 - 1e-15, 0., 0.], [1.5, 0., 0.], [100., 0., 0.]]])
    read_box = R.ChunkStore.read_box
    boxes = []

    def tracked_read(self, *bounds):
        boxes.append(bounds)
        return read_box(self, *bounds)

    monkeypatch.setattr(R.ChunkStore, "read_box", tracked_read)
    layers = R.render_layers(points, np.zeros_like(points), 1, args, procs=1)
    # The original padded origin rounds the second sample to exactly halfway.
    np.testing.assert_array_equal(layers[0, 0], [0, 128, 128, 0])
    assert boxes == [(-1, 2, -1, 2, -1, 3)]


def test_plan_chunks_skips_tile_outside_partial_edge(tmp_path):
    volume = iox.write_zarr_layers(
        tmp_path / "volume.zarr", np.zeros((3, 3, 7), dtype=np.uint8), chunks=(4, 4)
    )
    store = R.ChunkStore(str(volume), tmp_path / "cache")
    assert store.shape[2] % store.chunks[2] != 0
    pts = np.array([[[8.0, 1.0, 1.0]]])
    normals = np.array([[[0.0, 0.0, 1.0]]])
    offsets = np.array([0.0])

    assert R.plan_chunks(pts, normals, offsets, store) == []
    pts[0, 0, 0] = 7.0
    assert R.plan_chunks(pts, normals, offsets, store) == [(0, 0, 1)]


@pytest.mark.parametrize(("xs", "layers", "step"), [
    ([-3.0], 3, 1.0),  # The padded box ends at x=0.
    ([9.0], 3, 1.0),   # The padded box starts at the volume width.
    ([1e20], 1, 1.0),
    ([-float(2**63)], 1, 1.0),
    ([-float(2**62), float(2**62)], 1, 1.0),
    ([1e308], 3, 1e308),
])
def test_render_skips_tiles_without_a_readable_box(tmp_path, monkeypatch, xs, layers, step):
    volume = iox.write_zarr_layers(
        tmp_path / "volume.zarr", np.full((3, 3, 7), 71, dtype=np.uint8), chunks=(4, 4)
    )
    store = R.ChunkStore(str(volume), tmp_path / "cache")
    points = np.array([[[x, 1.0, 1.0] for x in xs]])
    normals = np.broadcast_to([1.0, 0.0, 0.0], points.shape)
    offsets = (np.arange(layers) - 0.5 * (layers - 1)) * step

    def unexpected_read(*args):
        pytest.fail("invalid tile reached read_box")

    monkeypatch.setattr(R.ChunkStore, "read_box", unexpected_read)
    with np.errstate(over="raise", invalid="raise"):
        assert R.plan_chunks(points, normals, offsets, store) == []
        rendered = R.render_layers(points, normals, layers, (str(volume), store.cache), step=step, procs=1)
    assert rendered.shape == (layers, 1, len(xs))
    assert not rendered.any()


def test_render_plan_reports_uncached_decoded_bytes(tmp_path, capsys):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path)
    volume = iox.write_zarr_layers(
        tmp_path / "volume.zarr", np.ones((64, 192, 256), dtype=np.uint8), chunks=(64, 64)
    )
    store = R.ChunkStore(str(volume), tmp_path / "cache")
    cached = (0, 1, 1)
    absent = (0, 1, 2)
    store.ensure([cached])
    store.absent_file.write_text(store.key(absent) + "\n")
    output = tmp_path / "surface"

    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(store.cache),
        "--out", str(output), "--normal-sign", "keep", "--voxel-um", "8",
        "--layers", "1", "--plan-only",
    ]) == 0

    plan = json.loads(capsys.readouterr().out)
    assert plan["to_fetch"] == plan["chunks"] - 2
    assert plan["to_fetch"] > 0
    decoded_bytes = plan["to_fetch"] * store.path(cached).stat().st_size
    assert plan["to_fetch_gb"] == round(decoded_bytes / 1e9, 2)
    assert plan["to_fetch_decoded_bytes"] == decoded_bytes
    assert not output.exists()


@pytest.mark.parametrize("axis_x", [0, 60])
@pytest.mark.parametrize("sign, step", [
    ("auto", 2), ("auto", -2), ("keep", -2), ("flip", -2), ("auto", 0),
])
def test_render_signed_depth_step(tmp_path, capsys, axis_x, sign, step):
    import tifffile

    from inksweep.cli import main

    # Swapping X and Z gives a plane at X=30 with normal -X. Intensities encode X.
    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4.0)
    x, z = (tifffile.imread(mesh / f"{coord}.tif") for coord in ("x", "z"))
    tifffile.imwrite(mesh / "x.tif", z)
    tifffile.imwrite(mesh / "z.tif", x)
    axis = tmp_path / "axis.json"
    axis.write_text(json.dumps({"control_points": [{"x": axis_x, "y": 0, "z": 0}]}))
    ramp = np.broadcast_to(np.arange(64, dtype=np.uint8), (64, 64, 64)).copy()
    volume = iox.write_zarr_layers(tmp_path / "vol.zarr", ramp)
    output = tmp_path / "surface"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(output), "--umbilicus", str(axis), "--voxel-um", "8", "--procs", "1",
        "--normal-sign", sign, "--layers", "3", "--step", str(step),
    ]
    assert main(args + ["--plan-only"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    assert plan == json.loads(capsys.readouterr().out.splitlines()[0])

    outward_x = 1 if axis_x == 0 else -1
    dx = abs(step) * outward_x if sign == "auto" else (step if sign == "flip" else -step)
    np.testing.assert_array_equal(iox.open_surface(output).read()[:, 8, 8], [30 - dx, 30, 30 + dx])
    manifest = json.loads((output / "surface.json").read_text())
    attrs = json.loads((output / "layers.zarr" / ".zattrs").read_text())["inksweep_render"]
    for meta in (manifest, attrs):
        assert meta["flip_normals"] is plan["flip_normals"]
        assert meta["outward_share_mesh_normals"] == plan["outward_share"] == float(axis_x == 60)
        if step:
            assert meta["flip_normals"] is (dx == step)
            assert meta["outward_share_plus_d"] == float(dx * outward_x > 0)
            assert meta["positive_d"] == ("away from the scroll axis" if dx * outward_x > 0
                                           else "towards the scroll axis")
        else:
            assert meta["outward_share_plus_d"] is None
            assert meta["positive_d"] == "undefined (zero layer step)"


@pytest.mark.parametrize("with_axis", [False, True])
def test_render_reports_outward_share_as_valid_json(tmp_path, capsys, with_axis):
    import tifffile

    from inksweep.cli import main

    def reject_nonfinite(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4.0)
    # Put the plane at x=30, with normals facing the axis at x=0.
    x, z = (tifffile.imread(mesh / f"{coord}.tif") for coord in ("x", "z"))
    tifffile.imwrite(mesh / "x.tif", z)
    tifffile.imwrite(mesh / "z.tif", x)
    volume = make_volume(tmp_path, shape=(64, 64, 64))
    output = tmp_path / "surface"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(output), "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
    ]
    if with_axis:
        axis = tmp_path / "axis.json"
        axis.write_text(json.dumps({"control_points": [{"x": 0, "y": 0, "z": z} for z in (0, 40)]}))
        args.extend(["--umbilicus", str(axis)])

    assert main(args) == 0
    plan = json.loads(capsys.readouterr().out.splitlines()[0], parse_constant=reject_nonfinite)
    manifest = json.loads((output / "surface.json").read_text(), parse_constant=reject_nonfinite)
    attrs = json.loads((output / "layers.zarr" / ".zattrs").read_text(), parse_constant=reject_nonfinite)
    expected = 0.0 if with_axis else None
    assert plan["outward_share"] == expected
    assert manifest["outward_share_mesh_normals"] == expected
    assert manifest["outward_share_plus_d"] == expected
    assert (manifest["measured_px"] > 0) == with_axis
    assert attrs["inksweep_render"]["outward_share_mesh_normals"] == expected


@pytest.mark.parametrize(("case", "expected"), [
    ("finite", [30.0, 30.0]),
    ("missing", None),
    ("infinite_corner", [30.0, 30.0]),
])
def test_render_reports_finite_z_range(tmp_path, case, expected):
    import tifffile

    from inksweep.cli import main

    def reject_nonfinite(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    mesh = make_mesh(tmp_path, rows=5, cols=5)
    if case == "missing":
        tifffile.imwrite(mesh / "x.tif", np.full((5, 5), -1, dtype=np.float32))
    elif case == "infinite_corner":
        z = tifffile.imread(mesh / "z.tif")
        z[0, 0] = np.inf
        tifffile.imwrite(mesh / "z.tif", z)
    volume = make_volume(tmp_path, shape=(64, 64, 64))
    output = tmp_path / "surface"

    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(output), "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
    ]) == 0

    manifest = json.loads((output / "surface.json").read_text(), parse_constant=reject_nonfinite)
    attrs = json.loads((output / "layers.zarr" / ".zattrs").read_text(), parse_constant=reject_nonfinite)
    assert manifest["z_range"] == attrs["inksweep_render"]["z_range"] == expected


@pytest.mark.parametrize(("rows", "axis_x", "options", "flip", "share"), [
    (3, 0, [], True, 0.0),
    (3, 60, [], False, 1.0),
    (2, 0, [], None, None),
    (2, 0, ["--force"], False, None),
    (2, 0, ["--normal-sign", "flip"], True, None),
])
def test_render_auto_normal_sign_on_sparse_mesh(tmp_path, capsys, rows, axis_x, options, flip, share):
    import tifffile

    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=rows, cols=3, step=2.0)
    # Swap x and z so the mesh normals point along -x.
    x, z = (tifffile.imread(mesh / f"{coord}.tif") for coord in ("x", "z"))
    tifffile.imwrite(mesh / "x.tif", z)
    tifffile.imwrite(mesh / "z.tif", x)
    volume = make_volume(tmp_path, shape=(64, 64, 64))
    axis = tmp_path / "axis.json"
    axis.write_text(json.dumps({"control_points": [{"x": axis_x, "y": 0, "z": z} for z in (0, 64)]}))
    cache = tmp_path / "cache"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache),
        "--out", str(tmp_path / "surface"), "--voxel-um", "8", "--layers", "1",
        "--umbilicus", str(axis), "--plan-only", *options,
    ]

    if flip is None:
        with pytest.raises(SystemExit, match="no valid normal samples"):
            main(args)
        assert not cache.exists()
    else:
        assert main(args) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["flip_normals"] is flip
        assert plan["outward_share"] == share


@pytest.mark.parametrize(("options", "flip"), [
    ([], None),
    (["--force"], False),
    (["--normal-sign", "keep"], False),
    (["--normal-sign", "flip"], True),
])
def test_render_tangent_normals_have_no_radial_sign(tmp_path, capsys, options, flip):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4.0)
    volume = make_volume(tmp_path, shape=(40, 64, 64))
    axis = tmp_path / "axis.json"
    axis.write_text(json.dumps({"control_points": [{"x": 0, "y": 0, "z": z} for z in (0, 40)]}))
    output = tmp_path / "surface"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(output), "--umbilicus", str(axis), "--voxel-um", "8",
        "--layers", "1", "--procs", "1", *options,
    ]

    if flip is None:
        with pytest.raises(SystemExit, match="no valid normal samples"):
            main(args)
        assert not output.exists()
    else:
        assert main(args) == 0
        plan = json.loads(capsys.readouterr().out.splitlines()[0])
        manifest = json.loads((output / "surface.json").read_text())
        assert plan["flip_normals"] is flip
        assert plan["outward_share"] is None
        assert manifest["outward_share_plus_d"] is None
        assert manifest["positive_d"] == "unknown (no radial normal samples)"
        assert manifest["measured_px"] == 0


@pytest.mark.parametrize(("options", "flip"), [
    ([], None),
    (["--force"], False),
    (["--normal-sign", "flip"], True),
])
def test_render_reports_tied_normal_directions(tmp_path, capsys, options, flip):
    import tifffile

    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=3, cols=3, step=2.0)
    x, z = (tifffile.imread(mesh / f"{coord}.tif") for coord in ("x", "z"))
    tifffile.imwrite(mesh / "x.tif", z)
    tifffile.imwrite(mesh / "z.tif", x)
    volume = make_volume(tmp_path, shape=(64, 64, 64))
    axis = tmp_path / "axis.json"
    # The axis crosses x=30 at z=42, midway between the two sampled columns.
    axis.write_text(json.dumps({"control_points": [
        {"x": 28, "y": 0, "z": 40},
        {"x": 32, "y": 0, "z": 44},
    ]}))
    output = tmp_path / "surface"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(output), "--umbilicus", str(axis), "--voxel-um", "8",
        "--layers", "1", "--procs", "1", *options,
    ]
    if flip is None:
        with pytest.raises(SystemExit, match="outward share 0.500"):
            main(args)
        assert not output.exists()
        return

    assert main(args) == 0

    plan = json.loads(capsys.readouterr().out.splitlines()[0])
    manifest = json.loads((output / "surface.json").read_text())
    assert plan["flip_normals"] is flip
    assert manifest["measured_px"] == 4
    assert manifest["outward_share_plus_d"] == 0.5
    assert manifest["positive_d"] == "mixed (equal inward and outward shares)"


@pytest.mark.parametrize("option, value", [
    ("--layers", "0"),
    ("--layers", "-1"),
    ("--step", "nan"),
    ("--step", "inf"),
    ("--render-scale", "0"),
    ("--render-scale", "nan"),
    ("--voxel-um", "0"),
    ("--voxel-um", "inf"),
])
def test_render_rejects_invalid_geometry_options_before_io(tmp_path, option, value):
    from inksweep.cli import main

    cache = tmp_path / "cache"
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match=option):
        main([
            "render", str(tmp_path / "missing-mesh"), "--volume", str(tmp_path / "missing-volume"),
            "--cache", str(cache), "--out", str(output), "--voxel-um", "8", option, value,
        ])
    assert not cache.exists()
    assert not output.exists()


def test_render_cli_rejects_nonfinite_layer_offsets_before_io(tmp_path):
    from inksweep.cli import main

    with pytest.raises(SystemExit, match="--step and --layers produce nonfinite layer offsets"):
        main([
            "render", str(tmp_path / "missing-mesh"), "--volume", str(tmp_path / "volume"),
            "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "out"),
            "--voxel-um", "8", "--layers", "5", "--step", "1e308",
        ])


def test_render_layers_rejects_nonfinite_layer_offsets_before_io(tmp_path):
    pts = np.ones((1, 1, 3), dtype=np.float32)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="nonfinite layer offsets"):
        R.render_layers(pts, pts, 5, (str(tmp_path / "volume"), str(cache), 1),
                        step=-1e308, procs=1)
    assert not cache.exists()


@pytest.mark.parametrize("rows, cols, scale, shape", [
    (5, 5, "0.01", "0 × 0"),
    (3, 5, "0.03125", "0 × 1"),
    (5, 3, "0.03125", "1 × 0"),
])
def test_render_rejects_empty_raster(tmp_path, rows, cols, scale, shape):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=rows, cols=cols, step=4)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    cache = tmp_path / "cache"
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match=f"empty raster .*{shape}"):
        main([
            "render", str(mesh), "--volume", str(volume), "--cache", str(cache),
            "--out", str(output), "--voxel-um", "8", "--render-scale", scale,
            "--normal-sign", "keep", "--plan-only",
        ])
    assert not cache.exists()
    assert not output.exists()


@pytest.mark.parametrize("plan_args", [[], ["--plan-only"]], ids=["render", "plan"])
@pytest.mark.parametrize("scale", ["1e308", "1e18", "1e9", "1e8"])
def test_render_rejects_unrepresentable_raster(tmp_path, monkeypatch, scale, plan_args):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4)
    cache = tmp_path / "cache"
    output = tmp_path / "out"

    def unexpected_normals(_):
        pytest.fail("raster size must be checked before computing normals")

    monkeypatch.setattr(R, "vertex_normals", unexpected_normals)
    with pytest.raises(SystemExit, match="--render-scale produces a raster too large"):
        main([
            "render", str(mesh), "--volume", str(tmp_path / "volume"),
            "--cache", str(cache), "--out", str(output), "--voxel-um", "8",
            "--render-scale", scale, "--normal-sign", "keep", *plan_args,
        ])
    assert not cache.exists()
    assert not output.exists()


@pytest.mark.parametrize("sx, sy", [(1 / 32, 1 / 64), (1 / 64, 1 / 32)])
def test_render_axis_scales(tmp_path, capsys, sx, sy):
    from inksweep.cli import main

    # Span multiple plan tiles and more than 65536 pixels in the full render.
    mesh = make_mesh(tmp_path, rows=10, cols=14, step=4, z0=2)
    (mesh / "meta.json").write_text(json.dumps({"scale": [sx, sy]}))
    ramp = np.broadcast_to(np.arange(88, dtype=np.uint8)[None, :, None], (5, 88, 100)).copy()
    volume = iox.write_zarr_layers(tmp_path / "vol.zarr", ramp)
    output = tmp_path / "out"
    args = ["render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
            "--out", str(output), "--voxel-um", "8", "--render-scale", "0.5",
            "--normal-sign", "keep", "--layers", "1", "--procs", "1", "--fetch-workers", "1"]
    assert main([*args, "--plan-only"]) == 0
    plan = json.loads(capsys.readouterr().out)
    h, w = int(10 * 0.5 / sy), int(14 * 0.5 / sx)
    assert plan["render_hw"] == [h, w]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0]) == plan

    # CT intensity is Y. Nearest nodes on the border have no normal.
    row = (np.arange(h)[:, None] + 0.5) * sy / 0.5
    col = (np.arange(w) + 0.5) * sx / 0.5
    inner = (np.rint(row) > 0) & (np.rint(row) < 9) & (np.rint(col) > 0) & (np.rint(col) < 13)
    expected = np.where(inner, np.floor(40 + 4 * row + 0.5), 0)
    np.testing.assert_array_equal(iox.open_surface(output).read()[0], expected)


@pytest.mark.parametrize("shape, scale, expected", [
    ((12, 16), [0.05000000074505806] * 2, [240, 320]),  # float32 grid scale in Paris 4
    ((11, 17), [0.3, 0.375], [29, 57]),
    ((5, 7), [2, 2], [3, 4]),  # positive half ties round up
    ((7, 8), [0.6, 0.45], [16, 13]),
    ((5, 7), [0.4, 0.4], [12, 17]),  # float32 0.4 puts both extents just below a tie
])
def test_rounds_render_size(tmp_path, capsys, shape, scale, expected):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=shape[0], cols=shape[1], step=1)
    (mesh / "meta.json").write_text(json.dumps({"scale": scale}))
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    args = ["render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
            "--out", str(out), "--voxel-um", "8", "--normal-sign", "keep", "--layers", "1",
            "--procs", "1", "--fetch-workers", "1"]
    assert main([*args, "--plan-only"]) == 0
    assert json.loads(capsys.readouterr().out)["render_hw"] == expected
    assert main(args) == 0
    assert iox.open_surface(out).read().shape == (1, *expected)


@pytest.mark.parametrize("zoom, shape, origin, step", [
    (1.0, (29, 57), (0.25, 0.1), (0.375, 0.3)),
    (0.625, (18, 35), (0.4, 0.34), (0.6, 0.48)),
])
def test_centered_render_axes(zoom, shape, origin, step):
    y, x = np.mgrid[:11, :17].astype(np.float32)
    p = np.stack((x, y, np.ones_like(x)), axis=-1)
    n = R.vertex_normals(p)
    scale = (0.3, 0.375)
    assert R.render_shape(p, scale, zoom) == shape
    rows, cols = np.arange(shape[0]), np.arange(shape[1])
    pts, _ = R.surface_at_pixels(p, n, rows, cols, scale, zoom)
    yy = origin[0] + step[0] * rows[:, None]
    xx = origin[1] + step[1] * cols
    valid = (yy <= 10) & (xx <= 16)
    np.testing.assert_array_equal(np.isfinite(pts).all(-1), valid)
    np.testing.assert_allclose(pts[valid, :2], np.stack(np.broadcast_arrays(xx, yy), axis=-1)[valid], atol=2e-6)

    # A planning block uses the full canvas origin, even if it omits pixel zero.
    block, _ = R.surface_at_pixels(p, n, rows[3::4], cols[5::4], scale, zoom)
    np.testing.assert_array_equal(block, pts[3::4, 5::4])


def test_centered_render_single_pixel_and_explicit_offset():
    y, x = np.mgrid[:5, :5].astype(np.float32)
    p = np.stack((x, y, np.ones_like(x)), axis=-1)
    n = R.vertex_normals(p)
    first = np.array([0])
    pts, _ = R.surface_at_pixels(p, n, first, first, 0.25, 0.0625)
    np.testing.assert_array_equal(pts[0, 0], [2.5, 2.5, 1])
    for offset in (0.0, 0.5):
        pts, _ = R.surface_at_pixels(p, n, first, first, 0.25, 0.0625, pix_off=offset)
        np.testing.assert_array_equal(pts[0, 0], [4 * offset, 4 * offset, 1])
    for scale in (1e-308, 1e44, 1e308):
        pts, _ = R.surface_at_pixels(p, n, first, first, scale, scale)
        np.testing.assert_array_equal(pts[0, 0], [0.5, 0.5, 1])


def test_centered_render_matches_plan_on_zoomed_grid(tmp_path, capsys):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=21, cols=23, step=2, z0=2)
    (mesh / "meta.json").write_text(json.dumps({"scale": [0.092, 0.108]}))
    ramp = np.broadcast_to(np.arange(88, dtype=np.uint8)[None, :, None], (5, 88, 100)).copy()
    volume = iox.write_zarr_layers(tmp_path / "vol.zarr", ramp)
    out = tmp_path / "out"
    args = ["render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
            "--out", str(out), "--voxel-um", "8", "--render-scale", "1.375",
            "--normal-sign", "keep", "--layers", "1", "--procs", "1", "--fetch-workers", "1"]
    assert main([*args, "--plan-only"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["render_hw"] == [267, 344]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0]) == plan
    # The centre row lands halfway between grid rows 10 and 11. The first
    # column with an interior nearest node is 8, independent of strip size.
    layer = iox.open_surface(out).read()[0]
    assert layer[133, 7] == 0
    assert layer[133, 8] == 61
    assert layer[133, 172] == 61


def test_render_axis_scale_range():
    p = np.zeros((5, 6, 3))
    assert R.render_shape(p, (2e-308, 1e-308), 1e-308) == (5, 3)
    with pytest.raises(ValueError, match="raster dimension"):
        R.render_shape(p, (1, 1e-308))


def test_render_shape_with_equal_tiny_scales():
    assert R.render_shape(np.zeros((5, 5, 3)), 1e-308, 1e-308) == (5, 5)


def test_render_accepts_single_pixel_raster(tmp_path, capsys):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(tmp_path / "out"), "--voxel-um", "8", "--render-scale", "0.0625",
        "--normal-sign", "keep", "--plan-only",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["render_hw"] == [1, 1]


@pytest.mark.parametrize("metadata", [
    {},
    {"scale": []},
    {"scale": None},
    {"scale": [None, 0.25]},
    {"scale": [0, 0.25]},
    {"scale": [-0.25, 0.25]},
    {"scale": [float("nan"), 0.25]},
    {"scale": [float("inf"), 0.25]},
    {"scale": [0.25, None]},
    {"scale": [0.25, 0]},
    {"scale": [0.25, -1]},
    {"scale": [0.25, float("nan")]},
    {"scale": [0.25, float("inf")]},
    {"scale": [0.25, True]},
    {"scale": [0.25, 0.5, 1]},
])
def test_render_rejects_invalid_mesh_scale(tmp_path, metadata):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4)
    (mesh / "meta.json").write_text(json.dumps(metadata))
    cache = tmp_path / "cache"
    with pytest.raises(SystemExit, match="tifxyz meta.json scale"):
        main([
            "render", str(mesh), "--volume", str(tmp_path / "volume"), "--cache", str(cache),
            "--out", str(tmp_path / "out"), "--voxel-um", "8", "--normal-sign", "keep", "--plan-only",
        ])
    assert not cache.exists()


@pytest.mark.parametrize(("layers", "step"), [(1, 1.0), (4, -2.0), (5, 2.0), (10_000_000, 0.0)])
def test_render_plan_uses_only_outer_offsets(tmp_path, monkeypatch, capsys, layers, step):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4)
    volume = iox.write_zarr_layers(tmp_path / "volume.zarr", np.zeros((8, 32, 32), dtype=np.uint8))
    plan_chunks = R.plan_chunks

    def plan_with_endpoint_control(points, normals, offsets, store):
        if layers < 10:
            full_offsets = (np.arange(layers) - 0.5 * (layers - 1)) * step
            expected = plan_chunks(points, normals, full_offsets, store)
        else:
            expected = plan_chunks(points, normals, np.array([0.0]), store)
        assert len(offsets) <= 2
        actual = plan_chunks(points, normals, offsets, store)
        assert actual == expected
        return actual

    arange = np.arange

    def bounded_arange(stop, *args, **kwargs):
        assert stop != 10_000_000
        return arange(stop, *args, **kwargs)

    monkeypatch.setattr(np, "arange", bounded_arange)
    monkeypatch.setattr(R, "plan_chunks", plan_with_endpoint_control)
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(tmp_path / "out"), "--normal-sign", "keep", "--voxel-um", "8",
        "--layers", str(layers), "--step", str(step), "--plan-only",
    ]) == 0
    assert json.loads(capsys.readouterr().out)["layers"] == layers


@pytest.mark.parametrize("overlap", ["same", "alias", "case-alias", "source-inside", "source-in-stack", "output-inside"])
def test_render_rejects_overlapping_mesh_paths(tmp_path, overlap):
    from inksweep.cli import main

    out = tmp_path / "out"
    out.mkdir()
    mesh_copy = out / "mesh.tifxyz"
    if overlap in {"source-inside", "source-in-stack"}:
        containing_output = mesh_copy if overlap == "source-inside" else out / "layers.zarr"
        containing_output.mkdir()
        mesh = make_mesh(containing_output)
    else:
        mesh = make_mesh(tmp_path)
        if overlap in {"same", "alias", "case-alias"}:
            mesh = mesh.rename(mesh_copy)
            if overlap == "alias":
                alias = tmp_path / "alias.tifxyz"
                alias.symlink_to(mesh, target_is_directory=True)
                mesh = alias
            if overlap == "case-alias":
                mesh = mesh.with_name("MESH.TIFXYZ")
                if not mesh.exists():
                    pytest.skip("case-sensitive filesystem")
        else:
            out = mesh / "output"
    original = (mesh / "meta.json").read_bytes()
    cache = tmp_path / "cache"
    with pytest.raises(SystemExit, match="mesh paths overlap"):
        main([
            "render", str(mesh), "--volume", str(tmp_path / "unused-volume"), "--cache", str(cache),
            "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1",
        ])
    assert (mesh / "meta.json").read_bytes() == original
    assert not cache.exists()


@pytest.mark.parametrize("missing", ["x.tif", "y.tif", "z.tif", "meta.json"])
def test_render_rejects_incomplete_mesh_copy(tmp_path, missing):
    import shutil

    mesh = make_mesh(tmp_path)
    out = tmp_path / "out"
    layers = np.ones((1, 4, 4), dtype=np.uint8)
    snapshot = shutil.copytree(mesh, tmp_path / "snapshot")
    R._publish_render_snapshot(out, snapshot, layers, {})
    original = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}

    # A required file missing from the staged mesh must still abort publication.
    snapshot = shutil.copytree(mesh, tmp_path / "snapshot")
    (snapshot / missing).unlink()
    with pytest.raises(FileNotFoundError, match=missing):
        R._publish_render_snapshot(out, snapshot, layers + 1, {})
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == original
    assert not list(out.glob(".render.*"))


def test_render_checks_mesh_before_copy(tmp_path, monkeypatch):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path)
    out = tmp_path / "out"
    args = [
        "render", str(mesh), "--volume", str(make_volume(tmp_path)), "--cache", str(tmp_path / "cache"),
        "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1",
    ]
    monkeypatch.setattr(R.shutil, "copytree", lambda *a, **kw: pytest.fail("unexpected mesh copy"))
    assert main(args + ["--plan-only"]) == 0
    (mesh / "meta.json").unlink()
    with pytest.raises(FileNotFoundError, match="meta.json"):
        main(args)
    assert not out.exists()


def test_render_publishes_rendered_mesh(tmp_path, monkeypatch):
    import tifffile

    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2, z0=12)
    source = tmp_path / "linked.tifxyz"
    source.symlink_to(mesh, target_is_directory=True)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "nested" / "out"
    args = [
        "render", str(source), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8",
        "--layers", "1", "--procs", "1", "--fetch-workers", "1",
    ]
    z = mesh / "z.tif"
    original = z.read_bytes()
    render = R.render_layers

    def edit_source(*args, **kwargs):
        layers = render(*args, **kwargs)
        tifffile.imwrite(z, tifffile.imread(z) + 5)
        return layers

    with monkeypatch.context() as patch:
        patch.setattr(R, "render_layers", edit_source)
        assert main(args) == 0
    assert z.read_bytes() != original
    assert (out / "mesh.tifxyz" / "z.tif").read_bytes() == original
    manifest = json.loads((out / "surface.json").read_text())
    attrs = json.loads((out / "layers.zarr" / ".zattrs").read_text())
    assert manifest["mesh"] == source.name
    assert manifest["mesh_sha256"] == attrs["inksweep_render"]["mesh_sha256"]
    assert manifest["mesh_sha256"]["z.tif"] == hashlib.sha256(original).hexdigest()
    assert iox.open_surface(out).read().max() == 12
    assert main(args) == 0
    assert iox.open_surface(out).read().max() == 17
    assert (out / "mesh.tifxyz" / "z.tif").read_bytes() == z.read_bytes()


@pytest.mark.parametrize("pages", [False, True])
def test_mesh_mask_excludes_vertices(tmp_path, pages):
    import tifffile

    mesh = make_mesh(tmp_path, rows=5, cols=7)
    x = tifffile.imread(mesh / "x.tif")
    x[1, 1] = -1
    tifffile.imwrite(mesh / "x.tif", x)
    # Any zero in a vertex's 2 by 3 block excludes it. Only the first page counts.
    mask = np.full((10, 21), 255, dtype=np.uint8)
    mask[5, 11] = mask[-1, -1] = 0
    mask[6, :3] = [1, 128, 254]
    if pages:
        mask = np.stack([mask, np.zeros_like(mask)])
    tifffile.imwrite(mesh / "mask.tif", mask, photometric="minisblack")

    p, valid, _ = R.load_tifxyz(mesh)
    expected = np.ones((5, 7), dtype=bool)
    expected[1, 1] = expected[2, 3] = expected[-1, -1] = False
    np.testing.assert_array_equal(valid, expected)
    assert np.isnan(p[~valid]).all()
    assert np.isfinite(p[valid]).all()


@pytest.mark.parametrize("case", ["size", "rgb", "truncated"])
def test_reject_bad_mesh_mask(tmp_path, case):
    import tifffile

    mesh = make_mesh(tmp_path, rows=5, cols=7)
    path = mesh / "mask.tif"
    if case == "rgb":
        tifffile.imwrite(path, np.ones((5, 7, 3), np.uint8), photometric="rgb")
    else:
        tifffile.imwrite(path, np.ones((6 if case == "size" else 5, 7), np.uint8))
        if case == "truncated":
            with path.open("r+b") as stream:
                stream.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="mask.tif"):
        R.load_tifxyz(mesh)


def test_render_hashes_optional_mesh_mask_on_rerun(tmp_path):
    import tifffile

    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    mask = mesh / "mask.tif"
    for value in (255, 0, None):
        if value is None:
            mask.unlink()
        else:
            tifffile.imwrite(mask, np.full((4, 4), value, dtype=np.uint8))
        assert main([
            "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
            "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
        ]) == 0
        assert iox.open_surface(out).read().max() == (0 if value == 0 else 30)
        expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in mesh.iterdir()}
        manifest = json.loads((out / "surface.json").read_text())
        attrs = json.loads((out / "layers.zarr" / ".zattrs").read_text())
        assert manifest["mesh_sha256"] == attrs["inksweep_render"]["mesh_sha256"] == expected
        assert (out / "mesh.tifxyz" / "mask.tif").exists() == mask.exists()


@pytest.mark.parametrize("failure", ["copy", "manifest", "publish", "rollback"])
def test_render_rerun_preserves_previous_outputs(tmp_path, monkeypatch, failure):
    from pathlib import Path

    from inksweep import io, render
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"),
        "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8",
        "--procs", "1", "--fetch-workers", "1",
    ]
    assert main(args + ["--layers", "1"]) == 0
    (out / "notes.txt").write_text("keep")
    original = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    (mesh / "new.txt").write_text("updated mesh")

    def fail(*args, **kwargs):
        raise OSError("injected render failure")

    rename = render.os.rename

    def fail_publication(src, dst):
        if Path(dst) == out / "surface.json" and Path(src).parent.name == "new":
            fail()
        if failure == "rollback" and Path(dst) == out / "layers.zarr" and Path(src).parent.name == "previous":
            raise OSError("injected rollback failure")
        return rename(src, dst)

    with monkeypatch.context() as patch:
        if failure == "copy":
            patch.setattr(render.shutil, "copytree", fail)
        elif failure == "manifest":
            patch.setattr(io, "write_json", fail)
        else:
            patch.setattr(render.os, "rename", fail_publication)
        with pytest.raises(OSError, match="injected render failure") as error:
            main(args + ["--layers", "3"])

    assert not list(out.glob(".render-mesh.*"))
    if failure == "rollback":
        recovery, = out.glob(".render.*")
        backup = recovery / "previous" / "layers.zarr"
        assert render.tree_sha256(backup) == json.loads(original[Path("surface.json")])["layers_tree_sha256"]
        assert any(str(backup) in note for note in error.value.__notes__)
        assert (out / "surface.json").read_bytes() == original[Path("surface.json")]
        assert (out / "notes.txt").read_text() == "keep"
        return

    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == original
    assert main(args + ["--layers", "3"]) == 0
    assert io.open_surface(out).layers.shape[0] == 3
    manifest = json.loads((out / "surface.json").read_text())
    assert manifest["n_layers"] == 3
    assert manifest["layers_tree_sha256"] == render.tree_sha256(out / "layers.zarr")
    assert (out / "mesh.tifxyz" / "new.txt").read_text() == "updated mesh"
    assert (out / "notes.txt").read_text() == "keep"


@pytest.mark.parametrize("output_name", ["mesh.tifxyz", "layers.zarr"])
@pytest.mark.parametrize("source", ["volume", "cache", "cache-alias"])
def test_render_preserves_ct_inputs_inside_outputs(tmp_path, output_name, source):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=3, cols=3, step=2)
    out = tmp_path / "out"
    output = out / output_name
    output.mkdir(parents=True)
    volume = make_volume(output if source == "volume" else tmp_path, shape=(32, 64, 64))
    cache = tmp_path / "cache" if source == "volume" else output / "cache"
    if source == "cache-alias":
        alias = tmp_path / "output-alias"
        alias.symlink_to(output, target_is_directory=True)
        cache = alias / "cache"
    original = {p.relative_to(volume): p.read_bytes() for p in volume.rglob("*") if p.is_file()}

    with pytest.raises(SystemExit, match=rf"--{source.split('-')[0]}.*overlap"):
        main([
            "render", str(mesh), "--volume", str(volume), "--cache", str(cache), "--out", str(out),
            "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
            "--fetch-workers", "1", "--no-coarse-check",
        ])

    assert {p.relative_to(volume): p.read_bytes() for p in volume.rglob("*") if p.is_file()} == original
    assert not cache.exists()
    assert not (out / "surface.json").exists()


def test_render_allows_cache_beside_outputs(tmp_path):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=3, cols=3, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    cache = out / "ct-cache"
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache), "--out", str(out),
        "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
        "--fetch-workers", "1", "--no-coarse-check",
    ]) == 0
    assert (cache / ".ct-source").is_file()
    assert (out / "surface.json").is_file()


def test_render_preserves_cache_in_new_case_alias(tmp_path):
    from inksweep.cli import main

    if not tmp_path.with_name(tmp_path.name.upper()).exists():
        pytest.skip("case-sensitive filesystem")
    mesh = make_mesh(tmp_path, rows=3, cols=3, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    cache = out / "LAYERS.ZARR" / "cache"
    with pytest.raises(SystemExit, match=r"--cache.*overlap"):
        main([
            "render", str(mesh), "--volume", str(volume), "--cache", str(cache), "--out", str(out),
            "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
            "--fetch-workers", "1", "--no-coarse-check",
        ])
    assert not (out / "surface.json").exists()


@pytest.mark.parametrize("workers", [0, -1])
@pytest.mark.parametrize("plan_only", [False, True])
def test_render_rejects_nonpositive_fetch_workers(tmp_path, workers, plan_only):
    from inksweep.cli import main

    cache = tmp_path / "cache"
    out = tmp_path / "out"
    args = [
        "render", str(tmp_path / "missing.tifxyz"), "--volume", str(tmp_path / "missing.zarr"),
        "--cache", str(cache), "--out", str(out), "--voxel-um", "8", "--fetch-workers", str(workers),
    ]
    if plan_only:
        args.append("--plan-only")

    with pytest.raises(SystemExit, match="--fetch-workers must be positive"):
        main(args)
    assert not cache.exists()
    assert not out.exists()


@pytest.mark.parametrize("workers", [0, -1])
def test_ct_store_rejects_nonpositive_fetch_workers_before_io(tmp_path, workers):
    cache = tmp_path / "cache"

    with pytest.raises(ValueError, match="fetch workers must be positive"):
        R.ChunkStore(str(tmp_path / "missing.zarr"), cache, workers=workers)
    assert not cache.exists()


@pytest.mark.parametrize("name", ["mesh.tifxyz", "layers.zarr", "surface.json"])
def test_render_rejects_wrong_output_type_before_cache_io(tmp_path, name):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    out.mkdir()
    destination = out / name
    if name == "surface.json":
        destination.mkdir()
    else:
        destination.write_text("keep")
    cache = tmp_path / "cache"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache),
        "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8",
        "--procs", "1", "--fetch-workers", "1", "--layers", "1",
    ]

    with pytest.raises(ValueError, match="unexpected render output type"):
        main(args)
    assert list(out.iterdir()) == [destination]
    assert not cache.exists()
    assert main(args + ["--plan-only"]) == 0
    assert list(out.iterdir()) == [destination]


@pytest.mark.parametrize("dangling", [False, True])
def test_render_rejects_unusable_output_directory_before_cache_io(tmp_path, dangling):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    if dangling:
        out.symlink_to(tmp_path / "missing", target_is_directory=True)
    else:
        out.write_text("keep")
    cache = tmp_path / "cache"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache),
        "--out", str(out), "--normal-sign", "keep", "--voxel-um", "8",
        "--procs", "1", "--fetch-workers", "1", "--layers", "1",
    ]

    with pytest.raises(ValueError, match="expected a render output directory"):
        main(args)
    assert not cache.exists()
    assert main(args + ["--plan-only"]) == 0

    out.unlink()
    actual = tmp_path / "actual"
    actual.mkdir()
    out.symlink_to(actual, target_is_directory=True)
    assert main(args) == 0
    assert (actual / "surface.json").is_file()


@pytest.mark.parametrize("layer_divisor", [4, 32])
def test_render_rejects_unrepresentable_stack_before_cache_io(tmp_path, monkeypatch, layer_divisor):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache), "--out", str(out),
        "--normal-sign", "keep", "--voxel-um", "8", "--procs", "1", "--fetch-workers", "1",
        "--layers", str(np.iinfo(np.intp).max // layer_divisor), "--step", "0",
    ]

    def unexpected_render(*args, **kwargs):
        pytest.fail("oversized stack reached CT sampling")

    monkeypatch.setattr(R, "render_layers", unexpected_render)
    assert main(args + ["--plan-only"]) == 0
    # Use a fresh cache to check that an ordinary render leaves no side effects.
    cache = tmp_path / "render-cache"
    args[args.index("--cache") + 1] = str(cache)
    with pytest.raises(SystemExit, match="layer (stack exceeds|offsets exceed) the NumPy index range"):
        main(args)
    assert not cache.exists()
    assert not out.exists()


@pytest.mark.parametrize("shape, layer_divisor", [((8, 8, 3), 32), ((1, 1, 3), 4)])
def test_render_layers_rejects_unrepresentable_allocations(monkeypatch, shape, layer_divisor):
    points = np.empty(shape, dtype=np.float32)

    def unexpected_arange(*args, **kwargs):
        pytest.fail("oversized render reached offset allocation")

    monkeypatch.setattr(np, "arange", unexpected_arange)
    with pytest.raises(ValueError, match="layer (stack exceeds|offsets exceed) the NumPy index range"):
        R.render_layers(points, points, np.iinfo(np.intp).max // layer_divisor, ())


@pytest.mark.parametrize("coarse", [True, False])
def test_render_recovered_chunk(tmp_path, coarse):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = tmp_path / "ct"
    (volume / "0").mkdir(parents=True)
    (volume / "0/.zarray").write_text(json.dumps(dict(dtype="|u1", shape=[64] * 3, chunks=[64] * 3)))
    cache, out = tmp_path / "cache", tmp_path / "out"
    store = R.ChunkStore(str(volume), cache)
    key = (0, 0, 0)
    store.absent_file.write_text("0.0.0\n")
    iox.write_bytes(store.path(key), bytes([37]) * store.chunk_bytes)
    args = [
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache), "--out", str(out),
        "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--procs", "1",
    ]
    # No coarse level is needed once the sole missing chunk has been restored.
    assert main(args if coarse else args + ["--no-coarse-check"]) == 0
    assert json.loads((out / "surface.json").read_text())["absent_chunks"] == 0
    assert iox.open_surface(out / "layers.zarr").read().max() == 37
    assert store.absent_file.read_text() == "0.0.0\n"


def test_skip_known_absent_paths(tmp_path, monkeypatch, capsys):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = tmp_path / "ct"
    (volume / "0").mkdir(parents=True)
    (volume / "0/.zarray").write_text(json.dumps(dict(dtype="|u1", shape=[64] * 3, chunks=[64] * 3)))
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(volume), cache)
    store.absent_file.write_text("0.0.0\n")
    store = R.ChunkStore(str(volume), cache)
    probes = []
    path = R.ChunkStore.path

    def track(self, key):
        probes.append(key)
        return path(self, key)

    monkeypatch.setattr(R.ChunkStore, "path", track)
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(cache), "--out", str(tmp_path / "out"),
        "--normal-sign", "keep", "--voxel-um", "8", "--layers", "1", "--plan-only",
    ]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["chunks"] == 1 and plan["to_fetch"] == 0
    assert store.ensure([(0, 0, 0)]) == 0
    assert probes == []


def test_render_releases_chunk_plan_before_sampling(tmp_path, monkeypatch):
    import weakref

    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    # The missing local chunk is only discovered during the fetch.
    volume = tmp_path / "volume.zarr"
    level = volume / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps(dict(dtype="|u1", shape=[32, 64, 64], chunks=[32, 64, 64])))
    out = tmp_path / "out"
    plan, render = R.plan_chunks, R.render_layers
    refs = []

    class Keys(list):
        pass

    def tracked_plan(pts, nrm, offs, store):
        keys = Keys(plan(pts, nrm, offs, store))
        refs.extend((weakref.ref(keys), weakref.ref(store)))
        return keys

    def checked_render(*args, **kwargs):
        assert refs and all(ref() is None for ref in refs)
        return render(*args, **kwargs)

    monkeypatch.setattr(R, "plan_chunks", tracked_plan)
    monkeypatch.setattr(R, "render_layers", checked_render)
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"), "--out", str(out),
        "--normal-sign", "keep", "--voxel-um", "8", "--procs", "1", "--layers", "1", "--no-coarse-check",
    ]) == 0
    surface = json.loads((out / "surface.json").read_text())
    assert surface["chunks"] == 1
    assert surface["absent_chunks"] == 1


def test_render_uses_configured_fetch_workers_for_sampling(tmp_path, monkeypatch):
    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=4, cols=4, step=2)
    volume = make_volume(tmp_path, shape=(32, 64, 64))
    out = tmp_path / "out"
    worker_counts = []
    store_type = R.ChunkStore

    class RecordingStore(store_type):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            worker_counts.append(self.workers)

    monkeypatch.setattr(R, "ChunkStore", RecordingStore)
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(tmp_path / "cache"), "--out", str(out),
        "--normal-sign", "keep", "--voxel-um", "8", "--procs", "1", "--fetch-workers", "1",
        "--layers", "1", "--no-coarse-check",
    ]) == 0
    assert (out / "layers.zarr").is_dir()
    assert worker_counts == [1, 1]


@pytest.mark.parametrize("fill", [-1, 256, 1.5, "7", True, [7], "NaN", "Infinity"])
def test_ct_rejects_invalid_fill_before_claiming_cache(tmp_path, fill):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], "fill_value": fill,
    }))
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="invalid CT fill_value"):
        R.ChunkStore(str(level.parent), cache)
    assert not cache.exists()


@pytest.mark.parametrize("fill, expected", [(None, 0), (0, 0), (255, 255), (7.0, 7)])
def test_ct_preserves_sparse_fill_and_export_metadata(tmp_path, fill, expected):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    zarray = level / ".zarray"
    zarray.write_text(json.dumps({
        "zarr_format": 2, "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], "fill_value": fill,
    }))
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(level.parent), cache)
    store.ensure([(0, 0, 0)])
    np.testing.assert_array_equal(store.read_box(0, 1, 0, 1, -1, 2), [[[0, expected, 0]]])
    dest = tmp_path / "export.zarr"
    R.export_level(str(level.parent), cache, dest)
    assert (dest / "0" / ".zarray").read_bytes() == zarray.read_bytes()


@pytest.mark.parametrize("sep", ["", "-", None, 1])
def test_ct_rejects_invalid_chunk_key_separator(tmp_path, sep):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], "dimension_separator": sep,
    }))
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="invalid CT dimension_separator"):
        R.ChunkStore(str(level.parent), cache)
    assert not cache.exists()


@pytest.mark.parametrize("sep, entry", [
    (".", "0.0.0"), ("/", "0/0/0"), ("/", "0/0"), ("/", "0"), ("/", "."),
])
def test_ct_broken_source_is_retryable(tmp_path, sep, entry):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], "dimension_separator": sep,
    }))
    store = R.ChunkStore(str(level.parent), tmp_path / "cache")
    key = (0, 0, 0)
    chunk = level / store.key(key)
    chunk.parent.mkdir(parents=True, exist_ok=True)
    chunk.write_bytes(b"\x2a")
    source = level / entry
    saved = tmp_path / "saved"
    source.rename(saved)
    target = tmp_path / "target"
    source.symlink_to(target, target_is_directory=saved.is_dir())

    with pytest.raises(FileNotFoundError):
        store.ensure([key])
    assert not store.absent and not store.absent_file.exists()
    assert not store.path(key).exists()
    saved.rename(target)
    assert store.ensure([key]) == 1
    assert store.chunk(key).item() == 42


@pytest.mark.parametrize("entry", ["0/0/0", "0/0", "0"])
def test_ct_broken_cache_link_does_not_become_fill(tmp_path, entry):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], "fill_value": 7,
    }))
    (level / "0.0.0").write_bytes(b"*")
    store = R.ChunkStore(str(level.parent), tmp_path / "cache")
    key = (0, 0, 0)
    store.ensure([key])
    link = store.cache / entry
    target = link.rename(tmp_path / "target")
    link.symlink_to(target, target_is_directory=target.is_dir())
    assert store.ensure([key]) == 0
    saved = target.rename(tmp_path / "offline")

    with pytest.raises(FileNotFoundError):
        store.read_box(0, 1, 0, 1, 0, 1)
    store.absent.add(store.key(key))
    with pytest.raises(FileNotFoundError):
        store.still_absent(key)

    saved.rename(target)
    assert not store.still_absent(key)
    assert store.read_box(0, 1, 0, 1, 0, 1).item() == 42
    link.unlink()
    assert store.still_absent(key)
    assert store.read_box(0, 1, 0, 1, 0, 1).item() == 7


def test_ct_sparse_chunk_under_working_link(tmp_path):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], "dimension_separator": "/", "fill_value": 7,
    }))
    target = tmp_path / "target"
    target.mkdir()
    (level / "0").symlink_to(target, target_is_directory=True)
    store = R.ChunkStore(str(level.parent), tmp_path / "cache")
    assert store.ensure([(0, 0, 0)]) == 1
    assert store.absent == {"0/0/0"}
    assert store.read_box(0, 1, 0, 1, 0, 1).item() == 7


@pytest.mark.parametrize("sep, key", [(None, "0.0.0"), (".", "0.0.0"), ("/", "0/0/0")])
def test_ct_chunk_key_separator_round_trip(tmp_path, sep, key):
    level = tmp_path / "volume.zarr" / "0"
    chunk = level / key
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"\x2a")
    meta = {"zarr_format": 2, "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1]}
    if sep is not None:
        meta["dimension_separator"] = sep
    (level / ".zarray").write_text(json.dumps(meta))
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(level.parent), cache)
    store.ensure([(0, 0, 0)])
    assert store.read_box(0, 1, 0, 1, 0, 1).item() == 42
    dest = tmp_path / "export.zarr"
    R.export_level(str(level.parent), cache, dest)
    assert (dest / "0" / key).read_bytes() == b"\x2a"


@pytest.mark.parametrize("version", [3, None, "2", 2.0, True])
def test_ct_rejects_invalid_zarr_version_before_claiming_cache(tmp_path, version):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": version, "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1],
    }))
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    with pytest.raises(ValueError, match="invalid CT zarr_format"):
        R.export_level(str(level.parent), cache, dest)
    assert not cache.exists()
    assert not dest.exists()


@pytest.mark.parametrize("field, value", [
    ("compressor", False),
    ("compressor", 0),
    ("compressor", ""),
    ("compressor", []),
    ("compressor", {}),
    ("compressor", {"id": 7}),
    ("filters", False),
    ("filters", {}),
    ("filters", {"id": "delta"}),
    ("filters", [None]),
    ("filters", [{}]),
    ("filters", [{"id": ""}]),
])
def test_ct_export_rejects_malformed_codecs_before_claiming_cache(tmp_path, field, value):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], field: value,
    }))
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    with pytest.raises(ValueError, match=f"invalid CT {field}"):
        R.export_level(str(level.parent), cache, dest)
    assert not cache.exists()
    assert not dest.exists()


def test_ct_rejects_non_object_array_metadata(tmp_path):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text("[]")
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="CT .zarray metadata must be a JSON object"):
        R.ChunkStore(str(level.parent), cache)
    assert not cache.exists()


@pytest.mark.parametrize("version_metadata", [{}, {"zarr_format": 2}])
def test_ct_export_preserves_zarr_version_metadata(tmp_path, version_metadata):
    level = tmp_path / "volume.zarr" / "0"
    level.mkdir(parents=True)
    zarray = level / ".zarray"
    zarray.write_text(json.dumps({
        "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], **version_metadata,
    }))
    (level / "0.0.0").write_bytes(b"\x2a")
    cache = tmp_path / "cache"
    R.ChunkStore(str(level.parent), cache).ensure([(0, 0, 0)])
    dest = tmp_path / "export.zarr"
    R.export_level(str(level.parent), cache, dest)
    assert json.loads((dest / ".zgroup").read_text()) == {"zarr_format": 2}
    assert (dest / "0" / ".zarray").read_bytes() == zarray.read_bytes()
    store = R.ChunkStore(str(dest), tmp_path / "export-cache")
    store.ensure([(0, 0, 0)])
    assert store.read_box(0, 1, 0, 1, 0, 1).item() == 42


@pytest.mark.parametrize("group", [{"zarr_format": 3}, [], {}, {"zarr_format": 2.0}])
def test_ct_export_rejects_invalid_source_group(tmp_path, group):
    volume = tmp_path / "volume.zarr"
    level = volume / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1],
    }))
    source_group = volume / ".zgroup"
    source_group.write_text(json.dumps(group))
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    with pytest.raises(ValueError, match="invalid CT .zgroup"):
        R.export_level(str(volume), cache, dest)
    assert not dest.exists()

    source_group.write_text('{ "zarr_format": 2 }\n')
    R.export_level(str(volume), cache, dest)
    assert (dest / ".zgroup").read_bytes() == source_group.read_bytes()


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_ct_export_rejects_nonstandard_array_json_before_cache_claim(tmp_path, constant):
    volume = tmp_path / "volume.zarr"
    level = volume / "0"
    level.mkdir(parents=True)
    metadata = level / ".zarray"
    metadata.write_text(
        '{"zarr_format": 2, "dtype": "|u1", "shape": [1, 1, 1], "chunks": [1, 1, 1], '
        f'"extra": {constant}' + "}"
    )
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"

    with pytest.raises(ValueError, match=r"invalid CT .*0/\.zarray metadata"):
        R.ChunkStore(str(volume), cache)
    with pytest.raises(ValueError, match=r"invalid CT .*0/\.zarray metadata"):
        R.export_level(str(volume), cache, dest)

    assert not cache.exists()
    assert not dest.exists()
    metadata.write_bytes(metadata.read_bytes().replace(constant.encode(), b'"NaN"'))
    R.export_level(str(volume), cache, dest)
    assert (dest / "0" / ".zarray").read_bytes() == metadata.read_bytes()


@pytest.mark.parametrize("operation", ["plan", "render"])
def test_check_finite_coordinates_one_tile_at_a_time(monkeypatch, operation):
    points = np.zeros((13, 17, 3), np.float32)
    normals = np.full_like(points, np.nan)
    isfinite = np.isfinite

    def bounded(values):
        assert values.size <= 4 * 4 * 3
        return isfinite(values)

    monkeypatch.setattr(np, "isfinite", bounded)
    if operation == "plan":
        from types import SimpleNamespace

        store = SimpleNamespace(chunks=(8, 8, 8), shape=(8, 8, 8))
        assert R.plan_chunks(points, normals, np.array([0.]), store, tile=4) == []
    else:
        # With no valid pixels there should be no CT access or workers.
        layers = R.render_layers(points, normals, 3, (), tile=4, procs=2, flip=True)
        assert layers.shape == (3, 13, 17)
        assert not layers.any()


def test_reject_mismatched_render_grids_before_reading_ct():
    points = np.zeros((3, 3, 3), np.float32)
    with pytest.raises(ValueError, match="same grid shape"):
        R.render_layers(points, points[:1], 1, (), tile=1, procs=1)


def test_skip_invalid_normals_before_layer_arithmetic(tmp_path):
    volume = make_volume(tmp_path, shape=(8, 8, 8))
    args = (str(volume), tmp_path / "cache", 1)
    R.ChunkStore(*args).ensure([(0, 0, 0)])
    points = np.array([[[3., 3., 3.], [4., 4., 4.]]])
    normals = np.array([[[0., 0., 1.], [np.inf, 0., 0.]]])
    with np.errstate(invalid="raise"):
        layers = R.render_layers(points, normals, 3, args, procs=1, flip=True)
    np.testing.assert_array_equal(layers[:, 0], [[4, 0], [3, 0], [2, 0]])


@pytest.mark.parametrize("operation", ["plan", "render"])
def test_reject_broadcasting_a_single_normal_component(tmp_path, operation):
    volume = make_volume(tmp_path, shape=(8, 8, 8))
    args = (str(volume), tmp_path / "cache", 1)
    store = R.ChunkStore(*args)
    store.ensure([(0, 0, 0)])
    points = np.full((1, 2, 3), 3.0)
    normals = np.ones((1, 2, 1))
    with pytest.raises(ValueError, match="XYZ"):
        if operation == "plan":
            R.plan_chunks(points, normals, np.array([-1., 1.]), store)
        else:
            R.render_layers(points, normals, 3, args, procs=1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_render_fractional_offsets_in_zyx_order(tmp_path, dtype):
    from scipy import ndimage

    volume = np.random.default_rng(7).integers(0, 256, size=(17, 18, 19), dtype=np.uint8)
    path = iox.write_zarr_layers(tmp_path / "volume.zarr", volume)
    args = (str(path), tmp_path / "cache", 1)
    R.ChunkStore(*args).ensure([(0, 0, 0)])
    points = np.array([[[8.1, 5.2, 7.3], [np.nan] * 3, [7.4, 8.3, 9.2]]], dtype)
    normals = np.array([[[0.6, 0., 0.8], [0.] * 3, [0., -0.8, 0.6]]], dtype)
    layers = R.render_layers(points, normals, 4, args, step=0.75, flip=True, procs=1)

    expected = np.zeros((4, 1, 3), np.uint8)
    for i, offset in enumerate((np.arange(4) - 1.5) * 0.75):
        xyz = points[0, ::2] - offset * normals[0, ::2]
        expected[i, 0, ::2] = ndimage.map_coordinates(volume, xyz.T[::-1], order=1)
    np.testing.assert_array_equal(layers, expected)


@pytest.mark.parametrize("every", [1, 4])
@pytest.mark.parametrize("shape", [(65, 512), (1, 33280)])
def test_outward_fraction_counts_across_strips(monkeypatch, every, shape):
    # Three votes past the first 32768 samples. A mean of strip fractions would be wrong.
    points = np.broadcast_to([1., 0., 0.], (shape[0] * every, shape[1] * every, 3))
    normals = np.zeros_like(points, dtype=np.float32)
    sampled = normals[::every, ::every]
    sampled[..., 0].flat[:32768] = 1
    sampled[..., 0].flat[32768:32771] = -1
    sampled[..., 1].flat[32771] = 1  # tangent
    sampled[..., 0].flat[32772] = np.nan
    axis = (np.zeros(1),) * 3
    interp = np.interp

    def bounded(z, *args):
        assert len(z) <= 32768
        return interp(z, *args)

    monkeypatch.setattr(np, "interp", bounded)
    assert R.outward_fraction(points, normals, axis, every) == (32768 / 32771, 32771)


def test_outward_fraction_rejects_an_extra_row_of_normals():
    axis = (np.zeros(1),) * 3
    with pytest.raises(ValueError, match="same grid shape"):
        R.outward_fraction(np.ones((1, 2, 3)), np.ones((2, 2, 3)), axis, every=1)


@pytest.mark.parametrize("sign", ["auto", "flip"])
def test_plan_only_bounds_interpolation_and_matches_full_grid(tmp_path, monkeypatch, capsys, sign):
    import tifffile

    from inksweep.cli import main

    mesh = make_mesh(tmp_path, rows=14, cols=28)
    # Normals point along -x. The axis crosses the plane partway along z.
    x, z = (tifffile.imread(mesh / f"{coord}.tif") for coord in ("x", "z"))
    tifffile.imwrite(mesh / "x.tif", z)
    tifffile.imwrite(mesh / "z.tif", x)
    axis = tmp_path / "axis.json"
    axis.write_text(json.dumps({"control_points": [{"x": 0, "y": 0, "z": 0}, {"x": 48, "y": 0, "z": 560}]}))
    volume = tmp_path / "ct"
    (volume / "0").mkdir(parents=True)
    (volume / "0/.zarray").write_text(json.dumps({"shape": [640] * 3, "chunks": [32] * 3, "dtype": "|u1"}))
    store = R.ChunkStore(str(volume), tmp_path / "cache")
    p, _, meta = R.load_tifxyz(mesh)
    scale = meta["scale"][0]
    h, w = R.render_shape(p, scale)
    points, normals = R.surface_at_pixels(p, R.vertex_normals(p), np.arange(h), np.arange(w), scale)
    expected = R.plan_chunks(points, normals, np.array([-1.5, 1.5]), store)
    share, _ = R.outward_fraction(points, normals, R.load_umbilicus(axis))
    assert 0 < share < 0.5

    sample = R.surface_at_pixels
    path = R.ChunkStore.path
    seen = []

    def bounded(p, n, rows, cols, *args):
        assert len(rows) * len(cols) <= 128 * 128
        return sample(p, n, rows, cols, *args)

    def record(self, key):
        seen.append(key)
        return path(self, key)

    monkeypatch.setattr(R, "surface_at_pixels", bounded)
    monkeypatch.setattr(R.ChunkStore, "path", record)
    options = ["--umbilicus", str(axis), "--force"] if sign == "auto" else []
    assert main([
        "render", str(mesh), "--volume", str(volume), "--cache", str(store.cache),
        "--out", str(tmp_path / "out"), "--voxel-um", "8", "--layers", "4",
        "--normal-sign", sign, "--plan-only", *options,
    ]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert seen == expected
    assert plan["outward_share"] == (share if sign == "auto" else None)
    assert plan["flip_normals"] is True


def test_finite_z_range_bounds_masks_across_wide_rows(monkeypatch):
    z = np.full((4, 65539, 3), np.nan, np.float32)[..., 2]
    z.flat[65535], z.flat[65536] = 12.5, 43.0
    z[-1, :2] = [-np.inf, np.inf]
    isfinite = np.isfinite

    def bounded(block):
        assert block.size <= 65536
        return isfinite(block)

    monkeypatch.setattr(np, "isfinite", bounded)
    assert R._finite_z_range(z) == [12.5, 43.0]
    assert R._finite_z_range(z[::-1, ::-1]) == [12.5, 43.0]
    assert R._finite_z_range(z[1:]) is None
    assert R._finite_z_range(z[:0]) is None


def test_render_samples_deep_tiles_in_batches(tmp_path, monkeypatch):
    from scipy import ndimage

    volume = make_volume(tmp_path, shape=(64, 8, 8))
    args = (str(volume), tmp_path / "cache", 1)
    R.ChunkStore(*args).ensure([(0, 0, 0)])
    points = np.full((64, 64, 3), [3., 3., 32.], np.float32)
    points[0, 0] = np.nan
    normals = np.broadcast_to([0., 0., 1.], points.shape)
    sample = ndimage.map_coordinates

    def bounded_sample(vol, coords, **kwargs):
        assert coords.size <= 3 * 32768
        return sample(vol, coords, **kwargs)

    monkeypatch.setattr(ndimage, "map_coordinates", bounded_sample)
    layers = R.render_layers(points, normals, 35, args, procs=1, flip=True)
    expected = np.broadcast_to(np.arange(49, 14, -1)[:, None, None], (35, 64, 64)).copy()
    expected[:, 0, 0] = 0
    np.testing.assert_array_equal(layers, expected)


@pytest.mark.parametrize("remote", [False, True])
def test_raw_ct_fetch_stops_at_first_extra_byte(tmp_path, monkeypatch, remote):
    from io import BytesIO
    from pathlib import Path

    class Source(BytesIO):
        def close(self):
            reads.append(self.tell())
            super().close()

    reads = []
    meta = json.dumps(dict(dtype="|u1", shape=[2] * 3, chunks=[2] * 3)).encode()
    if remote:
        def open_url(req, timeout):
            return BytesIO(meta) if req.full_url.endswith(".zarray") else Source(bytes(4096))

        monkeypatch.setattr(R.urllib.request, "urlopen", open_url)
        volume = "https://example.invalid/ct"
    else:
        volume = tmp_path / "ct"
        (volume / "0").mkdir(parents=True)
        (volume / "0/.zarray").write_bytes(meta)
        original = Path.open

        def open_file(path, *args, **kwargs):
            return Source(bytes(4096)) if path == volume / "0/0.0.0" else original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_file)

    store = R.ChunkStore(str(volume), tmp_path / "cache")
    key = (0, 0, 0)
    with pytest.raises(RuntimeError, match="expected 8"):
        store.ensure([key])
    assert reads == [9]
    assert not store.path(key).exists() and not store.absent and store.fetched_bytes == 0


def test_raw_ct_fetch_across_read_boundaries(tmp_path, monkeypatch):
    from io import BytesIO

    size = 1024 * 1024 + 7
    meta = json.dumps(dict(dtype="|u1", shape=[1, 1, size], chunks=[1, 1, size])).encode()
    payload = bytes(size - 7) + b"lastfew"
    responses = iter([BytesIO(meta), BytesIO(payload + b"!"), BytesIO(payload)])
    monkeypatch.setattr(R.urllib.request, "urlopen", lambda req, timeout: next(responses))
    store = R.ChunkStore("https://example.invalid/ct", tmp_path)
    key = (0, 0, 0)
    with pytest.raises(RuntimeError, match=f"at least {size + 1} bytes, expected {size}"):
        store.ensure([key])
    assert not store.path(key).exists()
    store.ensure([key])
    assert store.path(key).read_bytes() == payload
    assert store.fetched_bytes == size


def test_raw_ct_fetch_retries_truncated_http_body(tmp_path, monkeypatch):
    from http.client import HTTPResponse
    from io import BytesIO
    from unittest.mock import Mock

    # Exactly eight bytes arrived, but the response promised nine.
    socket = Mock()
    socket.makefile.return_value = BytesIO(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nabcdefgh")
    truncated = HTTPResponse(socket)
    truncated.begin()
    meta = json.dumps(dict(dtype="|u1", shape=[2] * 3, chunks=[2] * 3)).encode()
    responses = iter([BytesIO(meta), truncated, BytesIO(b"12345678")])
    monkeypatch.setattr(R.urllib.request, "urlopen", lambda req, timeout: next(responses))
    sleep = Mock()
    monkeypatch.setattr(R.time, "sleep", sleep)
    store = R.ChunkStore("https://example.invalid/ct", tmp_path)
    key = (0, 0, 0)
    store.ensure([key])
    sleep.assert_called_once_with(2)
    assert store.path(key).read_bytes() == b"12345678"
    assert store.fetched_bytes == 8


@pytest.mark.parametrize("size", [0, 7, 9])
def test_cached_chunk_size_before_decode(tmp_path, monkeypatch, size):
    volume = tmp_path / "ct"
    (volume / "0").mkdir(parents=True)
    (volume / "0/.zarray").write_text(json.dumps(dict(
        dtype="|u1", shape=[2] * 3, chunks=[2] * 3, filters=[dict(id="delta", dtype="|u1")],
    )))
    store = R.ChunkStore(str(volume), tmp_path / "cache")
    key = (0, 0, 0)
    path = store.path(key)
    path.parent.mkdir(parents=True)
    path.write_bytes(bytes(size))

    def unexpected(*args, **kwargs):
        pytest.fail("read or decoded a wrong-sized cache entry")

    monkeypatch.setattr(np, "fromfile", unexpected)
    monkeypatch.setattr(np, "cumsum", unexpected)
    with pytest.raises(ValueError, match=f"{size} bytes, expected 8") as exc:
        store.chunk(key)
    assert str(path) in str(exc.value)


def test_read_box_releases_chunks_before_loading_the_next(tmp_path, monkeypatch):
    import weakref

    data = np.arange(12, dtype=np.uint8).reshape(1, 2, 6)
    volume = iox.write_zarr_layers(tmp_path / "ct.zarr", data, chunks=(2, 2))
    store = R.ChunkStore(str(volume), tmp_path / "cache", workers=1)
    store.ensure([(0, 0, x) for x in range(3)])
    load = store.chunk
    refs = []

    def tracked_chunk(key):
        assert not refs or refs[-1]() is None
        chunk = load(key)
        refs.append(weakref.ref(chunk))
        return chunk

    monkeypatch.setattr(store, "chunk", tracked_chunk)
    np.testing.assert_array_equal(store.read_box(0, 1, 0, 2, 1, 5), data[:, :, 1:5])
    assert len(refs) == 3


def test_fetch_queue_stays_bounded(tmp_path, monkeypatch):
    submitted = []

    class TrackingPool(ThreadPoolExecutor):
        def submit(self, fn, key):
            submitted.append(key)
            return super().submit(fn, key)

    def fail(key):
        raise OSError("fetch failed")

    monkeypatch.setattr(R, "ThreadPoolExecutor", TrackingPool)
    store = R.ChunkStore(str(make_volume(tmp_path, (2, 2, 2))), tmp_path / "cache", workers=2)
    keys = [(0, 0, x) for x in range(64)]
    monkeypatch.setattr(store, "_fetch", fail)
    with pytest.raises(OSError, match="fetch failed"):
        store.ensure(keys)
    assert len(submitted) <= 2 * store.workers

    fetched = []
    monkeypatch.setattr(store, "_fetch", fetched.append)
    assert store.ensure(keys) == len(keys)
    assert sorted(fetched) == keys


def test_fetch_window_does_not_wrap_numpy_worker_count(tmp_path, monkeypatch):
    volume = make_volume(tmp_path, (2, 2, 2))
    store = R.ChunkStore(str(volume), tmp_path / "cache", workers=np.uint8(128))
    fetched = []
    monkeypatch.setattr(store, "_fetch", fetched.append)
    assert store.ensure([(0, 0, 0)]) == 1
    assert fetched == [(0, 0, 0)]
