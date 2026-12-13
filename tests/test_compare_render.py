"""``inksweep compare-render`` (layer-by-layer comparison of two renders) and ``inksweep export-ct`` (a local OME-Zarr
copy of the CT chunks a render cached), on synthetic volumes."""
import json
import os
from urllib.error import HTTPError

import numpy as np
import pytest

from inksweep import compare as C
from inksweep import io as iox
from inksweep import render as R


def render(n=6, h=40, w=50, seed=0):
    vol = np.random.default_rng(seed).integers(1, 256, size=(n, h, w), dtype=np.uint8)
    vol[:, :, :6] = 0                                       # off the mesh: no data in any layer
    return vol


def write(tmp_path, name, vol):
    return iox.write_zarr_layers(tmp_path / f"{name}.zarr", vol)


# ---------------------------------------------------------------- compare-render
def test_identical_renders(tmp_path):
    vol = render()
    rep = C.compare_renders(write(tmp_path, "a", vol), write(tmp_path, "b", vol), names=("vc3d", "inksweep"))
    s = rep["summary"]
    assert s["min_r"] == pytest.approx(1.0, abs=1e-12) and s["max_abs_diff"] == 0 and s["frac_equal"] == 1.0
    assert s["voxels"] == 6 * 40 * 44 and s["depths"] == [-3, 2]
    assert rep["valid"]["any"] == dict(both=40 * 44, only_a=0, only_b=0, neither=40 * 6, agreement=1.0)
    assert all(L["valid_agreement"] == 1.0 and L["valid_iou"] == 1.0 for L in rep["layers"])
    assert s["d+1"]["layer_a"] == 4 and s["d+1"]["layer_b"] == 4
    text = C.render_table(rep)
    assert "| +1 * | 4 | 4 | 1.000000 | 0 |" in text and "100.00 % of 10560 voxels equal" in text


def test_differences_and_valid_masks(tmp_path):
    vol = render(seed=1)
    other = vol.copy()
    bump = (np.random.default_rng(2).random(vol.shape) < 0.1) & (vol > 0) & (vol < 255)
    other[bump] += 1                                       # one grey level on 10 % of the voxels
    other[:, :5, :] = 0                                    # five rows the other renderer leaves empty
    rep = C.compare_renders(write(tmp_path, "a", vol), write(tmp_path, "b", other))
    s = rep["summary"]
    assert s["max_abs_diff"] == 1 and s["frac_within_1"] == 1.0 and 0.85 < s["frac_equal"] < 0.95
    assert 0.999 < s["min_r"] < 1.0
    v = rep["valid"]["any"]
    assert v["only_a"] == 5 * 44 and v["only_b"] == 0 and v["both"] == 35 * 44
    assert s["voxels"] == 6 * 35 * 44                      # statistics only where both renders have data
    assert s["min_valid_agreement"] == pytest.approx(1 - 5 * 44 / (40 * 50))


def test_layers_match_by_depth_and_crop(tmp_path):
    vol = render(n=10, seed=3)
    rep = C.compare_renders(write(tmp_path, "a", vol), write(tmp_path, "b", vol[2:8, :30, :45]))
    assert [L["depth"] for L in rep["layers"]] == [-3, -2, -1, 0, 1, 2]      # 10 // 2 = 5, 6 // 2 = 3
    assert all(L["layer_a"] == L["layer_b"] + 2 for L in rep["layers"])
    assert rep["compared_hw"] == [30, 45] and rep["summary"]["max_abs_diff"] == 0
    odd = C.compare_renders(write(tmp_path, "c", vol), write(tmp_path, "d", vol[2:9]))
    assert odd["note"] and "half a voxel" in odd["note"]


def test_shift_search_finds_a_one_pixel_offset(tmp_path):
    vol = render(seed=4)
    shifted = np.zeros_like(vol)
    shifted[:, :, 1:] = vol[:, :, :-1]                     # B's pixel (y, x + 1) holds A's pixel (y, x)
    rep = C.compare_renders(write(tmp_path, "a", vol), write(tmp_path, "b", shifted), max_shift=2)
    best = rep["shift_search"]["best"]
    assert (best["dy"], best["dx"]) == (0, 1) and best["pearson_r"] == pytest.approx(1.0)
    assert rep["shift_search"]["at_zero"]["pearson_r"] < 0.5
    assert "(dy, dx) = (+0, +1)" in C.render_table(rep)


def test_pearson_from_sums_matches_numpy():
    rng = np.random.default_rng(5)
    a = rng.integers(0, 256, 5000).astype(np.int64)
    b = np.clip(a + rng.integers(-3, 4, 5000), 0, 255)
    r = C.pearson_from_sums(a.size, int(a.sum()), int(b.sum()), int((a * a).sum()), int((b * b).sum()),
                            int((a * b).sum()), int((a == b).sum()))
    assert r == pytest.approx(np.corrcoef(a, b)[0, 1], abs=1e-12)
    assert C.pearson_from_sums(3, 6, 6, 12, 12, 12, 3) == 1.0                # constant and identical
    assert np.isnan(C.pearson_from_sums(0, 0, 0, 0, 0, 0, 0))


def test_report_files(tmp_path):
    vol = render()
    rep = C.compare_renders(write(tmp_path, "a", vol), write(tmp_path, "b", vol))
    C.save_render_report(rep, tmp_path / "out" / "cmp.json")
    assert json.loads((tmp_path / "out" / "cmp.json").read_text())["summary"]["max_abs_diff"] == 0
    assert (tmp_path / "out" / "cmp.md").read_text().startswith("A = a:")


# ---------------------------------------------------------------- export-ct
def raw_volume(tmp_path, vol, chunks=(4, 8, 8)):
    """A level-0 OME-Zarr v2 volume without compression, written by hand (the open-data volumes' layout)."""
    root = tmp_path / "bucket.zarr"
    (root / "0").mkdir(parents=True)
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (root / ".zattrs").write_text(json.dumps({"multiscales": [{"version": "0.4", "datasets": [{"path": "0"},
                                                                                             {"path": "1"}]}]}))
    meta = dict(zarr_format=2, shape=list(vol.shape), chunks=list(chunks), dtype="|u1", compressor=None, fill_value=0,
                order="C", filters=None, dimension_separator="/")
    (root / "0" / ".zarray").write_text(json.dumps(meta))
    grid = [-(-s // c) for s, c in zip(vol.shape, chunks)]
    for a in range(grid[0]):
        for b in range(grid[1]):
            for c in range(grid[2]):
                blk = np.zeros(chunks, np.uint8)
                src = vol[a * chunks[0]:(a + 1) * chunks[0], b * chunks[1]:(b + 1) * chunks[1],
                          c * chunks[2]:(c + 1) * chunks[2]]
                blk[:src.shape[0], :src.shape[1], :src.shape[2]] = src
                p = root / "0" / str(a) / str(b) / str(c)
                p.parent.mkdir(parents=True, exist_ok=True)
                blk.tofile(p)
    return root


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("delta_types", [(), ("uint8",), ("int8", "uint8")])
def test_render_chunk_order_and_export_round_trip(tmp_path, order, compressed, delta_types):
    from numcodecs import Delta, GZip

    vol = (np.arange(18, dtype=np.uint8) * 29).reshape(2, 3, 3)
    chunks = (2, 3, 2)
    src = raw_volume(tmp_path, vol, chunks)
    codec = GZip() if compressed else None
    filters = [Delta(dtype="uint8", astype=dtype) for dtype in delta_types]
    metadata = src / "0" / ".zarray"
    meta = json.loads(metadata.read_text())
    meta.update(order=order, compressor=codec.get_config() if codec else None)
    if filters:
        meta["filters"] = [filt.get_config() for filt in filters]
    metadata.write_text(json.dumps(meta))
    keys = [(0, 0, 0), (0, 0, 1)]
    for key in keys:
        path = src / "0" / "/".join(map(str, key))
        raw = np.frombuffer(path.read_bytes(), np.uint8).reshape(chunks).tobytes(order=order)
        for filt in filters:
            raw = filt.encode(raw).tobytes()
        path.write_bytes(codec.encode(raw) if codec else raw)

    cache = tmp_path / "cache"
    store = R.ChunkStore(str(src), cache)
    store.ensure(keys)
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    assert np.array_equal(iox.open_surface(dest).read(), vol)
    assert np.array_equal(store.read_box(0, 2, 0, 3, 0, 3), vol)


@pytest.mark.parametrize("filt", [
    {"id": "unknown"},
    {"id": "delta", "dtype": "|u1", "astype": "<u2"},
])
def test_render_rejects_unsupported_chunk_filters(tmp_path, filt):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8), chunks=(2, 2, 2))
    metadata = src / "0" / ".zarray"
    meta = json.loads(metadata.read_text())
    meta["filters"] = [filt]
    metadata.write_text(json.dumps(meta))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    store.ensure([(0, 0, 0)])
    with pytest.raises(ValueError, match="unsupported CT render filter"):
        store.chunk((0, 0, 0))


def test_sparse_ct_fill_and_padding(tmp_path):
    vol = np.full((2, 2, 3), 29, dtype=np.uint8)
    src = raw_volume(tmp_path, vol, chunks=(2, 2, 2))
    metadata = src / "0" / ".zarray"
    meta = json.loads(metadata.read_text())
    meta["fill_value"] = 71
    metadata.write_text(json.dumps(meta))
    missing = src / "0" / "0" / "0" / "0"
    missing.unlink()
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(src), cache)
    store.ensure([(0, 0, 0), (0, 0, 1)])

    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    expected = np.pad(iox.open_surface(dest).read(), ((1, 1), (1, 1), (1, 1)))
    np.testing.assert_array_equal(store.read_box(-1, 3, -1, 3, -1, 4), expected)
    assert not store.read_box(0, 2, 0, 2, 3, 4).any()
    assert not store.read_box(1, 1, 0, 2, 0, 3).size

    pts = np.array([[[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]]])
    rendered = R.render_layers(pts, np.zeros_like(pts), 1, (str(src), cache), procs=1)
    np.testing.assert_array_equal(rendered[0, 0], expected[1, 1])


def test_coarse_check_recovered_chunk(tmp_path):
    src = raw_volume(tmp_path, np.zeros((2, 2, 4), dtype=np.uint8), chunks=(2, 2, 2))
    coarse = src / "1"
    (coarse / "0" / "0").mkdir(parents=True)
    meta = json.loads((src / "0" / ".zarray").read_text())
    meta.update(shape=[1, 1, 2], chunks=[1, 1, 2])
    (coarse / ".zarray").write_text(json.dumps(meta))
    (coarse / "0" / "0" / "0").write_bytes(bytes([20, 30]))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    keys = [(0, 0, 0), (0, 0, 1)]
    store.absent.update(map(store.key, keys))
    restored = store.path(keys[0])
    iox.write_bytes(restored, bytes(8))
    assert R.check_absent_against_coarse(store, iter(keys), level=1) == ["0/0/1"]
    restored.write_bytes(bytes(7))
    with pytest.raises(ValueError, match="cached CT chunk has 7 bytes, expected 8"):
        R.check_absent_against_coarse(store, keys, level=1)
    restored.unlink()
    assert R.check_absent_against_coarse(store, keys, level=1) == ["0/0/0", "0/0/1"]


def test_coarse_check_batches_missing_keys(tmp_path):
    src = raw_volume(tmp_path, np.zeros((2, 2, 6), dtype=np.uint8), chunks=(2, 2, 2))
    coarse = src / "1"
    (coarse / "0" / "0").mkdir(parents=True)
    meta = json.loads((src / "0" / ".zarray").read_text())
    meta.update(shape=[1, 1, 3], chunks=[1, 1, 3], fill_value=71)
    (coarse / ".zarray").write_text(json.dumps(meta))
    (coarse / "0" / "0" / "0").write_bytes(bytes([71, 0, 29]))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    empty, first, second = [(0, 0, x) for x in range(3)]
    store.absent.update(map(store.key, [empty, first, second]))

    def keys():
        for _ in range(1023):
            yield empty
        yield first
        # Check the first batch before consuming the rest of the plan.
        assert (store.cache / "level1" / "0" / "0" / "0").is_file()
        yield second
        yield first

    assert R.check_absent_against_coarse(store, keys(), level=1) == ["0/0/1", "0/0/2", "0/0/1"]


def test_coarse_check_reuses_one_chunk_at_a_time(tmp_path, monkeypatch):
    import weakref

    src = raw_volume(tmp_path, np.zeros((2, 2, 8), dtype=np.uint8), chunks=(2, 2, 2))
    coarse = src / "1"
    (coarse / "0" / "0").mkdir(parents=True)
    meta = json.loads((src / "0" / ".zarray").read_text())
    meta.update(shape=[1, 1, 4], chunks=[1, 1, 2], fill_value=71)
    (coarse / ".zarray").write_text(json.dumps(meta))
    (coarse / "0" / "0" / "0").write_bytes(bytes([71, 0]))
    (coarse / "0" / "0" / "1").write_bytes(bytes([29, 71]))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    keys = [(0, 0, x) for x in range(4)]
    store.absent.update(map(store.key, keys))
    load = R.ChunkStore.chunk
    refs = []

    def tracked_chunk(self, key):
        assert not refs or refs[-1]() is None
        chunk = load(self, key)
        refs.append(weakref.ref(chunk))
        return chunk

    monkeypatch.setattr(R.ChunkStore, "chunk", tracked_chunk)
    assert R.check_absent_against_coarse(store, keys, level=1) == ["0/0/1", "0/0/2"]
    assert len(refs) == 2
    assert refs[-1]() is None


def test_coarse_absence_check_uses_only_in_bounds_nonfill_voxels(tmp_path):
    src = raw_volume(tmp_path, np.zeros((4, 4, 8), dtype=np.uint8), chunks=(4, 4, 4))
    coarse = src / "1"
    coarse.mkdir()
    meta = json.loads((src / "0" / ".zarray").read_text())
    meta.update(shape=[2, 2, 3], chunks=[2, 2, 2], fill_value=71)
    (coarse / ".zarray").write_text(json.dumps(meta))
    cache = tmp_path / "cache"
    key = (0, 0, 1)
    (src / "0" / "0" / "0" / "1").unlink()
    store = R.ChunkStore(str(src), cache)
    store.ensure([key])
    assert R.check_absent_against_coarse(store, [key], level=1) == []

    block = coarse / "0" / "0" / "1"
    block.parent.mkdir(parents=True)
    data = np.full((2, 2, 2), 71, dtype=np.uint8)
    data[..., 1] = 29  # Stored padding beyond the coarse array edge.
    block.write_bytes(data.tobytes())
    assert R.check_absent_against_coarse(store, [key], level=1) == []
    data[0, 0, 0] = 0  # Zero is data when the fill value is 71.
    (cache / "level1" / "0" / "0" / "1").unlink()
    block.write_bytes(data.tobytes())
    assert R.check_absent_against_coarse(store, [key], level=1) == [store.key(key)]


@pytest.mark.parametrize(("width", "coarse_chunk"), [(8, 2), (3, 1)])
def test_coarse_absence_check_fetches_entire_footprint(tmp_path, width, coarse_chunk):
    src = raw_volume(tmp_path, np.zeros((4, 4, width), dtype=np.uint8), chunks=(4, 4, width))
    coarse = src / "1"
    coarse.mkdir()
    meta = json.loads((src / "0" / ".zarray").read_text())
    meta.update(shape=[2, 2, (width + 1) // 2], chunks=[2, 2, coarse_chunk])
    (coarse / ".zarray").write_text(json.dumps(meta))
    key = (0, 0, 0)
    (src / "0" / "0" / "0" / "0").unlink()
    block = coarse / "0" / "0" / "1"
    block.parent.mkdir(parents=True)
    block.write_bytes(bytes([29] * (4 * coarse_chunk)))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    store.ensure([key])
    assert R.check_absent_against_coarse(store, [key], level=1) == [store.key(key)]


def expected(vol, keys, chunks):
    want = np.zeros_like(vol)
    for c in keys:
        sl = tuple(slice(i * n, (i + 1) * n) for i, n in zip(c, chunks))
        want[sl] = vol[sl]
    return want


def test_export_uncompressed_links_the_cached_chunks(tmp_path):
    vol = np.random.default_rng(6).integers(1, 256, size=(8, 16, 24), dtype=np.uint8)
    src = raw_volume(tmp_path, vol)
    cache = tmp_path / "cache"
    keys = [(0, 0, 0), (1, 1, 2), (0, 1, 1)]
    R.ChunkStore(str(src), cache).ensure(keys)
    (cache / "level5").mkdir()                              # what the coarse-level check leaves behind: skipped
    out = R.export_level(str(src), cache, tmp_path / "local.zarr")
    assert out["chunks"] == 3 and out["linked"] == 3 and out["encoded"] == 0
    local = tmp_path / "local.zarr"
    got = iox.open_surface(local).read()
    assert np.array_equal(got, expected(vol, keys, (4, 8, 8)))
    assert os.stat(cache / "1" / "1" / "2").st_ino == os.stat(local / "0" / "1" / "1" / "2").st_ino
    attrs = json.loads((local / ".zattrs").read_text())
    assert [d["path"] for d in attrs["multiscales"][0]["datasets"]] == ["0"]
    assert json.loads((local / "0" / ".zarray").read_text()) == json.loads((src / "0" / ".zarray").read_text())
    kept = R.export_level(str(src), cache, tmp_path / "kept.zarr", copy=True, keep_attrs=True)
    kept_attrs = json.loads((tmp_path / "kept.zarr" / ".zattrs").read_text())
    assert kept["copied"] == 3 and len(kept_attrs["multiscales"][0]["datasets"]) == 2


def test_export_compressed_reencodes(tmp_path):
    vol = np.random.default_rng(7).integers(1, 256, size=(6, 20, 30), dtype=np.uint8)
    src = iox.write_zarr_layers(tmp_path / "c.zarr", vol)     # Blosc, one chunk for so small a volume
    cache = tmp_path / "cache"
    store = R.ChunkStore(str(src), cache)
    assert store.codec is not None
    store.ensure([(0, 0, 0)])
    out = R.export_level(str(src), cache, tmp_path / "local.zarr")
    assert out["encoded"] == 1
    assert np.array_equal(iox.open_surface(tmp_path / "local.zarr").read(), vol)


def test_export_refuses_another_volumes_cache(tmp_path):
    vol = np.random.default_rng(8).integers(1, 256, size=(8, 16, 24), dtype=np.uint8)
    src = raw_volume(tmp_path, vol)
    bad = tmp_path / "cache" / "0" / "0" / "0"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"\0" * 10)
    with pytest.raises(ValueError):
        R.export_level(str(src), tmp_path / "cache", tmp_path / "local.zarr")


@pytest.mark.parametrize("copy", [False, True])
def test_export_relative_cache_link_survives_detaching_cache(tmp_path, monkeypatch, copy):
    vol = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    src = raw_volume(tmp_path, vol, chunks=vol.shape)
    store = R.ChunkStore(str(src), tmp_path / "cache")
    key = (0, 0, 0)
    store.ensure([key])
    entry = store.path(key)
    payload = entry.rename(entry.with_name("payload"))
    entry.symlink_to(payload.name)
    dest = tmp_path / "export.zarr"
    link = os.link

    def link_file(source, target):
        # Some systems hard-link the symlink itself. Require the data file on all platforms.
        assert not os.path.islink(source)
        link(source, target)

    monkeypatch.setattr(os, "link", link_file)
    summary = R.export_level(str(src), store.cache, dest, copy=copy)
    exported = dest / "0" / store.key(key)
    assert not exported.is_symlink()
    assert os.path.samefile(exported, payload) == bool(summary["linked"])
    store.cache.rename(tmp_path / "detached")
    np.testing.assert_array_equal(iox.open_surface(dest).read(), vol)


@pytest.mark.parametrize("mode", ["copy", "fallback", "encoded", "link"])
def test_export_chunk_publication_preserves_previous_output(tmp_path, monkeypatch, mode):
    vol = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    if mode == "encoded":
        src = iox.write_zarr_layers(tmp_path / "compressed.zarr", vol)
    else:
        src = raw_volume(tmp_path, vol, chunks=vol.shape)
    store = R.ChunkStore(str(src), tmp_path / "cache")
    key = (0, 0, 0)
    store.ensure([key])
    dest = tmp_path / "export.zarr"
    target = dest / "0" / store.key(key)
    manifest = dest / "inksweep_export.json"
    kwargs = {"copy": mode == "copy"}
    R.export_level(str(src), store.cache, dest, **kwargs)
    previous = target.read_bytes()
    previous_manifest = manifest.read_bytes()
    previous_files = sorted(dest.rglob("*"))

    if mode in {"link", "fallback"}:
        # Force a replacement instead of reusing the unchanged cached hard link.
        iox.write_bytes(store.path(key), previous)

    replace = os.replace
    write_bytes = type(target).write_bytes

    def fail_copy(source, path):
        write_bytes(type(target)(path), b"partial")
        raise OSError("injected copy error")

    def fail_link(source, path):
        raise OSError("cross-device link")

    def fail_write(path, data):
        if path.parent.name == target.parent.name and data == previous:
            write_bytes(path, b"partial")
            raise OSError("injected write error")
        return write_bytes(path, data)

    def fail_replace(source, path):
        if path == target:
            assert os.path.samefile(source, store.path(key))
            raise OSError("injected replace error")
        return replace(source, path)

    with monkeypatch.context() as patch:
        if mode == "fallback":
            patch.setattr(R.os, "link", fail_link)
        if mode in {"copy", "fallback"}:
            patch.setattr(R.shutil, "copyfile", fail_copy)
        elif mode == "encoded":
            patch.setattr(type(target), "write_bytes", fail_write)
        else:
            patch.setattr(R.os, "replace", fail_replace)
        with pytest.raises(OSError, match="injected"):
            R.export_level(str(src), store.cache, dest, **kwargs)

    assert target.read_bytes() == previous
    assert manifest.read_bytes() == previous_manifest
    assert sorted(dest.rglob("*")) == previous_files
    with monkeypatch.context() as patch:
        if mode == "fallback":
            patch.setattr(R.os, "link", fail_link)
        summary = R.export_level(str(src), store.cache, dest, **kwargs)
    assert summary[{"copy": "copied", "fallback": "copied", "encoded": "encoded", "link": "linked"}[mode]] == 1
    assert os.path.samefile(target, store.path(key)) == (mode == "link")
    assert np.array_equal(iox.open_surface(dest).read(), vol)
    assert sorted(dest.rglob("*")) == previous_files


@pytest.mark.parametrize("key", [".zgroup", ".zattrs", "0/.zarray", "0/.zattrs"])
def test_export_metadata_write_failure_preserves_previous_file(tmp_path, monkeypatch, key):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    (src / "0" / ".zattrs").write_text('{"units": "voxels"}')
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    target = dest / key
    previous = target.read_bytes()
    manifest = dest / "inksweep_export.json"
    previous_manifest = manifest.read_bytes()
    updated = json.loads(previous)
    updated["updated"] = True
    (src / key).write_text(json.dumps(updated))
    write_bytes = type(target).write_bytes

    def fail_write(path, data):
        if json.loads(data) == updated:
            write_bytes(path, b"partial")
            raise OSError("injected metadata write error")
        return write_bytes(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(type(target), "write_bytes", fail_write)
        with pytest.raises(OSError, match="injected metadata write"):
            R.export_level(str(src), cache, dest)

    assert target.read_bytes() == previous
    assert manifest.read_bytes() == previous_manifest
    assert not list(dest.rglob("*.part*"))
    R.export_level(str(src), cache, dest)
    assert json.loads(target.read_bytes()) == updated


@pytest.mark.parametrize("existing", [False, True])
def test_export_validates_all_chunk_sizes_before_publication(tmp_path, existing):
    vol = np.arange(4, dtype=np.uint8).reshape(1, 1, 4)
    src = raw_volume(tmp_path, vol, chunks=(1, 1, 2))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    first, second = (0, 0, 0), (0, 0, 1)
    store.ensure([first, second])
    dest = tmp_path / "export.zarr"
    if existing:
        R.export_level(str(src), store.cache, dest, copy=True)

    def snapshot():
        return {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    previous = snapshot()
    (src / "0" / ".zattrs").write_text('{"updated": true}')
    store.path(first).write_bytes(b"xy")
    store.path(second).write_bytes(b"z")
    with pytest.raises(ValueError, match="another volume's cache"):
        R.export_level(str(src), store.cache, dest, copy=True)

    assert snapshot() == previous
    assert dest.exists() == existing

    store.path(second).write_bytes(b"zz")
    out = R.export_level(str(src), store.cache, dest, copy=True)
    assert out["chunks"] == out["copied"] == 2
    assert iox.open_surface(dest).read().tobytes() == b"xyzz"


def test_export_writes_the_zarray_used_to_validate_cache(tmp_path, monkeypatch):
    vol = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    src = raw_volume(tmp_path, vol, chunks=vol.shape)
    cache = tmp_path / "cache"
    R.ChunkStore(str(src), cache).ensure([(0, 0, 0)])
    original = (src / "0" / ".zarray").read_bytes()
    get_bytes = R.ChunkStore._get_bytes
    zarray_reads = 0

    def changing_zarray(store, key):
        nonlocal zarray_reads
        if key == "0/.zarray":
            zarray_reads += 1
            if zarray_reads > 1:
                return json.dumps({**json.loads(original), "chunks": [1, 2, 2]}).encode()
        return get_bytes(store, key)

    monkeypatch.setattr(R.ChunkStore, "_get_bytes", changing_zarray)
    dest = tmp_path / "export.zarr"
    result = R.export_level(str(src), cache, dest)
    assert (dest / "0" / ".zarray").read_bytes() == original
    assert zarray_reads == 1
    assert result["linked"] == 1
    assert np.array_equal(iox.open_surface(dest).read(), vol)


@pytest.mark.parametrize("key", [".zgroup", ".zattrs", "0/.zattrs"])
def test_export_propagates_source_http_error_before_publication(tmp_path, monkeypatch, key):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    previous = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    (src / ".zgroup").write_text('{"zarr_format": 2, "updated": true}')
    get_bytes = R.ChunkStore._get_bytes
    error = HTTPError(key, 503, "injected source failure", None, None)

    def fail_read(store, name):
        if name == key:
            raise error
        return get_bytes(store, name)

    with monkeypatch.context() as patch:
        patch.setattr(R.ChunkStore, "_get_bytes", fail_read)
        with pytest.raises(HTTPError) as caught:
            R.export_level(str(src), cache, dest)
        assert caught.value is error

    assert {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()} == previous
    R.export_level(str(src), cache, dest)
    assert json.loads((dest / ".zgroup").read_bytes())["updated"] is True


@pytest.mark.parametrize("key", [".zgroup", ".zattrs", "0/.zattrs", "0"])
def test_export_missing_metadata_source_preserves_previous_export(tmp_path, monkeypatch, key):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    (src / ".zgroup").write_text('{"zarr_format": 2, "name": "original"}')
    (src / "0" / ".zattrs").write_text('{"units": "voxels"}')
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    previous = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    saved = tmp_path / "saved"
    if key == "0":
        # Lose the level after .zarray was read but before its optional .zattrs.
        get_bytes = R.ChunkStore._get_bytes

        def move_level(store, name):
            if name == "0/.zattrs":
                (src / key).rename(saved)
            return get_bytes(store, name)

        monkeypatch.setattr(R.ChunkStore, "_get_bytes", move_level)
    else:
        (src / key).rename(saved)
        (src / key).symlink_to(tmp_path / "missing")

    with pytest.raises(FileNotFoundError):
        R.export_level(str(src), cache, dest)
    assert {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()} == previous

    monkeypatch.undo()
    saved.rename(src / key if key == "0" else tmp_path / "missing")
    R.export_level(str(src), cache, dest)
    assert {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()} == previous


@pytest.mark.parametrize("remote", [False, True])
def test_export_allows_missing_optional_source_metadata(tmp_path, monkeypatch, remote):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    (src / ".zgroup").unlink()
    (src / ".zattrs").unlink()
    get_bytes = R.ChunkStore._get_bytes

    if remote:
        def read_remote(store, key):
            try:
                return get_bytes(store, key)
            except FileNotFoundError:
                raise HTTPError(key, 404, "not found", None, None) from None

        monkeypatch.setattr(R.ChunkStore, "_get_bytes", read_remote)

    dest = tmp_path / "export.zarr"
    assert R.export_level(str(src), tmp_path / "cache", dest)["chunks"] == 0
    assert json.loads((dest / ".zgroup").read_bytes()) == {"zarr_format": 2}
    assert not (dest / ".zattrs").exists()
    assert not (dest / "0" / ".zattrs").exists()


@pytest.mark.parametrize("owned", [False, True])
def test_export_refreshes_default_group_only_in_owned_destination(tmp_path, owned):
    src = raw_volume(tmp_path, np.array([[[29]]], dtype=np.uint8), chunks=(1, 1, 1))
    (src / ".zgroup").unlink()
    store = R.ChunkStore(str(src), tmp_path / "cache")
    store.ensure([(0, 0, 0)])
    dest = tmp_path / "export.zarr"
    if owned:
        R.export_level(str(src), store.cache, dest)
    else:
        dest.mkdir()

    stale_group = b'{"zarr_format": 3}'
    group = dest / ".zgroup"
    group.write_bytes(stale_group)
    if owned:
        assert R.export_level(str(src), store.cache, dest)["chunks"] == 1
        assert json.loads(group.read_bytes()) == {"zarr_format": 2}
        assert iox.open_surface(dest).read().item() == 29
    else:
        with pytest.raises(ValueError, match="export destination"):
            R.export_level(str(src), store.cache, dest)
        assert group.read_bytes() == stale_group
        assert sorted(dest.iterdir()) == [group]


@pytest.mark.parametrize("key", [".zattrs", "0/.zattrs"])
@pytest.mark.parametrize("keep_attrs", [False, True])
@pytest.mark.parametrize("invalid", [b"{broken", b"[]", b'{"value": NaN}'])
def test_export_rejects_invalid_attributes_before_publication(tmp_path, key, keep_attrs, invalid):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    previous = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    (src / ".zgroup").write_bytes(b'{"zarr_format": 2, "updated": true}')
    (src / key).write_bytes(invalid)

    with pytest.raises(ValueError, match="invalid CT .*zattrs metadata"):
        R.export_level(str(src), cache, dest, keep_attrs=keep_attrs)

    assert {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()} == previous


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_export_rejects_nonstandard_group_json(tmp_path, constant):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)
    group = src / ".zgroup"
    original = (dest / ".zgroup").read_bytes()
    group.write_text(f'{{"zarr_format": 2, "extra": {constant}}}')

    with pytest.raises(ValueError, match="invalid CT .*zgroup metadata"):
        R.export_level(str(src), cache, dest)

    assert (dest / ".zgroup").read_bytes() == original
    group.write_bytes(b'{ "zarr_format": 2, "extra": "NaN" }\n')
    R.export_level(str(src), cache, dest)
    assert (dest / ".zgroup").read_bytes() == group.read_bytes()


@pytest.mark.parametrize("keep_attrs", [False, True])
def test_export_preserves_valid_attributes(tmp_path, keep_attrs):
    src = raw_volume(tmp_path, np.zeros((2, 2, 2), dtype=np.uint8))
    group_attrs = b'{"multiscales":[{"datasets":[{"path":"0"},{"path":"1"}]}],"name":"volume"}'
    level_attrs = b'{ "units": "voxel" }\n'
    (src / ".zattrs").write_bytes(group_attrs)
    (src / "0" / ".zattrs").write_bytes(level_attrs)

    dest = tmp_path / "export.zarr"
    R.export_level(str(src), tmp_path / "cache", dest, keep_attrs=keep_attrs)

    exported = (dest / ".zattrs").read_bytes()
    if keep_attrs:
        assert exported == group_attrs
    else:
        assert json.loads(exported) == {"multiscales": [{"datasets": [{"path": "0"}]}], "name": "volume"}
    assert (dest / "0" / ".zattrs").read_bytes() == level_attrs


def test_export_removes_stale_attributes_after_source_removal(tmp_path):
    src = raw_volume(tmp_path, np.array([[[29]]], dtype=np.uint8), chunks=(1, 1, 1))
    (src / "0" / ".zattrs").write_text('{"units": "stale"}')
    cache = tmp_path / "cache"
    dest = tmp_path / "export.zarr"
    R.export_level(str(src), cache, dest)

    other_attrs = dest / "1" / ".zattrs"
    other_attrs.parent.mkdir()
    other_attrs.write_bytes(b'{"keep": true}')
    for key in (".zattrs", "0/.zattrs"):
        assert (dest / key).exists()
        (src / key).unlink()

    R.export_level(str(src), cache, dest)

    assert not (dest / ".zattrs").exists()
    assert not (dest / "0" / ".zattrs").exists()
    assert other_attrs.read_bytes() == b'{"keep": true}'


@pytest.mark.parametrize("coordinate", ["00", "٠"])
def test_export_rejects_cache_chunk_path_alias(tmp_path, coordinate):
    src = raw_volume(tmp_path, np.array([[[29]]], dtype=np.uint8), chunks=(1, 1, 1))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    store.ensure([(0, 0, 0)])
    alias = store.cache / coordinate / "0" / "0"
    alias.parent.mkdir(parents=True)
    alias.write_bytes(b"\x07")
    dest = tmp_path / "export.zarr"

    with pytest.raises(ValueError, match="noncanonical CT cache chunk path"):
        R.export_level(str(src), store.cache, dest)

    assert not dest.exists()


def test_export_rejects_chunks_outside_array_before_publication(tmp_path):
    vol = np.arange(3, dtype=np.uint8).reshape(1, 1, 3)
    src = raw_volume(tmp_path, vol, chunks=(1, 1, 2))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    store.ensure([(0, 0, 0), (0, 0, 1)])
    outside = store.path((0, 0, 2))
    outside.write_bytes(b"xy")
    dest = tmp_path / "export.zarr"

    with pytest.raises(ValueError, match="outside the array"):
        R.export_level(str(src), store.cache, dest)

    assert not dest.exists()
    outside.unlink()
    assert R.export_level(str(src), store.cache, dest)["linked"] == 2
    assert np.array_equal(iox.open_surface(dest).read(), vol)


@pytest.mark.parametrize("change", ["volume", "layout", "unmarked"])
def test_export_rejects_incompatible_destination(tmp_path, change):
    dest = tmp_path / "export.zarr"
    src = raw_volume(tmp_path, np.array([[[29, 29]]], dtype=np.uint8), chunks=(1, 1, 1))
    first = R.ChunkStore(str(src), tmp_path / "first")
    first.ensure([(0, 0, 0)])
    R.export_level(str(src), first.cache, dest)
    if change == "volume":
        other = tmp_path / "other"
        other.mkdir()
        src = raw_volume(other, np.array([[[71, 71]]], dtype=np.uint8), chunks=(1, 1, 1))
    elif change == "layout":
        meta = src / "0" / ".zarray"
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "fill_value": 71}))
    else:
        for marker in dest.rglob(".ct-export-*"):
            marker.unlink()
    second = R.ChunkStore(str(src), tmp_path / "second")
    second.ensure([(0, 0, 1)])
    previous = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="export destination"):
        R.export_level(str(src), second.cache, dest)

    assert {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()} == previous
    assert iox.open_surface(dest).read().ravel().tolist() == [29, 0]


def test_export_retries_failed_copy_and_preserves_other_level(tmp_path, monkeypatch):
    import shutil

    src = raw_volume(tmp_path, np.array([[[29, 71]]], dtype=np.uint8), chunks=(1, 1, 1))
    shutil.copytree(src / "0", src / "1")
    dest = tmp_path / "export.zarr"
    other = R.ChunkStore(str(src), tmp_path / "other", level="1")
    other.ensure([(0, 0, 0)])
    R.export_level(str(src), other.cache, dest, level="1", keep_attrs=True)
    store = R.ChunkStore(str(src), tmp_path / "cache")
    store.ensure([(0, 0, 0), (0, 0, 1)])

    copyfile = shutil.copyfile

    def fail_second_chunk(source, target):
        if source == store.path((0, 0, 1)):
            raise OSError("injected interruption")
        return copyfile(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", fail_second_chunk)
        with pytest.raises(OSError, match="injected interruption"):
            R.export_level(str(src), store.cache, dest, copy=True, keep_attrs=True)

    assert not (dest / "0" / ".zarray").exists()
    assert (dest / "1" / "0" / "0" / "0").read_bytes() == bytes([29])
    R.export_level(str(src), store.cache, dest, keep_attrs=True)
    assert iox.open_surface(dest).read().ravel().tolist() == [29, 71]
    assert (dest / "1" / "0" / "0" / "0").read_bytes() == bytes([29])


@pytest.mark.parametrize("failure, error, message", [
    ("write", OSError, "injected manifest write"),
    ("replace", OSError, "injected manifest replace"),
    ("target", PermissionError, "injected backup"),
    ("missing", FileNotFoundError, None),
])
def test_export_publication_failure_preserves_previous_export(tmp_path, monkeypatch, failure, error, message):
    src = raw_volume(tmp_path, np.array([[[29, 71]]], dtype=np.uint8), chunks=(1, 1, 1))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    dest = tmp_path / "export.zarr"
    store.ensure([(0, 0, 0)])
    R.export_level(str(src), store.cache, dest)
    manifest = dest / "inksweep_export.json"
    previous = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    store.ensure([(0, 0, 1)])
    (src / ".zgroup").write_text('{"zarr_format": 2, "updated": true}')
    (src / ".zattrs").unlink()
    replace = os.replace

    def fail_write(*args):
        raise OSError("injected manifest write failure")

    def fail_replace(source, target):
        if target == manifest:
            raise OSError("injected manifest replace failure")
        return replace(source, target)

    lstat = os.lstat
    write_json = iox.write_json

    def fail_target(path, *args, **kwargs):
        if path == dest / ".zgroup":
            raise PermissionError("injected backup check failure")
        return lstat(path, *args, **kwargs)

    def lose_chunk(path, summary):
        write_json(path, summary)
        (path.parent / "0" / store.key((0, 0, 1))).unlink()

    with monkeypatch.context() as patch:
        if failure == "write":
            patch.setattr(iox, "write_json", fail_write)
        elif failure == "missing":
            patch.setattr(iox, "write_json", lose_chunk)
        else:
            if failure == "target":
                patch.setattr(os, "lstat", fail_target)
            patch.setattr(os, "replace", fail_replace)
        with pytest.raises(error, match=message):
            R.export_level(str(src), store.cache, dest)

    assert {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()} == previous
    assert not list(dest.glob(".ct-export-stage-*"))
    assert os.path.samefile(dest / "0" / store.key((0, 0, 0)), store.path((0, 0, 0)))
    assert R.export_level(str(src), store.cache, dest)["chunks"] == 2
    assert iox.open_surface(dest).read().ravel().tolist() == [29, 71]


def test_render_checks_filters_before_fetch_and_preserves_plan_and_export(tmp_path, capsys):
    from inksweep.cli import main
    from test_render import make_mesh

    mesh = make_mesh(tmp_path, rows=5, cols=5, step=4)
    src = raw_volume(tmp_path, np.full((32, 64, 64), 42, np.uint8), chunks=(16, 32, 32))
    metadata = src / "0" / ".zarray"
    meta = json.loads(metadata.read_bytes())
    meta["filters"] = [{"id": "unsupported"}]
    metadata.write_text(json.dumps(meta))
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    args = ["render", str(mesh), "--volume", str(src), "--cache", str(cache), "--out", str(out),
            "--voxel-um", "8", "--normal-sign", "keep", "--layers", "1", "--procs", "1"]

    assert main([*args, "--plan-only"]) == 0
    assert json.loads(capsys.readouterr().out)["to_fetch_decoded_bytes"] == 16384
    with pytest.raises(ValueError, match="unsupported CT render filter"):
        main(args)
    assert not list(cache.glob("*/*/*"))
    assert not out.exists()

    key = (1, 0, 0)
    store = R.ChunkStore(str(src), cache)
    assert store.ensure([key]) == 1
    dest = tmp_path / "export.zarr"
    assert R.export_level(str(src), cache, dest)["chunks"] == 1
    assert (dest / "0" / ".zarray").read_bytes() == metadata.read_bytes()
    assert (dest / "0" / "1" / "0" / "0").read_bytes() == store.path(key).read_bytes()


@pytest.mark.parametrize("order", ["sideways", "K", None])
def test_ct_rejects_invalid_chunk_order_before_claiming_cache(tmp_path, order):
    src = raw_volume(tmp_path, np.arange(8, dtype=np.uint8).reshape(2, 2, 2), chunks=(2, 2, 2))
    metadata = src / "0" / ".zarray"
    meta = json.loads(metadata.read_text())
    meta["order"] = order
    metadata.write_text(json.dumps(meta))
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="invalid CT order"):
        R.ChunkStore(str(src), cache)
    assert not cache.exists()

    del meta["order"]
    metadata.write_text(json.dumps(meta))
    store = R.ChunkStore(str(src), cache)
    store.ensure([(0, 0, 0)])
    np.testing.assert_array_equal(store.chunk((0, 0, 0)), np.arange(8).reshape(2, 2, 2))


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("separator", [".", "/"])
def test_export_nonfile_chunk_preserves_previous_manifest(tmp_path, retained, separator):
    src = tmp_path / "volume"
    level = src / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps(dict(
        dtype="|u1", shape=[1, 1, 2], chunks=[1] * 3, dimension_separator=separator,
    )))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    dest = tmp_path / "export.zarr"
    first, second = (0, 0, 0), (0, 0, 1)
    iox.write_bytes(store.path(first), b"a")
    R.export_level(str(src), store.cache, dest)
    manifest = dest / "inksweep_export.json"
    previous = manifest.read_bytes()
    store.path(first).unlink()
    iox.write_bytes(store.path(second), b"b")

    entry = dest / "0" / store.key(first) if retained else store.path(second)
    saved = entry.rename(tmp_path / "saved")
    entry.mkdir()
    with pytest.raises(ValueError, match="regular CT chunk"):
        R.export_level(str(src), store.cache, dest)
    assert manifest.read_bytes() == previous
    assert not (dest / "0" / store.key(second)).exists()

    entry.rmdir()
    saved.rename(entry)
    assert R.export_level(str(src), store.cache, dest)["total_chunks"] == 2
    assert (dest / "0" / store.key(first)).read_bytes() == b"a"
    assert (dest / "0" / store.key(second)).read_bytes() == b"b"


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_export_broken_link_preserves_previous_manifest(tmp_path, retained, depth):
    vol = np.array([29, 71], dtype=np.uint8).reshape(2, 1, 1)
    src = raw_volume(tmp_path, vol, chunks=(1, 1, 1))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    dest = tmp_path / "export.zarr"
    first, second = (0, 0, 0), (1, 0, 0)
    store.ensure([first])
    R.export_level(str(src), store.cache, dest)
    manifest = dest / "inksweep_export.json"
    previous = manifest.read_bytes()
    store.path(first).unlink()
    store.ensure([second])

    entry = dest / "0" / store.key(first) if retained else store.path(second)
    for _ in range(depth):
        entry = entry.parent
    saved = tmp_path / "saved"
    entry.rename(saved)
    target = tmp_path / "target"
    entry.symlink_to(target, target_is_directory=saved.is_dir())
    with pytest.raises(FileNotFoundError):
        R.export_level(str(src), store.cache, dest)
    assert manifest.read_bytes() == previous
    assert not (dest / "0" / store.key(second)).exists()

    saved.rename(target)
    assert R.export_level(str(src), store.cache, dest)["total_chunks"] == 2
    np.testing.assert_array_equal(iox.open_surface(dest).read(), vol)


@pytest.mark.parametrize("separator", [".", "/"])
@pytest.mark.parametrize("failure", ["cache", "subdir", "chunk", "retained"])
def test_export_scan_error_preserves_previous_export(tmp_path, monkeypatch, separator, failure):
    src = tmp_path / "source.zarr"
    level = src / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps(dict(
        dtype="|u1", shape=[1, 1, 2], chunks=[1] * 3, dimension_separator=separator,
    )))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    dest = tmp_path / "export.zarr"
    first, second = (0, 0, 0), (0, 0, 1)
    iox.write_bytes(store.path(first), b"a")
    R.export_level(str(src), store.cache, dest)
    manifest = dest / "inksweep_export.json"
    previous = manifest.read_bytes()
    store.path(first).unlink()
    iox.write_bytes(store.path(second), b"b")

    retained = dest / "0" / store.key(first)
    chunk = store.path(second)
    blocked = {"cache": store.cache, "subdir": chunk.parent, "chunk": chunk, "retained": retained.parent}[failure]
    operation = "stat" if failure == "chunk" else "scandir"
    original = getattr(os, operation)

    def fail(path, *args, **kwargs):
        if str(path) == str(blocked):
            raise PermissionError("unreadable chunk or directory")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, operation, fail)
        with pytest.raises(PermissionError, match="unreadable chunk"):
            R.export_level(str(src), store.cache, dest)
    assert manifest.read_bytes() == previous
    assert retained.read_bytes() == b"a"
    assert not (dest / "0" / store.key(second)).exists()
    assert R.export_level(str(src), store.cache, dest)["total_chunks"] == 2
    assert (dest / "0" / store.key(second)).read_bytes() == b"b"


@pytest.mark.parametrize("separator", [".", "/"])
def test_export_checks_retained_raw_chunk_size(tmp_path, separator):
    src = tmp_path / "source.zarr"
    level = src / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps(dict(
        dtype="|u1", shape=[2, 2, 4], chunks=[2] * 3, dimension_separator=separator,
    )))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    dest = tmp_path / "export.zarr"
    first, second = (0, 0, 0), (0, 0, 1)
    iox.write_bytes(store.path(first), bytes(8))
    R.export_level(str(src), store.cache, dest)
    manifest = dest / "inksweep_export.json"
    previous = manifest.read_bytes()
    store.path(first).unlink()
    retained = dest / "0" / store.key(first)
    iox.write_bytes(store.path(second), bytes(8))
    for size in (7, 9):
        retained.write_bytes(bytes(size))
        with pytest.raises(ValueError, match=f"retained CT chunk has {size} bytes, expected 8"):
            R.export_level(str(src), store.cache, dest)
        assert manifest.read_bytes() == previous
        assert not (dest / "0" / store.key(second)).exists()

    # A fresh copy in the cache can replace the damaged destination.
    iox.write_bytes(store.path(first), bytes(8))
    assert R.export_level(str(src), store.cache, dest)["total_chunks"] == 2
    assert retained.read_bytes() == bytes(8)


@pytest.mark.parametrize("separator", [".", "/"])
def test_export_reports_retained_chunks_for_selected_level(tmp_path, separator):
    from inksweep.cli import main

    src = tmp_path / "source.zarr"
    meta = dict(zarr_format=2, dtype="|u1", shape=[1, 1, 3], chunks=[1, 1, 1],
                dimension_separator=separator)
    for name in ("0", "1"):
        level = src / name
        level.mkdir(parents=True)
        (level / ".zarray").write_text(json.dumps(meta))
        for index, value in enumerate(b"abc"):
            path = level / separator.join(("0", "0", str(index)))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(bytes([value]))

    dest = tmp_path / "export.zarr"
    other = R.ChunkStore(str(src), tmp_path / "other", level="1")
    other.ensure([(0, 0, 0)])
    R.export_level(str(src), other.cache, dest, level="1")
    store = R.ChunkStore(str(src), tmp_path / "cache")
    keys = [(0, 0, i) for i in range(3)]
    store.ensure(keys[:2])
    R.export_level(str(src), store.cache, dest)
    store.path(keys[0]).unlink()
    store.ensure(keys[2:])

    for alias in [("0", "0", "01"), ("0", "0", "3")]:
        junk = dest / "0" / separator.join(alias)
        junk.parent.mkdir(parents=True, exist_ok=True)
        junk.write_bytes(b"x")
    assert main(["export-ct", "--volume", str(src), "--cache", str(store.cache),
                 "--out", str(dest)]) == 0
    manifest = json.loads((dest / "inksweep_export.json").read_text())
    assert manifest["chunks"] == manifest["linked"] == 2
    assert manifest["total_chunks"] == 3
    assert (dest / "0" / store.key(keys[0])).read_bytes() == b"a"
    assert (dest / "1" / other.key(keys[0])).read_bytes() == b"a"


@pytest.mark.parametrize("status", [401, 403, 410])
def test_ct_fetch_reports_permanent_http_error_immediately(tmp_path, monkeypatch, status):
    from unittest.mock import Mock

    src = raw_volume(tmp_path, np.array([[[29]]], dtype=np.uint8), chunks=(1, 1, 1))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    key = (0, 0, 0)
    error = HTTPError("https://example.invalid/0/0/0/0", status, "injected response", {}, None)
    fetch = Mock(side_effect=error)
    sleep = Mock()
    monkeypatch.setattr(store, "_get_bytes", fetch)
    monkeypatch.setattr(R.time, "sleep", sleep)

    with pytest.raises(HTTPError) as caught:
        store.ensure([key])
    assert caught.value is error
    fetch.assert_called_once()
    sleep.assert_not_called()
    assert not store.absent and not store.path(key).exists()


@pytest.mark.parametrize("status", [408, 429, 503])
def test_ct_fetch_retries_temporary_http_error(tmp_path, monkeypatch, status):
    from unittest.mock import Mock

    src = raw_volume(tmp_path, np.array([[[29]]], dtype=np.uint8), chunks=(1, 1, 1))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    key = (0, 0, 0)
    error = HTTPError("https://example.invalid/0/0/0/0", status, "injected response", {}, None)
    fetch = Mock(side_effect=[error, bytes([29])])
    sleep = Mock()
    monkeypatch.setattr(store, "_get_bytes", fetch)
    monkeypatch.setattr(R.time, "sleep", sleep)

    assert store.ensure([key]) == 1
    assert store.path(key).read_bytes() == bytes([29])
    assert not store.absent
    assert fetch.call_count == 2
    sleep.assert_called_once_with(2)


@pytest.mark.parametrize("status", [429, 503, None])
def test_ct_fetch_skips_backoff_after_last_attempt(tmp_path, monkeypatch, status):
    from unittest.mock import Mock, call
    from urllib.error import URLError

    src = raw_volume(tmp_path, np.array([[[29]]], dtype=np.uint8), chunks=(1, 1, 1))
    store = R.ChunkStore(str(src), tmp_path / "cache")
    key = (0, 0, 0)
    error = (URLError("injected connection failure") if status is None else
             HTTPError("https://example.invalid/chunk", status, "injected response", {}, None))
    fetch = Mock(side_effect=error)
    sleep = Mock()
    monkeypatch.setattr(store, "_get_bytes", fetch)
    monkeypatch.setattr(R.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="fetch failed"):
        store.ensure([key])
    assert fetch.call_count == 6
    assert sleep.call_args_list == [call(delay) for delay in (2, 4, 6, 8, 10)]
    assert not store.absent and not store.path(key).exists()
