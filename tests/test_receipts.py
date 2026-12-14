"""Sweep outputs must be complete before they are used by a different command."""

import hashlib
import json

import numpy as np
import pytest

from inksweep import io
from inksweep.compare import compare, export_reference
from inksweep.ensemble import EnsembleConfig, compute, depth_mean, map_file


@pytest.mark.parametrize("operation", ["ensemble", "mean", "compare", "export"])
@pytest.mark.parametrize("damage", ["pending", "truncated", "unrecorded", "wrong_depth", "checksum"])
def test_late_bad_input_preserves_outputs(tmp_path, operation, damage):
    out, refs = tmp_path / "maps", tmp_path / "refs"
    pixels = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
    for side in ("reading", "blind"):
        io.write_tif(map_file(out, "test", side, 0), pixels)
        io.write_tif(out / f"ink/test/raw/{side}/d+00.tif", pixels)
    args = (out, refs, "sample", ["test"], [0])
    assert export_reference(*args) == 2  # imported TIFFs without receipts
    raw = out / "ink/test/raw/blind/d+00.tif"
    contract = map_file(out, "test", "blind", 0)
    files = {"map": str(contract.relative_to(out)), "raw": str(raw.relative_to(out))}
    receipt = dict(files=files, file_sizes={name: (out / name).stat().st_size for name in files.values()})
    if damage == "pending":
        receipt["write_pending"] = True
    elif damage == "truncated":
        for path in (raw, contract):
            path.write_bytes(path.read_bytes()[:32])
    elif damage == "checksum":
        receipt["output_sha256"] = {name: "0" * 64 for name in files.values()}
    elif damage == "unrecorded":
        files.clear()
    else:
        receipt["depth"] = 1
    marker = io.write_json(out / "ink/test/.done/blind_d+00.json", receipt)

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(RuntimeError) as error:
        if operation == "ensemble":
            volume = np.full((5, 16, 16), 90, np.uint8)
            surface = io.SurfaceVolume(tmp_path, "sample", volume, "mem", 2.4)
            compute(out, surface, EnsembleConfig(["test"], [0], [0], display_depth=0))
        elif operation == "mean":
            depth_mean(out, "test", [0], [0])
        elif operation == "compare":
            compare(*args)
        else:
            export_reference(*args)
    assert str(marker) in str(error.value)
    if damage == "checksum":
        assert "--verify-output-hashes" in str(error.value)
    assert snapshot() == before


def test_compare_checks_raw_even_without_reference(tmp_path, monkeypatch):
    out, refs = tmp_path / "maps", tmp_path / "refs"
    pixels = np.eye(4, dtype=np.float32)
    for d in (0, 1):
        io.write_tif(out / f"ink/test/raw/reading/d{d:+03d}.tif", pixels)
    assert export_reference(out, refs, "sample", ["test"], [1], ["reverse"]) == 1
    args = out, refs, "sample", ["test"], [0, 1], ["reverse"]
    result = compare(*args)
    assert result["maps"][0]["note"] == "missing: reference"
    assert result["maps"][1]["passed"] and not result["summary"]["all_passed"]

    marker = io.write_json(io.receipt_path(out, "test", "reading", 0), {"write_pending": True})
    with pytest.raises(RuntimeError, match="pending"):
        compare(*args)
    assert compare(out, refs, "sample", ["test"], [1], ["reverse"])["summary"]["all_passed"]

    io.write_json(marker, {})
    from inksweep import compare as comparison

    read = comparison.read_reference

    def replace_marker(path):
        io.write_json(marker, {"write_pending": True})
        return read(path)

    monkeypatch.setattr(comparison, "read_reference", replace_marker)
    with pytest.raises(RuntimeError, match="changed during verification"):
        compare(*args)


@pytest.mark.parametrize("payload", ['{', '[]', '{"pending": 0}', '{"write_pending": true, "write_pending": false}'])
def test_invalid_receipt_is_not_an_import(tmp_path, payload):
    marker = tmp_path / "marker.json"
    marker.write_text(payload)
    with pytest.raises(RuntimeError, match="invalid completion receipt"):
        io.read_receipt(marker, "test", "reading", 0)


def _record_map(out, reader, side, depth, digest):
    path = map_file(out, reader, side, depth)
    io.write_tif(path, np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16))
    name = str(path.relative_to(out))
    return io.write_json(io.receipt_path(out, reader, side, depth),
                         dict(surface_digest=digest, files={"map": name}, output_sha256={name: io.sha256_file(path)}))


def _fingerprint(surface):
    # Original sweep marker format, independent of the redraw implementation.
    digest = hashlib.sha256(json.dumps([surface.shape, float(surface.voxel_size_um)]).encode())
    digest.update(surface.read())
    return digest.hexdigest()


@pytest.mark.parametrize("change", ["pixel", "layers", "voxel", "unknown"])
def test_redraw_checks_ct_before_writing(tmp_path, change):
    data = np.full((5, 16, 16), 90, np.uint8)
    surface = io.SurfaceVolume(tmp_path, "sample", data, "mem", 2.4)
    cfg = EnsembleConfig(["test"], [0, 1], [0], display_depth=0)
    _record_map(tmp_path, "test", "reading", 0, None).unlink()
    # Only the depth used for statistics has a fingerprint.
    _record_map(tmp_path, "test", "reading", 1, _fingerprint(surface))
    compute(tmp_path, surface, cfg)

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    if change == "pixel":
        data[-1, -1, -1] += 1
    elif change == "layers":
        surface.layers = data[:3]
    else:
        surface.voxel_size_um = None if change == "unknown" else 2.5
    with pytest.raises(RuntimeError, match="--voxel-um"):
        compute(tmp_path, surface, cfg)
    assert snapshot() == before


def test_redraw_matches_loaded_voxels_across_layouts(tmp_path):
    data = np.random.default_rng(7).integers(1, 255, (5, 16, 16), dtype=np.uint8)
    surface = io.SurfaceVolume(tmp_path / "original", "sample", data, "mem", 9)
    _record_map(tmp_path, "test", "reading", 0, _fingerprint(surface))
    cfg = EnsembleConfig(["test"], [0], [0], display_depth=0)
    expected = compute(tmp_path, surface, cfg)
    surface.path = tmp_path / "moved"
    for layers in (np.asfortranarray(data), data[:, ::-1].copy()[:, ::-1], data.astype(np.uint16) * 256 + 13):
        surface.layers = layers
        assert compute(tmp_path, surface, cfg) == expected


def test_redraw_with_original_voxel_override(tmp_path):
    import tifffile

    from inksweep.cli import main

    path = tmp_path / "moved.tif"
    tifffile.imwrite(path, np.full((5, 16, 16), 90, np.uint8), photometric="minisblack")
    _record_map(tmp_path, "test", "reading", 0, _fingerprint(io.open_surface(path, voxel_size_um=9)))
    args = ["ensemble", str(tmp_path), "--surface", str(path), "--ensemble-models", "test",
            "--stat-depths", "0", "--write-depths", "0", "--display-depth", "0"]
    with pytest.raises(RuntimeError, match="--voxel-um"):
        main(args + ["--voxel-um", "8"])
    assert main(args + ["--voxel-um", "9"]) == 0


def test_redraw_checks_numbered_tiffs_from_cached_layers(tmp_path, monkeypatch):
    import tifffile

    folder = tmp_path / "layers"
    folder.mkdir()
    data = np.arange(5 * 16 * 16, dtype=np.uint16).reshape(5, 16, 16) + 512
    for i, plane in enumerate(data):
        tifffile.imwrite(folder / f"{i}.tif", plane)
    original = io.open_surface(folder, voxel_size_um=9)
    _record_map(tmp_path, "test", "reading", 0, _fingerprint(original))
    cfg = EnsembleConfig(["test"], [0], [0], display_depth=0)
    compute(tmp_path, original, cfg)
    stats = tmp_path / "ink/stats.json"
    before = stats.stat().st_mtime_ns, stats.read_bytes()

    tifffile.imwrite(folder / "4.tif", data[-1] + 256)
    replacement = io.open_surface(folder, voxel_size_um=9)
    read = replacement.read

    def read_rows(rows=None, cols=None):
        assert rows is not None
        assert len(replacement.layers._cache) == 1
        block = read(rows, cols)
        # Once the statistics pass has loaded the layers, no files are needed.
        folder.rename(tmp_path / "moved")
        return block

    monkeypatch.setattr(replacement, "read", read_rows)
    with pytest.raises(RuntimeError, match="redraw CT"):
        compute(tmp_path, replacement, cfg)
    assert (stats.stat().st_mtime_ns, stats.read_bytes()) == before


def test_redraw_does_not_materialize_lazy_ct(tmp_path):
    data = np.full((5, 270, 16), 90, np.uint8)

    class Lazy:
        shape = data.shape
        rows = 0

        def __getitem__(self, index):
            block = data[index]
            assert block.shape[1] <= 128
            self.rows += block.shape[1]
            return block

    surface = io.SurfaceVolume(tmp_path, "sample", Lazy(), "lazy", 9)
    path = map_file(tmp_path, "test", "reading", 0)
    io.write_tif(path, np.full(data.shape[1:], 0.5, np.float32))
    io.write_json(io.receipt_path(tmp_path, "test", "reading", 0),
                  dict(surface_digest=_fingerprint(io.SurfaceVolume(tmp_path, "sample", data, "mem", 9))))
    compute(tmp_path, surface, EnsembleConfig(["test"], [0], [0], display_depth=0))
    assert surface.layers.rows == data.shape[1]


@pytest.mark.parametrize("case", ["stat_only", "other_reader", "blind", "mean_offset", "mean_blind"])
def test_mixed_surfaces_preserve_outputs(tmp_path, case):
    surface = io.SurfaceVolume(tmp_path, "sample", np.full((5, 16, 16), 90, np.uint8), "mem", 2.4)
    digest = _fingerprint(surface)
    readers = ["first", "second"] if case == "other_reader" else ["first"]
    for reader in readers:
        for side in ("reading", "blind"):
            for depth in (0, 1):
                _record_map(tmp_path, reader, side, depth, digest)

    def run():
        if case.startswith("mean"):
            depth_mean(tmp_path, "first", [0, 1], [0])
        else:
            compute(tmp_path, surface, EnsembleConfig(readers, [0, 1], [0], display_depth=0))

    run()
    if case == "other_reader":
        # Each reader is internally consistent.
        for side in ("reading", "blind"):
            for depth in (0, 1):
                _record_map(tmp_path, "second", side, depth, "b" * 64)
    else:
        side = "blind" if case.endswith("blind") else "reading"
        _record_map(tmp_path, "first", side, 0 if case == "blind" else 1, "b" * 64)

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(RuntimeError, match="different surface"):
        run()
    assert snapshot() == before


def test_only_selected_fingerprints_count(tmp_path):
    surface = io.SurfaceVolume(tmp_path, "sample", np.full((5, 16, 16), 90, np.uint8), "mem", 2.4)
    digest = _fingerprint(surface)
    _record_map(tmp_path, "test", "reading", 0, digest)
    legacy = _record_map(tmp_path, "test", "reading", 1, digest)
    io.write_json(legacy, {"depth": 1})
    _record_map(tmp_path, "test", "blind", 0, digest).unlink()  # imported
    _record_map(tmp_path, "test", "blind", 1, "b" * 64)  # only reading contributes to statistics
    cfg = EnsembleConfig(["test"], [0, 1], [0], display_depth=0)
    compute(tmp_path, surface, cfg)
    depth_mean(tmp_path, "test", [0], [0])
    # An unknown fingerprint between two known ones must not reset the comparison.
    _record_map(tmp_path, "test", "blind", 0, "b" * 64)
    with pytest.raises(RuntimeError, match="different surface"):
        compute(tmp_path, surface, cfg)


@pytest.mark.parametrize("digest", [None, [], "a" * 63, "g" * 64])
def test_invalid_surface_fingerprint_is_not_an_import(tmp_path, digest):
    marker = _record_map(tmp_path, "test", "reading", 0, digest)
    with pytest.raises(RuntimeError, match="surface_digest") as error:
        depth_mean(tmp_path, "test", [0], [0])
    assert str(marker) in str(error.value)


@pytest.mark.parametrize("operation", [compare, export_reference])
@pytest.mark.parametrize("other", ["reader", "side", "depth"])
def test_raw_selection_requires_one_surface(tmp_path, operation, other):
    out, refs = tmp_path / "maps", tmp_path / "refs"
    readers = ["first", "second"] if other == "reader" else ["first"]
    pixels = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
    receipts = {}
    for reader in readers:
        for side in ("reading", "blind"):
            for d in (0, 1):
                path = out / f"ink/{reader}/raw/{side}/d{d:+03d}.tif"
                io.write_tif(path, pixels)
                name = str(path.relative_to(out))
                different = {"reader": reader == "second", "side": side == "blind", "depth": d == 1}[other]
                receipts[io.receipt_path(out, reader, side, d)] = dict(
                    surface_digest=("b" if different else "a") * 64, files={"raw": name},
                    output_sha256={name: io.sha256_file(path)})
    args = out, refs, "sample", readers, [0, 1]
    assert export_reference(*args) == 4 * len(readers)  # markerless imports
    for path, receipt in receipts.items():
        io.write_json(path, receipt)
    subset = out, refs, "sample", ["first"], [0], ["reverse"]
    assert export_reference(*subset) == 1
    assert compare(*subset)["summary"]["all_passed"]

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in refs.iterdir()}

    before = snapshot()
    with pytest.raises(RuntimeError, match="different surface"):
        operation(*args)
    assert snapshot() == before


def test_zarr_redraw_checks_selected_maps_in_one_pass(tmp_path, monkeypatch):
    from inksweep.sweep import Sweep, SweepConfig
    from test_sweep import fake_spec, surface_of, synthetic_volume

    data = synthetic_volume(h=270)
    sweep = Sweep(surface_of(data), tmp_path, SweepConfig(depths=[0, 1], orientations=("reverse",)), device="cpu")
    assert len(sweep.run_reader(fake_spec(), None)) == 2
    first, second = [sweep.done_path(fake_spec(), "reading", d) for d in (0, 1)]
    old = json.loads(first.read_text())
    assert old["surface_digest"] == _fingerprint(surface_of(data))
    del old["surface_layers_digest"]
    io.write_json(first, old)
    assert sweep.run_reader(fake_spec(), None) == []
    assert json.loads(first.read_text()) == old

    path = tmp_path / "syn.zarr"
    io.write_zarr_layers(path, data, chunks=(49, 55))
    surface = io.open_surface(path, voxel_size_um=9)
    cfg = EnsembleConfig(["fake"], [0, 1], [0], display_depth=0)
    rows = []
    read = type(surface.layers).__getitem__

    def counted(array, index):
        result = read(array, index)
        rows.append(result.shape[1])
        return result

    monkeypatch.setattr(type(surface.layers), "__getitem__", counted)
    assert compute(tmp_path, surface, cfg) == compute(tmp_path, surface_of(data), cfg)
    assert rows == [128, 128, 14]

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (tmp_path / "ink").rglob("*") if p.is_file()}

    receipt = json.loads(second.read_text())
    io.write_json(second, dict(receipt, write_pending=True))
    with pytest.raises(RuntimeError, match="pending"):
        compute(tmp_path, surface, cfg)
    assert rows == [128, 128, 14]
    io.write_json(second, receipt)
    before = snapshot()
    for voxel in (None, 9.1):
        with pytest.raises(RuntimeError, match="--voxel-um"):
            compute(tmp_path, io.open_surface(path, voxel_size_um=voxel), cfg)
    data[-1, -1, -1] ^= 1
    io.write_zarr_layers(path, data, chunks=(49, 55))
    changed = io.open_surface(path, voxel_size_um=9)
    rows.clear()
    # Only the map used for statistics has a streaming fingerprint.
    with pytest.raises(RuntimeError, match="redraw CT"):
        compute(tmp_path, changed, cfg)
    assert rows == [128, 128, 14]
    assert snapshot() == before
    # Unselected maps must not impose a fingerprint on legacy-only redraws.
    compute(tmp_path, changed, EnsembleConfig(["fake"], [0], [0], display_depth=0))


@pytest.mark.parametrize("value", [None, "a" * 63, "g" * 64, "b" * 64])
def test_redraw_rejects_invalid_or_conflicting_layer_digests(tmp_path, value):
    for depth, digest in enumerate(("a" * 64, value)):
        marker = _record_map(tmp_path, "test", "reading", depth, "c" * 64)
        io.write_json(marker, dict(json.loads(marker.read_text()), surface_layers_digest=digest))
    with pytest.raises(RuntimeError, match="surface_layers_digest|different surfaces"):
        depth_mean(tmp_path, "test", [0, 1], [0])


def test_resume_checks_recorded_layer_digest(tmp_path):
    from inksweep.sweep import Sweep, SweepConfig
    from test_sweep import fake_spec, surface_of, synthetic_volume

    cfg = SweepConfig(depths=[0], orientations=("reverse",))
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    assert len(sweep.run_reader(fake_spec(), None)) == 1
    marker = sweep.done_path(fake_spec(), "reading", 0)
    io.write_json(marker, dict(json.loads(marker.read_text()), surface_layers_digest="a" * 64))
    with pytest.raises(RuntimeError, match="different surface"):
        sweep.run_reader(fake_spec(), None)


@pytest.mark.parametrize("operation", ["ensemble", "mean", "compare", "export"])
@pytest.mark.parametrize("change", ["last", "earlier", "pending"])
def test_selection_rechecks_inputs_after_last_hash(tmp_path, monkeypatch, operation, change):
    out, refs = tmp_path / "maps", tmp_path / "refs"
    pixels = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
    paths = []
    raw = operation in ("compare", "export")
    for side in ("reading", "blind"):
        path = out / f"ink/test/raw/{side}/d+00.tif" if raw else map_file(out, "test", side, 0)
        paths.append(io.write_tif(path, pixels))
        name = str(path.relative_to(out))
        io.write_json(io.receipt_path(out, "test", side, 0), {"output_sha256": {name: io.sha256_file(path)}})

    def run():
        if operation == "ensemble":
            surface = io.SurfaceVolume(tmp_path, "sample", np.full((5, 16, 16), 90, np.uint8), "mem", 2.4)
            compute(out, surface, EnsembleConfig(["test"], [0], [0], display_depth=0))
        elif operation == "mean":
            depth_mean(out, "test", [0], [0])
        else:
            (compare if operation == "compare" else export_reference)(out, refs, "sample", ["test"], [0])

    def outputs():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*")
                if p.is_file() and out / "ink/test" not in p.parents}

    if raw:
        assert export_reference(out, refs, "sample", ["test"], [0]) == 2
    run()
    before = outputs()
    assert before
    sha = io.sha256_file
    hashed = []

    def hash_and_change(path):
        digest = sha(path)
        hashed.append(path)
        if path == paths[-1]:
            if change == "pending":
                io.write_json(io.receipt_path(out, "test", "reading", 0), {"write_pending": True})
            else:
                io.write_tif(paths[-1 if change == "last" else 0], 1 - pixels)
        return digest

    monkeypatch.setattr(io, "sha256_file", hash_and_change)
    with pytest.raises(RuntimeError, match="changed during verification"):
        run()
    assert hashed == paths
    assert outputs() == before


@pytest.mark.parametrize("change", ["restore", "layer_hash", "volume_hash"])
def test_redraw_checks_loaded_blocks_and_both_fingerprints(tmp_path, monkeypatch, change):
    data = np.full((5, 270, 16), 90, np.uint8)
    surface = io.SurfaceVolume(tmp_path, "sample", data, "mem", 9)
    layers = io.SurfaceLayersDigest(surface.shape, 9)
    layers.update(data)
    path = map_file(tmp_path, "test", "reading", 0)
    io.write_tif(path, np.full(data.shape[1:], 0.5, np.float32))
    marker = io.receipt_path(tmp_path, "test", "reading", 0)
    receipt = dict(surface_digest=_fingerprint(surface), surface_layers_digest=layers.hexdigest())
    io.write_json(marker, receipt)
    cfg = EnsembleConfig(["test"], [0], [0], display_depth=0)
    compute(tmp_path, surface, cfg)

    if change == "restore":
        blocks = surface.iter_row_blocks

        def restore_after_use(block):
            data[:, 140, 0] = 0
            for row, pixels in blocks(block):
                yield row, pixels
                if row == 128:
                    # The backing array matches the sweep again, but the CT statistics do not.
                    data[:, 140, 0] = 90

        monkeypatch.setattr(surface, "iter_row_blocks", restore_after_use)
    else:
        key = "surface_layers_digest" if change == "layer_hash" else "surface_digest"
        receipt[key] = "a" * 64
        io.write_json(marker, receipt)

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(RuntimeError, match="redraw CT"):
        compute(tmp_path, surface, cfg)
    assert snapshot() == before


@pytest.mark.parametrize("numbered", [False, True])
def test_legacy_redraw_rejects_a_restored_layer(tmp_path, monkeypatch, numbered):
    import tifffile

    data = np.full((5, 270, 16), 90, np.uint8)
    if numbered:
        for i, layer in enumerate(data):
            tifffile.imwrite(tmp_path / f"{i}.tif", layer)
        surface = io.open_surface(tmp_path, voxel_size_um=9)
    else:
        surface = io.SurfaceVolume(tmp_path, "sample", data, "mem", 9)
    path = map_file(tmp_path, "test", "reading", 0)
    io.write_tif(path, np.full(data.shape[1:], 0.5, np.float32))
    marker = io.receipt_path(tmp_path, "test", "reading", 0)
    io.write_json(marker, dict(surface_digest=_fingerprint(surface)))
    cfg = EnsembleConfig(["test"], [0], [0], display_depth=0)
    compute(tmp_path, surface, cfg)
    stats = tmp_path / "ink/stats.json"
    before = stats.stat().st_mtime_ns, stats.read_bytes()
    blocks = surface.iter_row_blocks
    layer = surface.layers[2]

    def restore_after_use(block):
        layer[140, 0] = 0
        for row, pixels in blocks(block):
            yield row, pixels
            if row == 128:
                layer[140, 0] = 90

    monkeypatch.setattr(surface, "iter_row_blocks", restore_after_use)
    with pytest.raises(RuntimeError, match="redraw CT"):
        compute(tmp_path, surface, cfg)
    assert layer[140, 0] == 90
    assert (stats.stat().st_mtime_ns, stats.read_bytes()) == before


@pytest.mark.parametrize("operation", [compare, export_reference])
def test_missing_raw_appears_during_read(tmp_path, monkeypatch, operation):
    from inksweep import compare as comparison

    out, refs = tmp_path / "maps", tmp_path / "refs"
    raw = out / "ink/test/raw/reading"
    pixels = np.eye(4, dtype=np.float32)
    io.write_tif(raw / "d+01.tif", pixels)
    args = out, refs, "sample", ["test"], [0, 1], ["reverse"]
    assert export_reference(*args) == 1
    assert compare(*args)["maps"][0]["note"] == "missing: ours"
    prior, = refs.iterdir()
    before = prior.stat()
    quantise = comparison.quantise

    def publish(data, storage):
        io.write_tif(raw / "d+00.tif", pixels)
        return quantise(data, storage)

    monkeypatch.setattr(comparison, "quantise", publish)
    with pytest.raises(RuntimeError, match="changed during verification"):
        operation(*args)
    assert list(refs.iterdir()) == [prior] and prior.stat().st_ino == before.st_ino
