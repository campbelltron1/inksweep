"""Sweep outputs must be complete before they are used by a different command."""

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


@pytest.mark.parametrize("case", ["stat_only", "other_reader", "blind", "mean_offset", "mean_blind"])
def test_mixed_surfaces_preserve_outputs(tmp_path, case):
    surface = io.SurfaceVolume(tmp_path, "sample", np.full((5, 16, 16), 90, np.uint8), "mem", 2.4)
    readers = ["first", "second"] if case == "other_reader" else ["first"]
    for reader in readers:
        for side in ("reading", "blind"):
            for depth in (0, 1):
                _record_map(tmp_path, reader, side, depth, "a" * 64)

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
    _record_map(tmp_path, "test", "reading", 0, "a" * 64)
    legacy = _record_map(tmp_path, "test", "reading", 1, "a" * 64)
    io.write_json(legacy, {"depth": 1})
    _record_map(tmp_path, "test", "blind", 0, "a" * 64).unlink()  # imported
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
