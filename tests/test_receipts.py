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
