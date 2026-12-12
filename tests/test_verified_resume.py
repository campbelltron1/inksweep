import json
import os

import pytest

from inksweep import io
from inksweep.sweep import Sweep, SweepConfig
from test_sweep import fake_spec, surface_of, synthetic_volume


@pytest.mark.parametrize("change", ["replace", "delete", "later", "pending", "pending_mismatch"])
def test_verified_resume_rechecks_files_after_last_hash(tmp_path, monkeypatch, change):
    cfg = SweepConfig(depths=[0], orientations=("reverse",), verify_output_hashes=True)
    spec = fake_spec()
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    sweep.run_reader(spec, None)
    contract = sweep.map_path(spec, "reading", 0)
    raw = sweep.raw_path(spec, "reading", 0)
    marker = sweep.done_path(spec, "reading", 0)
    sha = io.sha256_file

    def hash_and_change(path):
        digest = sha(path)
        if path == contract and change == "later":
            raw.unlink()
        if path == raw:
            if change == "replace":
                info = contract.stat()
                other = tmp_path / "replacement.tif"
                other.write_bytes(b"x" * info.st_size)
                os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
                other.replace(contract)
            elif change == "delete":
                contract.unlink()
            else:
                io.write_json(marker, json.loads(marker.read_bytes()) | {"write_pending": True})
                if change == "pending_mismatch":
                    return "0" * 64
        return digest

    monkeypatch.setattr(io, "sha256_file", hash_and_change)
    with pytest.raises(RuntimeError, match="changed during verification"):
        sweep.run_reader(spec, None)
