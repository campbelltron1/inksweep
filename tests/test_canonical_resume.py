"""Canonical resumes must identify the Villa sources used by the worker."""
import os
import pickle
import shutil
from hashlib import sha256

import numpy as np
import pytest
import torch

from inksweep import io, runner
from inksweep.sweep import SweepConfig

READER = "canonical_2um"
DECODER = "model_resnet3d_3d_decoder.py"
BACKBONE = "models/resnetall.py"


@pytest.fixture
def villa(tmp_path, monkeypatch):
    folder = tmp_path / "ink-detection/optimized_inference"
    (folder / "models").mkdir(parents=True)
    (folder / BACKBONE).write_text("def generate_model(): return 1\n")
    (folder / DECODER).write_text("""
from models.resnetall import generate_model
import torch

def _extract_state_dict(data): return data
def _strip_known_prefixes(data): return data

class RegressionModel(torch.nn.Module):
    def __init__(self, with_norm):
        super().__init__()
        self.value = 1 + generate_model()

    def forward(self, x):
        return x.mean(2) + self.value
""")
    monkeypatch.setenv("INKSWEEP_VILLA_DIR", str(tmp_path))
    ckpt = tmp_path / "model.pt"
    torch.save({}, ckpt)
    vol = np.ones((62, 256, 256), np.uint8)
    surface = io.SurfaceVolume(None, "test", vol, "mem", voxel_size_um=2.4)
    monkeypatch.setattr(io, "open_surface", lambda *args, **kwargs: surface)
    monkeypatch.setattr(runner, "software", lambda: {})

    def run(devices=("cpu",)):
        cfg = SweepConfig(depths=[0], orientations=("reverse",), batch=1, precision="fp32")
        return runner.run("test", str(tmp_path / "out"), [READER], cfg, devices=devices,
                          explicit_checkpoints={READER: [str(ckpt)]}, download=False)

    return folder, run


@pytest.mark.parametrize("source", [BACKBONE, DECODER])
def test_canonical_resume_tracks_source_bytes(villa, tmp_path, monkeypatch, source):
    folder, run = villa
    first = run()
    clone = tmp_path / "clone"
    shutil.copytree(tmp_path / "ink-detection", clone / "ink-detection")
    monkeypatch.setenv("INKSWEEP_VILLA_DIR", str(clone))
    resumed = run()
    assert not resumed["maps"] or resumed["maps"][0]["resumed"]
    path = clone / folder.relative_to(tmp_path) / source
    stamp = path.stat()
    path.write_bytes(path.read_bytes().replace(b"1", b"3"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(RuntimeError, match="other settings"):
        run()
    options = first["readers"][READER]["spec"]["options"]
    assert options["villa_source_sha256"] == {
        name: sha256((folder / name).read_bytes()).hexdigest() for name in (DECODER, BACKBONE)
    }


def test_canonical_worker_uses_planned_sources(villa, monkeypatch):
    folder, run = villa

    def parallel(factory, surface_args, out, cfg, paths, *args, **kwargs):
        (folder / BACKBONE).write_text("def generate_model(): return 7\n")
        (folder / DECODER).unlink()
        spec, = pickle.loads(pickle.dumps(factory))()
        assert spec.load(paths[READER], "cpu").value == 2
        return []

    monkeypatch.setattr(runner, "run_parallel", parallel)
    run(devices=("cpu", "cpu"))
