"""Run the full-sweep reporting step on saved timings, without a GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="node scripts need bash")
@pytest.mark.parametrize("case", [
    "complete", "resumed", "skipped", "duplicate", "missing", "zero", "no_total", "mode", "phase",
])
def test_full_sweep_comparisons(tmp_path, case):
    script = Path(__file__).resolve().parents[1] / "node" / "run_inksweep_bench.sh"
    venv = tmp_path / "venv-inksweep"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    (venv / "READY").touch()
    (venv / "TESTS_OK").touch()
    work = tmp_path / "data" / "pherc0343"

    def save(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    ref = dict(depths=[-15, 15], sweep_plain_s=10, sweep_padded_s=10, sweep_wall_s=20, total_s=30,
               p_villa=2, p_hec=2, plain=dict(jobs=124, failed=0), padded=dict(jobs=124, failed=0))
    save(work / "reference/timing.json", ref)
    save(work / "reference_short/timing.json", dict(ref, depths=[0, 1]))
    save(work / "reference_failed/timing.json", dict(ref, plain=dict(jobs=124, failed=1)))
    save(work / "reference_partial/timing.json", dict(ref, padded=dict(jobs=123, failed=0)))
    save(work / "reference_unfinished/timing.json", {k: v for k, v in ref.items() if k != "total_s"})

    maps = [dict(reader=r, depth=d, orientation=o) for r in ("dnative", "hecate", "ink9_s42", "ink9_s43")
            for d in range(-15, 16) for o in ("forward", "reverse")]
    timings = dict(sweep_wall_s=5, total_s=10, per_reader={"hecate": dict(tiles=25, seconds=87.04)})
    if case in ("resumed", "skipped"):
        maps[-1][case] = True
    elif case == "duplicate":
        maps[-1] = maps[0]
    elif case == "missing":
        maps.pop()
    elif case == "zero":
        timings["sweep_wall_s"] = 0
    elif case == "no_total":
        del timings["total_s"]
    settings = dict(mode="exact", phases=[[0, 0], [40, 200]], phase_merge="select")
    if case == "mode":
        settings["mode"] = "fast"
    elif case == "phase":
        settings["phases"] = [[0, 0]]
    save(work / "run_exact/ink.json", dict(maps=maps, timings=timings, settings=settings, software={}))
    env = dict(os.environ, INKSWEEP_ROOT=str(tmp_path), STEPS="1", DURABLE_DIR="")
    output = subprocess.check_output(["bash", str(script)], env=env, text=True)
    report = json.loads((work / "bench/full_sweep.json").read_text())
    expected = ["SPEEDUP vs reference: sweep 4.00x, total 3.00x"] if case == "complete" else []
    assert [line.strip() for line in output.splitlines() if "SPEEDUP vs" in line] == expected
    row, = report["inksweep"]
    assert row["maps"] == (247 if case in ("resumed", "skipped", "missing") else 248)
    assert row["tiles_per_s"]["hecate"] == pytest.approx(25 / 87.04)
