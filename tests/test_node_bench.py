"""Run the node reporting steps on saved results, without a GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.skipif(sys.platform == "win32" or not shutil.which("bash"), reason="node scripts need bash")


@pytest.fixture
def node(tmp_path):
    script = Path(__file__).resolve().parents[1] / "node" / "run_inksweep_bench.sh"
    venv = tmp_path / "venv-inksweep"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    (venv / "READY").touch()
    (venv / "TESTS_OK").touch()
    return script, tmp_path / "data" / "pherc0343"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("case", [
    "complete", "duplicate_job", "wrong_model", "wrong_depth", "cached", "resumed", "skipped",
    "duplicate", "missing", "zero", "no_total", "mode", "phase",
])
def test_full_sweep_comparisons(tmp_path, case, node):
    script, work = node
    ref = dict(depths=[-15, 15], sweep_plain_s=10, sweep_padded_s=10, sweep_wall_s=20, total_s=30,
               p_villa=2, p_hec=2, plain=dict(jobs=124, failed=0), padded=dict(jobs=124, failed=0))
    # Exercise the reference script's timing summary with the recipe's append-only logs.
    reference_case = case in ("complete", "duplicate_job", "wrong_model", "wrong_depth", "cached")
    if reference_case:
        summary = reference_run(tmp_path, work, script.parent, case)
        assert summary["plain"]["complete"]
        assert summary["padded"]["complete"] == (case == "complete")
        assert summary["padded"]["job_seconds"] == (123 if case == "cached" else 124)
        # Use fixed wall times in place of the stub's near-zero duration.
        ref.update(plain=summary["plain"], padded=summary["padded"])
    save(work / "reference/timing.json", ref)
    save(work / "reference_legacy/timing.json", dict(ref, plain=dict(jobs=124, failed=0),
                                                     padded=dict(jobs=124, failed=0)))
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
    if reference_case:
        expected.append("SPEEDUP vs reference_legacy: sweep 4.00x, total 3.00x")
    assert [line.strip() for line in output.splitlines() if "SPEEDUP vs" in line] == expected
    row, = report["inksweep"]
    assert row["maps"] == (247 if case in ("resumed", "skipped", "missing") else 248)
    assert row["tiles_per_s"]["hecate"] == pytest.approx(25 / 87.04)


def reference_run(root, work, node, case):
    env = dict(os.environ, INKSWEEP_ROOT=str(root), DURABLE_DIR="", REF_NAME="reference",
               DMIN="-15", DMAX="15", PATH=str(root) + os.pathsep + os.environ["PATH"])
    render = work / "concat_w047-w048_R5B2_z9500-11000_66.zarr/0"
    render.mkdir(parents=True)
    (render / ".zarray").touch()
    python = root / "venv-inksweep-ref/bin/python"
    python.parent.mkdir(parents=True)
    # The script exports PY=$RPY. Only run its inline timing summary.
    python.write_text('#!/bin/sh\nif [ "$1" = - ]; then exec "$INKSWEEP_ROOT/venv-inksweep/bin/python" "$@"; fi\n')
    python.chmod(0o755)
    # taskset -c CPUS bash run_depth_sweep.sh Z OUT DMIN DMAX
    taskset = root / "taskset"
    taskset.write_text('#!/bin/sh\ncat "$6/new.tsv" >> "$6/logs/timings.tsv"\n')
    taskset.chmod(0o755)
    for phase in ("plain", "padded"):
        out = work / "reference" / f"maps_{phase}"
        (out / "logs").mkdir(parents=True)
        models = ("dnative", "hybrid_3d2d-seed42", "hybrid_3d2d-seed43", "hecate")
        jobs = [(m, d) for m in models for d in range(-15, 16)]
        if phase == "plain":
            # A full fresh rerun with a prior log is still comparable.
            (out / "logs/timings.tsv").write_text("hecate\t15\t7\t0\n")
        else:
            if case == "duplicate_job":
                jobs[-1] = jobs[-2]
            elif case == "wrong_model":
                jobs[-1] = ("other", 15)
            elif case == "wrong_depth":
                jobs[-1] = ("hecate", 16)
            elif case == "cached":
                (out / "logs/timings.tsv").write_text("hecate\t15\t7\t0\n")
                jobs.pop()
        (out / "new.tsv").write_text("".join(f"{m}\t{d}\t1\t0\n" for m, d in reversed(jobs)))
    subprocess.run(["bash", str(node / "run_inksweep_reference.sh")], env=env, check=True)
    return json.loads((work / "reference/timing.json").read_text())


def run_bench(tmp_path, script, steps):
    # Replay saved bench.json files in place of the pinned GPU commands.
    taskset = tmp_path / "taskset"
    taskset.write_text("#!/bin/sh\nexit 0\n")
    taskset.chmod(0o755)
    env = dict(os.environ, INKSWEEP_ROOT=str(tmp_path), STEPS=steps, DURABLE_DIR="", MEM_CAP_GB="22",
               PATH=str(tmp_path) + os.pathsep + os.environ["PATH"])
    return subprocess.check_output(["bash", str(script)], env=env, text=True)


def test_batch_rates(tmp_path, node):
    script, work = node
    for batch, rate in [(32, 25 / 87.04), (64, 0), (128, None), (256, 0.002)]:
        fast = dict(label="fast", readers={"hecate": dict(tiles_per_s=rate, gpu_peak_reserved_mb=1024)})
        compiled = dict(label="fast-compile", readers={"hecate": dict(oom=True)})
        if batch == 128:
            compiled = dict(label="fast-compile", readers={}, error="out of memory loading the surface volume")
        save(work / f"bench/hecate_b{batch}/bench.json", dict(configs=[fast, compiled]))
    output = run_bench(tmp_path, script, "4")
    for batch, rate in [(32, "0.29"), (64, "0.00"), (128, "-"), (256, "0.002")]:
        assert f"| {batch} | {rate} | out of memory | 1.0 |" in output


@pytest.mark.parametrize("case, expected", [
    ("complete", "fits"), ("skipped", "incomplete"), ("absent", "not run"), ("wrong_cap", "cap mismatch"),
    ("reader_oom", "OUT OF MEMORY"), ("volume_oom", "OUT OF MEMORY"), ("report_oom", "OUT OF MEMORY"),
])
def test_memory_summary(tmp_path, node, case, expected):
    script, work = node
    peak = dict(maps=1, gpu_peak_reserved_mb=1024, gpu_peak_allocated_mb=512)
    free = dict(label="fast", readers={"hecate": peak})
    save(work / "bench/mem/bench.json", dict(configs=[free]))
    save(work / "bench/mem_b16/bench.json", dict(configs=[free]))
    save(work / "bench/mem_cap_b16/bench.json", dict(max_gpu_mem_gb=22, configs=[free]))
    entry = dict(label="fast", readers={"hecate": dict(maps=1)})
    report = dict(max_gpu_mem_gb=22, configs=[entry])
    if case == "skipped":
        entry["readers"]["hecate"]["maps"] = 0
    elif case == "absent":
        entry["readers"].clear()
    elif case == "wrong_cap":
        report["max_gpu_mem_gb"] = 23
    elif case == "reader_oom":
        entry["readers"]["hecate"] = dict(maps=0, oom=True)
    elif case == "volume_oom":
        entry.update(readers={}, error="out of memory loading the surface volume")
    elif case == "report_oom":
        report.update(configs=[], error="out of memory preparing the surface volume")
    save(work / "bench/mem_cap/bench.json", report)
    output = run_bench(tmp_path, script, "5")
    assert f"| hecate | fast | 1.00 | 0.50 | {expected} |" in output
    assert "| hecate | fast --batch 16 | 1.00 | 0.50 | fits |" in output


@pytest.mark.parametrize("case", ["no_maps", "stale", "missing", "completed", "other_exit"])
def test_failed_memory_trial(tmp_path, node, case):
    script, work = node
    report = work / "bench/mem_cap/bench.json"
    if case == "stale":
        save(report, dict(max_gpu_mem_gb=22, configs=[], error="out of memory preparing the surface volume"))
    elif case == "no_maps":
        save(report, dict(max_gpu_mem_gb=22, configs=[dict(label="fast", readers={"hecate": dict(maps=1)})]))
    taskset = tmp_path / "taskset"
    taskset.write_text("""#!/bin/sh
while [ "$#" -gt 0 ] && [ "$1" != --out ]; do shift; done
case "$2" in
    */mem_cap)
        mkdir -p "$2"
        if [ "$CASE" = completed ]; then
            echo '{"configs": [{"label": "fast", "readers": {"hecate": {"maps": 1}}}]}' > "$2/bench.json"
        elif [ "$CASE" = no_maps ] || [ "$CASE" = other_exit ]; then
            echo '{"configs": [], "max_gpu_mem_gb": 22, "error": "out of memory preparing volume"}' > "$2/bench.json"
        fi
        if [ "$CASE" = other_exit ]; then exit 2; fi
        exit 1 ;;
    */mem_cap_b16) echo "batch 16 attempted" ;;
esac
""")
    taskset.chmod(0o755)
    env = dict(os.environ, INKSWEEP_ROOT=str(tmp_path), STEPS="5", DURABLE_DIR="", MEM_CAP_GB="22",
               PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], CASE=case)
    run = subprocess.run(["bash", str(script)], env=env, text=True, stdout=subprocess.PIPE)
    assert run.returncode == (2 if case == "other_exit" else 1)
    assert ("batch 16 attempted" in run.stdout) == (case == "no_maps")
    assert ("OUT OF MEMORY" in run.stdout) == (case == "no_maps")
    assert ("no durable copy" in run.stdout) == (case == "no_maps")
