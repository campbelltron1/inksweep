#!/bin/bash
# run_inksweep_bench.sh - speed of the reference chain against inksweep exact and fast mode, same GPU, same work;
# inksweep's GPU memory.
#
#   GPUS=0 CPUS=0-11 [STEPS="1 2 3 4 5"] [MEM_CAP_GB=22] bash node/run_inksweep_bench.sh
#
# 1 full sweep (PHerc. 343: 4 models x 31 depths x 2 orientations x 2 tile phases): the wall time of
#   run_inksweep_reference.sh (timing.json, every $DATA/pherc0343/reference*/) against the wall time of
#   run_inksweep_343.sh in exact and fast mode (ink.json); all must have run on the same GPU type with the same pinning.
# 2 per-map throughput on a 2048 x 2048 crop at d = 0 (reading side, one phase): inksweep bench with exact, fast and
#   fast + torch.compile; seconds per map and tiles per second per reader.
# 3 where the time goes, on the same crop at d = -1..+1: inksweep bench --profile (read, schedule, normalise, forward,
#   blend, storage per map; CUDA-synchronised, so shares count, not the profiled tiles/s)
# 4 Hecate in fast mode at batches 32 (the default), 64, 128 and 256 on the crop, unprofiled: is it launch-bound?
# 5 GPU memory on the full render at d = +1 with both tile phases: the peak per reader in exact mode, fast mode and
#   fast mode with --batch 16, then the same capped at MEM_CAP_GB GiB (--max-gpu-mem-gb: a 24 GB card emulated).
# STEPS selects steps (default: all).
# Prints: SPEEDUP exact / fast against each reference, the per-reader tables, and the memory summary (peak reserved
# GiB per reader and configuration; "fits" / "OUT OF MEMORY" under the cap).
set -euo pipefail
source "$(dirname "$0")/common.sh"
log_to run_inksweep_bench
require_ready
N=concat_w047-w048_R5B2_z9500-11000
W=$DATA/pherc0343
B=$W/bench
READERS=dnative,hecate,ink9_s42,ink9_s43
STEPS=${STEPS:-1 2 3 4 5}
CROP=(--rows 256:2304 --cols 2048:4096)
MEM_CAP_GB=${MEM_CAP_GB:-22}
mkdir -p "$B"
want() { [[ " $STEPS " == *" $1 "* ]]; }

if want 1; then
echo "-- 1 full sweep against the reference"
"$PY" - "$W" "$READERS" <<'EOF'
import json, math, sys
from itertools import product
from pathlib import Path

w = Path(sys.argv[1])
expected = set(product(sys.argv[2].split(","), range(-15, 16), ("forward", "reverse")))


def timed(t):
    return all(type(v) in (int, float) and math.isfinite(v) and v > 0
               for v in (t.get("sweep_wall_s"), t.get("total_s")))


def complete_reference(ref):
    # Each reference job covers both orientations of one reader at one depth.
    # Older timing.json files only recorded counts, without model/depth coverage.
    return (ref.get("depths") == [-15, 15] and timed(ref) and
            all(ref.get(p, {}).get("failed") == 0 and ref[p].get("jobs") == len(expected) // 2
                and ref[p].get("complete", True) is True
                for p in ("plain", "padded")))


refs = {p.parent.name: json.load(open(p)) for p in sorted(w.glob("reference*/timing.json"))}
for name, ref in refs.items():
    failures = [ref.get(p, {}).get("failed") for p in ("plain", "padded")]
    failed = sum(failures) if None not in failures else "unknown"
    print(f"{name}: sweep wall {ref.get('sweep_wall_s')} s (plain {ref.get('sweep_plain_s')} s + padded "
          f"{ref.get('sweep_padded_s')} s) for depths {ref.get('depths')} (P_VILLA={ref.get('p_villa')}, "
          f"P_HEC={ref.get('p_hec')}), total with merge/ensemble/image {ref.get('total_s')} s, failed jobs {failed}")

rows = []
for mode in ("exact", "fast"):
    p = w / f"run_{mode}" / "ink.json"
    if not p.is_file():
        continue
    j = json.load(open(p))
    t, cfg = j["timings"], j.get("settings", {})
    maps = [(m["reader"], m["depth"], m["orientation"]) for m in j["maps"]
            if not m.get("skipped") and not m.get("resumed")]
    tps = {r: v["tiles"] / v["seconds"] if v["seconds"] > 0 else None for r, v in t["per_reader"].items()}
    sweep, total, gpu = t.get("sweep_wall_s"), t.get("total_s"), j["software"].get("gpu")
    rows.append(dict(mode=mode, sweep_wall_s=sweep, total_s=total, maps=len(maps), gpu=gpu, tiles_per_s=tps))
    print(f"inksweep {mode}: sweep wall {sweep} s, total {total} s, {len(maps)} computed maps, gpu {gpu}, tiles/s {tps}")
    if (len(maps) != len(j["maps"]) or len(maps) != len(expected) or set(maps) != expected or
            cfg.get("mode") != mode or cfg.get("phases") != [[0, 0], [40, 200]] or
            cfg.get("phase_merge") != "select" or not timed(t)):
        print("  No comparison: need a complete, freshly timed two-phase sweep")
        continue
    for name, ref in refs.items():
        if not complete_reference(ref):
            print(f"  No comparison with {name}: check reference depths, jobs and timings")
            continue
        print(f"  SPEEDUP vs {name}: sweep {ref['sweep_wall_s'] / sweep:.2f}x, total {ref['total_s'] / total:.2f}x")
json.dump(dict(reference=refs.get("reference"), references=refs, inksweep=rows),
          open(w / "bench" / "full_sweep.json", "w"), indent=1)
EOF
fi

if want 2; then
echo "-- 2 per-map throughput on a crop"
pinned "$IS" bench "$W/sv" --out "$B/crop" --readers "$READERS" --depths 0 "${CROP[@]}" \
    --configs exact,fast,fast-compile --ckpt-dir "$CKPT" --no-download
fi

if want 3; then
echo "-- 3 stage profile on the crop (CUDA-synchronised timers)"
pinned "$IS" bench "$W/sv" --out "$B/profile" --readers "$READERS" --depths=-1..1 "${CROP[@]}" \
    --configs exact,fast,fast-compile --profile --ckpt-dir "$CKPT" --no-download
fi

# Batch and memory trials are independent. A bench with no completed maps
# can return 1 after saving its report. Finish the tables and copy before
# propagating that status, but never continue on the strength of an old report.
bench_status=0
trial() {
  local out=$1 before="" rc=0
  shift
  if [[ -f $out/bench.json ]]; then
    before=$("$PY" -c 'import os, sys; s = os.stat(sys.argv[1]); print(s.st_ino, s.st_mtime_ns)' "$out/bench.json")
  fi
  pinned "$IS" bench "$W/sv" --out "$out" "$@" || rc=$?
  if (( rc == 0 )); then return 0; fi
  if (( rc != 1 )) || [[ ! -s $out/bench.json ]]; then return "$rc"; fi
  "$PY" - "$out/bench.json" "$before" <<'EOF'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
s = p.stat()
if f"{s.st_ino} {s.st_mtime_ns}" == sys.argv[2]:
    sys.exit(1)
report = json.loads(p.read_text())
if any(r["maps"] for e in report["configs"] for r in e["readers"].values()):
    sys.exit(1)
if not report.get("error") and not any(e.get("error") or e.get("readers") for e in report["configs"]):
    sys.exit(1)
EOF
  bench_status=$rc
}

if want 4; then
echo "-- 4 Hecate, fast mode, larger batches (unprofiled)"
for bs in 32 64 128 256; do
  trial "$B/hecate_b$bs" --readers hecate --depths=-1..1 "${CROP[@]}" \
      --configs fast,fast-compile --batch "$bs" --ckpt-dir "$CKPT" --no-download
done
"$PY" - "$B" <<'EOF'
import json, sys
from pathlib import Path
b = Path(sys.argv[1])


def tps(row):
    if row.get("oom") or "out of memory" in row.get("error", "").lower():
        return "out of memory"
    rate = row.get("tiles_per_s")
    if rate is None:
        return "-"
    return f"{rate:.2g}" if 0 < rate < 0.01 else f"{rate:.2f}"


print("| Hecate batch | fast tiles/s | fast-compile tiles/s | peak reserved GiB (fast) |")
print("|---|---|---|---|")
for bs in (32, 64, 128, 256):
    p = b / f"hecate_b{bs}" / "bench.json"
    if not p.is_file():
        continue
    report = json.load(open(p))
    cells = {e["label"]: e if e.get("error") else e["readers"].get("hecate", {}) for e in report["configs"]}
    f, c = cells.get("fast", report), cells.get("fast-compile", report)
    peak = f.get("gpu_peak_reserved_mb")
    gib = "-" if peak is None else f"{peak / 1024:.1f}"
    print(f"| {bs} | {tps(f)} | {tps(c)} | {gib} |")
EOF
fi

if want 5; then
echo "-- 5 GPU memory: full render, d = +1, both tile phases; then capped at $MEM_CAP_GB GiB (a 24 GB card emulated)"
MEMARGS=(--readers "$READERS" --depths 1 --phase 0,0 --phase 40,200 --ckpt-dir "$CKPT" --no-download)
trial "$B/mem" --configs exact,fast "${MEMARGS[@]}"
trial "$B/mem_b16" --configs fast --batch 16 "${MEMARGS[@]}"
trial "$B/mem_cap" --configs exact,fast --max-gpu-mem-gb "$MEM_CAP_GB" "${MEMARGS[@]}"
trial "$B/mem_cap_b16" --configs fast --batch 16 --max-gpu-mem-gb "$MEM_CAP_GB" \
    "${MEMARGS[@]}"
"$PY" - "$B" "$MEM_CAP_GB" "$READERS" <<'EOF'
import json, sys
from pathlib import Path
b, cap, readers = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")


def load(name):
    p = b / name / "bench.json"
    return json.load(open(p)) if p.is_file() else {}


def result(report, label, reader):
    # Loading the volume can fail before any reader (or even configuration) is recorded.
    if report.get("error"):
        return report
    entry = next((e for e in report.get("configs", []) if e["label"] == label), {})
    return entry if entry.get("error") else entry.get("readers", {}).get(reader, {})


def status(report, label, reader):
    row = result(report, label, reader)
    if not row:
        return "not run"
    if report.get("max_gpu_mem_gb") != float(cap):
        return "cap mismatch"
    if row.get("oom") or "out of memory" in row.get("error", "").lower():
        return "OUT OF MEMORY"
    if row.get("error"):
        return "error"
    # One depth and one orientation. The two phases merge into a single map.
    return "fits" if row.get("maps") == 1 else "incomplete"


def gib(mb):
    return "-" if mb is None else f"{mb / 1024:.2f}"


free, capped = load("mem"), load("mem_cap")
free16, capped16 = load("mem_b16"), load("mem_cap_b16")
v = free.get("shape")
print(f"surface volume on the GPU: {v} = {v[0] * v[1] * v[2] / 2**30:.2f} GiB" if v else free.get("error", "no volume shape recorded"))
print(f"| reader | configuration | peak reserved GiB | peak allocated GiB | under a {cap} GiB cap |")
print("|---|---|---|---|---|")
for reader in readers:
    for label, suffix, baseline, limited in [("exact", "", free, capped), ("fast", "", free, capped),
                                            ("fast", " --batch 16", free16, capped16)]:
        r = result(baseline, label, reader)
        res, alloc = gib(r.get("gpu_peak_reserved_mb")), gib(r.get("gpu_peak_allocated_mb"))
        fits = status(limited, label, reader)
        print(f"| {reader} | {label}{suffix} | {res} | {alloc} | {fits} |")
EOF
fi
durable_copy "$B" pherc0343/bench
exit "$bench_status"
