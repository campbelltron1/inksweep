"""``inksweep bench``: wall time, tiles/s and peak GPU memory per reader and mode on one surface volume (or a crop).

The report includes the selected device. Each configuration runs every reader at the given depths in a fresh output
folder. The first map of each reader is reported separately (it includes cuDNN autotuning and, with ``--compile``, compilation), the rest give the steady
state. Reference timings (``timings.tsv`` of the recipe's ``run_depth_sweep.sh``: model, d, seconds, rc; one job =
both orientations of one depth) can be passed to report speedups against the reference pipeline when both runs
cover all requested depths.

Peak GPU memory is the largest per-map peak of PyTorch's caching allocator (``gpu_peak_reserved_mb``, what it held
from the driver; ``gpu_peak_allocated_mb``, what tensors used), the surface volume and the weights included. With
``max_gpu_mem_gb`` the allocator is capped to emulate a smaller card; a reader that runs out of memory is recorded as
such and the benchmark goes on. If preparing the input surface exhausts memory, the report records the failure
before any configurations are run.

With ``profile`` each map's time is split into the stages of :class:`inksweep.sweep.StageTimer` (read, schedule,
normalise, forward, blend, storage), with CUDA or MPS synchronisation at every stage boundary on those devices.
Profiling is off by default. Run without profiling to measure throughput.
"""
from __future__ import annotations

import csv
import math
import shutil
import stat
import time
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Optional, Sequence
from unicodedata import normalize

import numpy as np
import torch

from . import io as iox
from .compare import REFERENCE_KEYS
from .readers.spec import ReaderSpec
from .runner import PEAK_KEYS, make_specs, resolve_checkpoints, validate_unique_reader_names
from .sweep import MapRecord, StageTimer, Sweep, SweepConfig, empty_cache, format_tile_rate, tile_rate
from .tiling import centre_out


def crop_surface(surface: iox.SurfaceVolume, rows: Optional[tuple[int, int]],
                 cols: Optional[tuple[int, int]]) -> iox.SurfaceVolume:
    if rows is None and cols is None:
        return surface
    data = surface.read(rows=rows, cols=cols)
    return iox.SurfaceVolume(path=surface.path, name=surface.name + "_crop", layers=data, kind="crop",
                             voxel_size_um=surface.voxel_size_um, meta=dict(surface.meta, crop=dict(rows=rows,
                                                                                                    cols=cols)))


def reference_seconds(tsv: str | Path) -> dict[str, dict[int, float]]:
    """Read positive, finite durations for successful jobs from a ``run_depth_sweep.sh`` timings file."""
    out: dict[str, dict[int, float]] = {}
    with open(tsv) as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 4 or row[3] != "0":
                continue
            try:
                depth = int(row[1])
                seconds = float(row[2])
            except ValueError:
                continue
            if math.isfinite(seconds) and seconds > 0:
                out.setdefault(row[0], {})[depth] = seconds
    return out


def is_out_of_memory(exc: BaseException) -> bool:
    """Recognize memory exhaustion from Python and the PyTorch allocators."""
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if isinstance(exc, MemoryError) or (oom is not None and isinstance(exc, oom)):
        return True
    message = str(exc).lower()
    if "out of memory" in message:
        return True
    if not isinstance(exc, RuntimeError):
        return False
    return (
        "defaultcpuallocator: not enough memory: you tried to allocate " in message
        or ("defaultcpuallocator: can't allocate memory: you tried to allocate " in message
            and "error code 12 (" in message)  # ENOMEM on macOS and Linux
    )


def _first_line(exc: BaseException, limit: int = 200) -> str:
    text = str(exc).strip().splitlines()
    return (text[0] if text else type(exc).__name__)[:limit]


def summarise_reader(recs: Sequence[MapRecord], load_s: float) -> dict:
    """Timing and memory summary of one reader's maps (the first map apart: autotuning, compilation)."""
    secs = [r.seconds for r in recs]
    tiles = [r.tiles for r in recs]
    steady = secs[1:] if len(secs) > 1 else secs
    steady_tiles = tiles[1:] if len(tiles) > 1 else tiles
    out = dict(load_s=round(load_s, 2), maps=len(recs), first_map_s=secs[0] if secs else None,
               seconds_per_map=float(np.mean(steady)) if steady else None,
               tiles_per_map=float(np.mean(tiles)) if tiles else None,
               tiles_per_s=tile_rate(sum(steady_tiles), sum(steady)),
               total_s=round(sum(secs) + load_s, 2))
    for k in PEAK_KEYS:
        vals = [getattr(r, k) for r in recs if getattr(r, k) is not None]
        out[k] = max(vals) if vals else None
    prof = summarise_profile(recs)
    if prof is not None:
        out["profile"] = prof
    return out


def summarise_profile(recs: Sequence[MapRecord]) -> Optional[dict]:
    """Mean stage times of the steady maps (all but the first): seconds and share per map, calls per map, the time
    per forward call, and the map time no stage accounts for (``other_s``)."""
    timed = [r for r in recs if r.profile]
    if not timed:
        return None
    steady = timed[1:] if len(timed) > 1 else timed
    n = len(steady)
    per_map = sum(r.seconds for r in steady) / n
    seconds = {s: sum(r.profile["seconds"].get(s, 0.0) for r in steady) / n for s in StageTimer.STAGES}
    calls = {s: sum(r.profile["calls"].get(s, 0) for r in steady) / n for s in StageTimer.STAGES}
    return dict(maps=n, seconds_per_map=per_map, seconds=seconds, calls_per_map=calls,
                share={s: (seconds[s] / per_map if per_map > 0 else None) for s in StageTimer.STAGES},
                other_s=per_map - sum(seconds.values()),
                ms_per_forward=(1000.0 * seconds["forward"] / calls["forward"]) if calls["forward"] else None,
                tiles_per_s=tile_rate(sum(r.tiles for r in steady), sum(r.seconds for r in steady)))


def _benchmark_sweep_config(conf: dict, depths: Sequence[int], orientations: Sequence[str],
                            phases: Sequence[tuple[int, int]], max_gpu_mem_gb: Optional[float]) -> SweepConfig:
    merge = "none" if len(phases) == 1 else "mean"
    cfg = SweepConfig(depths=list(depths), orientations=tuple(orientations), reading="reverse",
                      phases=tuple(tuple(p) for p in phases), phase_merge=merge, mode=conf["mode"],
                      precision=conf.get("precision", "reference"), batch=conf.get("batch"),
                      compile=bool(conf.get("compile", False)), cuda_graphs=bool(conf.get("cuda_graphs", False)),
                      keep_raw=True, max_gpu_mem_gb=max_gpu_mem_gb)
    cfg.validate()
    if not cfg.orientations:
        raise ValueError("a benchmark requires at least one orientation")
    return cfg


def bench_config(surface: iox.SurfaceVolume, specs: Sequence[ReaderSpec], paths: dict, conf: dict,
                 out: str | Path, *, depths: Sequence[int], orientations: Sequence[str] = ("reverse",),
                 phases: Sequence[tuple[int, int]] = ((0, 0),), device: str = "cuda",
                 max_gpu_mem_gb: Optional[float] = None, profile: bool = False) -> dict:
    """One configuration (``conf``: mode, precision, batch, compile, cuda_graphs, label) over every reader."""
    validate_unique_reader_names(specs)
    cfg = _benchmark_sweep_config(conf, depths, orientations, phases, max_gpu_mem_gb)
    sweep_device = torch.device(device)
    cfg.validate_backend(sweep_device.type)
    out = Path(out)
    keys, _ = _benchmark_path_keys(out)
    if surface.path is not None:
        _check_surface_cleanup(out, keys, _input_path_keys(surface.path))
    _check_checkpoint_cleanup(out, keys, _checkpoint_path_keys(paths))
    return _run_bench_config(surface, specs, paths, conf, out, cfg, sweep_device, profile)


def _check_reader_output_aliases(specs: Sequence[ReaderSpec], directory: Path) -> None:
    if len(specs) < 2:
        return
    # Probe on the output filesystem so the check follows its case and Unicode rules.
    while not directory.is_dir():
        directory = directory.parent
    with TemporaryDirectory(prefix=".bench-readers-", dir=directory) as probe:
        for spec in specs:
            name = spec.name
            if Path(name).name != name or name in ("", ".."):
                raise ValueError(f"invalid benchmark reader output name: {name!r}")
            try:
                (Path(probe) / name).mkdir()
            except FileExistsError as exc:
                raise ValueError(f"aliased benchmark reader output: {name!r}") from exc


def _run_bench_config(surface: iox.SurfaceVolume, specs: Sequence[ReaderSpec], paths: dict, conf: dict,
                      out: Path, cfg: SweepConfig, device: torch.device, profile: bool) -> dict:
    reader_checkpoints = [(spec, paths[spec.name]) for spec in specs]
    existing = _existing_output_directory(out)
    _check_reader_output_aliases(specs, out.parent)
    if not existing:
        return _measure_bench_config(surface, reader_checkpoints, conf, out, cfg, device, profile)

    # Stage on the same filesystem and keep the prior output until a map completes.
    staging = Path(mkdtemp(prefix=".bench-", dir=out.parent))
    fresh = staging / "fresh"
    previous = staging / "previous"
    published = False
    try:
        entry = _measure_bench_config(surface, reader_checkpoints, conf, fresh, cfg, device, profile)
        if any(row["maps"] for row in entry["readers"].values()):
            out.rename(previous)
            try:
                fresh.rename(out)
            except BaseException:
                previous.rename(out)
                raise
            published = True
        return entry
    finally:
        # Keep the backup available if even the rollback failed.
        if published or not previous.exists():
            shutil.rmtree(staging)


def _measure_bench_config(surface: iox.SurfaceVolume, reader_checkpoints: Sequence[tuple[ReaderSpec, object]],
                          conf: dict, out: Path, cfg: SweepConfig, device: torch.device, profile: bool) -> dict:
    label = conf.get("label") or conf["mode"]
    t0 = time.time()
    entry: dict = dict(label=label, config=conf, readers={})
    try:
        sweep = Sweep(surface, out, cfg, device=device, profile=profile)
    except Exception as exc:
        if not is_out_of_memory(exc):
            raise
        empty_cache(device)
        entry.update(error=f"out of memory loading the surface volume: {_first_line(exc)}",
                     wall_s=round(time.time() - t0, 2))
        return entry
    cache_device = sweep.device
    entry["volume_to_gpu_s"] = round(sweep.load_seconds, 3)
    for spec, checkpoint_files in reader_checkpoints:
        tl = time.time()
        module = None
        recs: list[MapRecord] = []
        load_s = None
        error = None
        try:
            module = sweep.prepare_module(spec, spec.load(checkpoint_files, sweep.device))
            load_s = time.time() - tl
            sweep.run_reader(spec, checkpoint_files, module=module, on_map=recs.append)
        except Exception as exc:
            if not is_out_of_memory(exc):
                raise
            error = _first_line(exc)
            if load_s is None:
                load_s = time.time() - tl
        finally:
            module = None
            sweep._graphs.clear()
            empty_cache(cache_device)
        row = summarise_reader(recs, load_s)
        if error is not None:
            # The benchmark writes both TIFFs before the completion marker. An allocation
            # failure between writes can leave files that are absent from the report.
            completed = {(rec.side, rec.depth) for rec in recs}
            depths = centre_out(cfg.depths)
            for orientation in cfg.orientations:
                side = cfg.side(orientation)
                for depth in depths:
                    if (side, depth) not in completed:
                        sweep.raw_path(spec, side, depth).unlink(missing_ok=True)
                        sweep.map_path(spec, side, depth).unlink(missing_ok=True)
                        sweep.done_path(spec, side, depth).unlink(missing_ok=True)
            row.update(oom=True, error=error)
        entry["readers"][spec.name] = row
    entry["wall_s"] = round(time.time() - t0, 2)
    del sweep
    empty_cache(cache_device)
    return entry


_OutputKey = Path | tuple[int, int]


def _path_keys(path: Path) -> set[_OutputKey]:
    try:
        info = path.stat()
    except FileNotFoundError:
        return {path}
    return {path, (info.st_dev, info.st_ino)}


def _benchmark_path_keys(path: Path, *, entries: Optional[set[Path]] = None
                         ) -> tuple[set[_OutputKey], set[_OutputKey]]:
    parents: set[Path] = set()
    following: set[Path] = set()

    def resolve_parts(directory: Path, parts: tuple[str, ...]) -> Path:
        for part in parts:
            parents.add(directory)
            if part == "..":
                directory = directory.parent
                continue
            candidate = directory / part
            if entries is not None:
                entries.add(candidate)
            if not candidate.is_symlink():
                directory = candidate
                continue
            if candidate in following:
                raise ValueError(f"symlink loop in benchmark path: {path}")
            following.add(candidate)
            target = directory / candidate.readlink()
            directory = resolve_parts(Path(target.anchor), target.parts[1:])
            following.remove(candidate)
        return directory

    # Record directories traversed inside symlink targets as well as the final
    # ancestors. Cleanup of one of those directories can break another output.
    absolute = path.absolute()
    resolved = resolve_parts(Path(absolute.anchor), absolute.parts[1:])
    parents.update(resolved.parents)
    ancestors = {key for parent in parents for key in _path_keys(parent)}
    return _path_keys(resolved), ancestors


def _input_path_keys(path: Path) -> set[_OutputKey]:
    keys, parents = _benchmark_path_keys(path)
    return keys | parents


def _future_entries_alias(entry: Path, destination: Path) -> bool:
    # Mirror the missing suffixes on the destination filesystem. The existing
    # directories can have different spellings or be reached through symlinks.
    def split_missing(path: Path) -> tuple[Path, Path]:
        directory = path.parent
        while not directory.is_dir():
            directory = directory.parent
        return directory, path.relative_to(directory)

    entry_base, entry_suffix = split_missing(entry)
    dest_base, dest_suffix = split_missing(destination)
    if len(entry_suffix.parts) != len(dest_suffix.parts) or not entry_base.samefile(dest_base):
        return False
    with TemporaryDirectory(prefix=".bench-report-", dir=dest_base) as probe:
        (Path(probe) / entry_suffix).mkdir(parents=True)
        return (Path(probe) / dest_suffix).is_dir()


def _check_report_publication(reports: Sequence[Path], source: Path, description: str, *,
                              source_will_be_created: bool = False) -> None:
    if not reports:
        return
    entries: set[Path] = set()
    _benchmark_path_keys(source, entries=entries)
    for report in reports:
        # Atomic publication replaces the final entry itself, including a symlink.
        destination = report.parent.resolve() / report.name
        name = normalize("NFD", destination.name).casefold()
        for entry in entries:
            if normalize("NFD", entry.name).casefold() != name:
                continue
            try:
                if entry.parent != destination.parent and not entry.parent.samefile(destination.parent):
                    continue
                if entry.name != destination.name:
                    entry_info, destination_info = entry.lstat(), destination.lstat()
                    if (entry_info.st_dev, entry_info.st_ino) != (destination_info.st_dev, destination_info.st_ino):
                        continue
                    names = {path.name for path in destination.parent.iterdir()}
                    if entry.name in names and destination.name in names:
                        continue  # Distinct hard links on a case-sensitive filesystem.
            except FileNotFoundError:
                if not source_will_be_created or not _future_entries_alias(entry, destination):
                    continue
            raise ValueError(f"benchmark report would replace {description}: {report}")


def _check_surface_cleanup(path: Path, output_keys: set[_OutputKey], surface_keys: set[_OutputKey]) -> None:
    if output_keys & surface_keys:
        raise ValueError(f"benchmark output directory would remove the input surface: {path}")


def _checkpoint_path_keys(paths: dict) -> set[_OutputKey]:
    return {key for files in paths.values() for filename in files or ()
            for key in _input_path_keys(Path(filename))}


def _check_checkpoint_cleanup(path: Path, output_keys: set[_OutputKey], checkpoint_keys: set[_OutputKey]) -> None:
    if output_keys & checkpoint_keys:
        raise ValueError(f"benchmark output directory would remove a reader checkpoint: {path}")


def _check_reference_cleanup(path: Path, output_keys: set[_OutputKey], reference_keys: set[_OutputKey]) -> None:
    if output_keys & reference_keys:
        raise ValueError(f"benchmark output directory would remove the reference TSV: {path}")


def _existing_output_directory(path: Path) -> bool:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        # mkdir can create missing ancestors, but cannot replace a dangling symlink.
        for parent in path.absolute().parents:
            if parent.is_dir():
                break
            if parent.is_symlink():
                raise ValueError(f"benchmark output parent must resolve to a directory: {parent}")
        return False
    if not stat.S_ISDIR(mode):
        raise ValueError(f"benchmark output must be a directory or absent: {path}")
    return True


def _future_output_overlap(first: set[_OutputKey], second: set[_OutputKey]) -> bool:
    for entry in first:
        if not isinstance(entry, Path):
            continue
        name = normalize("NFD", entry.name).casefold()
        for other in second:
            if not isinstance(other, Path) or normalize("NFD", other.name).casefold() != name:
                continue
            # Existing aliases already share an inode; probe only planned entries.
            if not entry.exists() and not other.exists() and _future_entries_alias(entry, other):
                return True
    return False


def _check_benchmark_output(path: Path, keys: set[_OutputKey], parents: set[_OutputKey],
                            outputs: set[_OutputKey], ancestors: set[_OutputKey], *,
                            check_future: bool = False) -> None:
    if keys & outputs or (check_future and _future_output_overlap(keys, outputs)):
        raise ValueError(f"duplicate benchmark output directory: {path}")
    if keys & ancestors or parents & outputs or (
        check_future and (_future_output_overlap(keys, ancestors) or _future_output_overlap(parents, outputs))
    ):
        raise ValueError(f"nested benchmark output directory: {path}")


def bench(surface_path: str, readers: Sequence[str], depths: Sequence[int], configs: Sequence[dict],
          out_dir: str, *, ckpt_dir: str, download: bool = True, device: str = "cuda",
          rows: Optional[tuple[int, int]] = None, cols: Optional[tuple[int, int]] = None,
          voxel_um: Optional[float] = None, orientations: Sequence[str] = ("reverse",),
          phases: Sequence[tuple[int, int]] = ((0, 0),), reference_tsv: Optional[str] = None,
          plugins: Sequence[str] = (), max_gpu_mem_gb: Optional[float] = None, profile: bool = False,
          report_paths: Sequence[Path] = ()) -> dict:
    if not readers:
        raise ValueError("at least one benchmark reader is required")
    seen_readers: set[str] = set()
    for reader in readers:
        if reader in seen_readers:
            raise ValueError(f"duplicate benchmark reader: {reader!r}")
        seen_readers.add(reader)
    if not configs:
        raise ValueError("at least one benchmark configuration is required")
    config_dirs = []
    for conf in configs:
        label = Path(conf.get("label") or conf["mode"])
        if label.anchor or not label.parts or ".." in label.parts:
            raise ValueError(f"benchmark label must be a relative subdirectory: {label}")
        config_dirs.append(Path(out_dir) / label)
    output_keys: set[_OutputKey] = set()
    ancestor_keys: set[_OutputKey] = set()
    _check_report_publication(report_paths, Path(surface_path), "the input surface")
    if reference_tsv:
        _check_report_publication(report_paths, Path(reference_tsv), "the reference TSV")
    surface_keys = _input_path_keys(Path(surface_path))
    reference_keys = _input_path_keys(Path(reference_tsv)) if reference_tsv else set()
    for config_dir in config_dirs:
        _check_report_publication(report_paths, config_dir, "a configuration directory",
                                  source_will_be_created=True)
        keys, parents = _benchmark_path_keys(config_dir)
        _check_benchmark_output(config_dir, keys, parents, output_keys, ancestor_keys, check_future=True)
        _check_surface_cleanup(config_dir, keys, surface_keys)
        _check_reference_cleanup(config_dir, keys, reference_keys)
        _existing_output_directory(config_dir)
        output_keys.update(keys)
        ancestor_keys.update(parents)

    sweep_configs = [
        _benchmark_sweep_config(conf, depths, orientations, phases, max_gpu_mem_gb) for conf in configs
    ]
    sweep_device = torch.device(device)
    for cfg in sweep_configs:
        cfg.validate_backend(sweep_device.type)
    ref = reference_seconds(reference_tsv) if reference_tsv else None
    report: dict = dict(depths=list(depths), orientations=list(orientations), phases=[list(p) for p in phases],
                        device=str(device), max_gpu_mem_gb=max_gpu_mem_gb, profile=bool(profile), configs=[])
    specs = make_specs(readers, plugins)
    try:
        surface = crop_surface(iox.open_surface(surface_path, voxel_size_um=voxel_um), rows, cols)
    except (MemoryError, RuntimeError) as exc:
        if not is_out_of_memory(exc):
            raise
        report.update(surface=Path(surface_path).name, shape=None,
                      error=f"out of memory preparing the surface volume: {_first_line(exc)}")
        return report
    report.update(surface=surface.name, shape=list(surface.shape))
    paths, _ = resolve_checkpoints(specs, ckpt_dir, download)
    for files in paths.values():
        for filename in files or ():
            _check_report_publication(report_paths, Path(filename), "a reader checkpoint")
    checkpoint_keys = _checkpoint_path_keys(paths)
    for config_dir in config_dirs:
        keys, _ = _benchmark_path_keys(config_dir)
        _check_checkpoint_cleanup(config_dir, keys, checkpoint_keys)
    output_keys.clear()
    ancestor_keys.clear()
    for conf, config_dir, cfg in zip(configs, config_dirs, sweep_configs):
        # A previous sweep can create a filesystem alias that did not exist at preflight.
        keys, parents = _benchmark_path_keys(config_dir)
        _check_benchmark_output(config_dir, keys, parents, output_keys, ancestor_keys)
        _check_surface_cleanup(config_dir, keys, surface_keys)
        _check_reference_cleanup(config_dir, keys, reference_keys)
        _check_checkpoint_cleanup(config_dir, keys, checkpoint_keys)
        report["configs"].append(
            _run_bench_config(surface, specs, paths, conf, config_dir, cfg, sweep_device, profile)
        )
        keys, parents = _benchmark_path_keys(config_dir)
        output_keys.update(keys)
        ancestor_keys.update(parents)
    if ref is not None:
        requested_depths = centre_out(depths)
        expected_maps = len(requested_depths) * len(orientations)
        report["reference"] = {}
        for spec in specs:
            key = REFERENCE_KEYS.get(spec.name, spec.name)
            if key in ref:
                vals = [ref[key][d] for d in requested_depths if d in ref[key]]
                if vals:
                    # one reference job runs both orientations of a depth
                    per_map = float(np.mean(vals)) / 2.0
                    report["reference"][spec.name] = dict(seconds_per_map=per_map, jobs=len(vals))
                    if len(vals) != len(requested_depths):
                        continue
                    for entry in report["configs"]:
                        r = entry["readers"].get(spec.name)
                        if r and r["maps"] == expected_maps and not r.get("oom") and r.get("seconds_per_map"):
                            r["speedup_vs_reference"] = round(per_map / r["seconds_per_map"], 2)
    return report


def _gib(mb: Optional[float]) -> str:
    return "-" if mb is None else f"{mb / 1024:.1f}"


def markdown(report: dict) -> str:
    shape = report["shape"] if report["shape"] is not None else "(shape unavailable)"
    head = f"surface {report['surface']} {shape}, depths {report['depths']}"
    if report.get("device"):
        head += f", device {report['device']}"
    if report.get("max_gpu_mem_gb"):
        head += f", CUDA allocator capped at {report['max_gpu_mem_gb']:g} GiB"
    if report.get("error"):
        return f"{head}\n\n{report['error']}"
    lines = [head, "",
             "| config | reader | s/map | tiles/map | tiles/s | first map s | load s | peak GPU GiB (reserved) | "
             "speedup vs reference |",
             "|---|---|---|---|---|---|---|---|---|"]
    for entry in report["configs"]:
        if entry.get("error"):
            lines.append(f"| {entry['label']} | all | {entry['error']} | - | - | - | - | - | - |")
            continue
        for name, r in entry["readers"].items():
            spm = r.get("seconds_per_map")
            tps = r.get("tiles_per_s")
            if r.get("oom") and not r.get("maps"):
                lines.append(f"| {entry['label']} | {name} | out of memory | - | - | - | {r['load_s']:.1f} | "
                             "- | - |")
            elif spm is not None:
                if r.get("oom"):
                    count = r["maps"]
                    name += f" (out of memory after {count} {'map' if count == 1 else 'maps'})"
                lines.append(f"| {entry['label']} | {name} | {spm:.2f} | {r.get('tiles_per_map') or 0:.0f} | "
                             f"{format_tile_rate(tps)} | {r.get('first_map_s') or 0:.2f} | {r['load_s']:.1f} | "
                             f"{_gib(r.get('gpu_peak_reserved_mb'))} | {r.get('speedup_vs_reference', '-')} |")
            else:
                lines.append(f"| {entry['label']} | {name} | - | - | - | - | {r['load_s']:.1f} | "
                             f"{_gib(r.get('gpu_peak_reserved_mb'))} | - |")
    prof = profile_markdown(report)
    return "\n".join(lines) + ("\n\n" + prof if prof else "")


def profile_markdown(report: dict) -> str:
    """The stage split of a profiled benchmark: seconds per map and share of the map time, per stage."""
    rows = [(e["label"], name, r["profile"]) for e in report["configs"] for name, r in e.get("readers", {}).items()
            if r.get("profile")]
    if not rows:
        return ""
    stages = StageTimer.STAGES
    lines = ["stage split per map, steady maps (run without --profile to measure throughput)", "",
             "| config | reader | s/map | " + " | ".join(stages) + " | other | forward calls/map | ms/forward | "
             "tiles/s (profiled) |",
             "|" + "---|" * (len(stages) + 7)]
    for label, name, p in rows:
        cells = [f"{p['seconds'][s]:.3f} ({100 * p['share'][s]:.0f} %)" if p["share"][s] is not None
                 else f"{p['seconds'][s]:.3f}" for s in stages]
        ms = "-" if p.get("ms_per_forward") is None else f"{p['ms_per_forward']:.2f}"
        lines.append(f"| {label} | {name} | {p['seconds_per_map']:.3f} | " + " | ".join(cells) +
                     f" | {p['other_s']:.3f} | {p['calls_per_map']['forward']:.0f} | {ms} | "
                     f"{format_tile_rate(p['tiles_per_s'])} |")
    return "\n".join(lines)
