"""``inksweep run``: resolve readers and checkpoints, run the sweep (one or several GPUs), the ensemble, ``ink.json``."""
from __future__ import annotations

import logging
import os
import platform
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from . import __version__
from . import ensemble as ens
from . import io as iox
from .readers import builtin_readers, load_plugin
from .readers import checkpoints as ck
from .readers.spec import ReaderSpec
from .sweep import Sweep, SweepConfig, _CheckpointPaths, run_parallel

LOG = logging.getLogger("inksweep")


def make_specs(names: Sequence[str], plugins: Sequence[str] = (), overrides: Optional[dict] = None) -> list[ReaderSpec]:
    """Reader specs in the requested order (picklable entry point for the GPU workers)."""
    builtin = builtin_readers()
    plug = {s.name: s for s in (load_plugin(p) for p in plugins)}
    out = []
    for n in names:
        if n in plug:
            spec = plug[n]
        elif n in builtin:
            spec = builtin[n]
        else:
            raise KeyError(f"unknown reader {n!r}; built-in: {', '.join(sorted(builtin))}; plugins: {sorted(plug)}")
        changes = dict((overrides or {}).get(n, {}))
        if "tile" in changes and spec.family == "villa":    # rebuild: the normaliser depends on the tile size
            from .readers.villa import villa_reader

            o = spec.options
            spec = villa_reader(spec.name, spec.checkpoints, kind=o["payload"], members=o["members"],
                                tile=int(changes.pop("tile")), depth=spec.window_layers, tta_mirror=o["tta_mirror"],
                                citation=spec.citation, notes=spec.notes, preprocessing=o["preprocessing"])
        if changes:
            spec = spec.with_options(**changes)
        out.append(spec)
    validate_unique_reader_names(out)
    return out


def _worker_specs(names, plugins, overrides, plugin_hashes) -> list[ReaderSpec]:
    """Check the rebuilt specs before using them to plan or execute jobs."""
    specs = make_specs(names, plugins, overrides)
    for spec in specs:
        if spec._plugin_source_sha256 != plugin_hashes[spec.name]:
            raise ValueError(f"{spec.name}: plugin fingerprint changed after planning the sweep")
    return specs


def validate_unique_reader_names(specs: Sequence[ReaderSpec]) -> None:
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate reader names: {names}")


def resolve_checkpoints(specs: Sequence[ReaderSpec], ckpt_dir: str, download: bool,
                        explicit: Optional[dict] = None) -> tuple[dict, dict]:
    """Paths per reader (``explicit`` wins) and their records (pinned key, sha256 of the file actually used)."""
    paths, records = {}, {}
    explicit = explicit or {}
    for s in specs:
        if s.name in explicit:
            files = _CheckpointPaths(str(Path(p)) for p in explicit[s.name])
            records[s.name] = [dict(path=Path(f).name, sha256=ck.sha256_file(f), source="given on the command line")
                               for f in files]
        else:
            if not s.checkpoints:
                raise ValueError(f"{s.name}: no default checkpoint; pass --checkpoint {s.name}=PATH")
            # Populate missing entries first. Only new downloads need another digest after publication.
            for k in s.checkpoints:
                if k not in ck.REGISTRY or not ck.local_path(k, ckpt_dir).is_file():
                    ck.fetch(k, ckpt_dir, download)
            files = _CheckpointPaths(str(ck.local_path(k, ckpt_dir)) for k in s.checkpoints)
            for k in s.checkpoints:
                ck.fetch(k, ckpt_dir, download=False)
            records[s.name] = ck.record(s.checkpoints)
        files.check()
        paths[s.name] = files
    return paths, records


def software() -> dict:
    info: dict = dict(inksweep=__version__, python=platform.python_version(), platform=platform.platform())
    for mod in ("numpy", "torch", "cv2", "zarr", "tifffile", "scipy", "safetensors"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:
        pass
    try:
        import vesuvius

        from .doctor import villa_source

        src = villa_source(vesuvius.__file__)      # a villa git checkout, or pip's record of a git install
        info["villa_source"] = src["kind"]
        info["villa_checkout"] = src["where"]
        info["villa_commit"] = src["commit"]
    except Exception:
        info["villa_commit"] = None
    return info


PEAK_KEYS = ("gpu_peak_allocated_mb", "gpu_peak_reserved_mb")


def summarise_records(records: Sequence[dict]) -> dict:
    """Per reader: maps, tiles and seconds summed over its computed maps, and the largest per-map GPU memory peaks
    (MiB; ``None`` when not measured, e.g. on the CPU)."""
    per_reader: dict = {}
    for r in records:
        if r.get("skipped") or r.get("resumed"):
            continue
        d = per_reader.setdefault(r["reader"], dict(maps=0, tiles=0, seconds=0.0, **{k: None for k in PEAK_KEYS}))
        d["maps"] += 1
        d["tiles"] += r["tiles"]
        d["seconds"] = round(d["seconds"] + r["seconds"], 2)
        for k in PEAK_KEYS:
            v = r.get(k)
            if v is not None:
                d[k] = v if d[k] is None else max(d[k], v)
    return per_reader


def _ensemble_config(options: Optional[dict]) -> Optional[ens.EnsembleConfig]:
    if not options or not options.get("models"):
        return None
    models = list(options["models"])
    if len(set(models)) != len(models):
        raise ValueError(f"duplicate ensemble model in {models}")
    orientation = options.get("orientation", "reading")
    try:
        ens.parse_flip(orientation)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid ensemble orientation: {orientation!r}") from exc
    return ens.EnsembleConfig(models=models, stat_depths=list(options["stat_depths"]),
                              write_depths=list(options["write_depths"]), display_depth=int(options["display_depth"]),
                              orientation=orientation, area=options.get("area"), grey=options.get("grey", True))


def _check_preview(surface: iox.SurfaceVolume, cfg: ens.EnsembleConfig) -> None:
    """Only the display and write depths need CT planes. Statistics use reader maps."""
    mid = surface.n_layers // 2
    for depth in [cfg.display_depth, *cfg.write_depths]:
        if not -mid <= depth < surface.n_layers - mid:
            raise ValueError(f"{surface.name}: CT depth {depth} outside [{-mid}, {surface.n_layers - mid - 1}]")
    if cfg.area is not None:
        try:
            x0, y0, x1, y1 = cfg.area
            left, right, _ = slice(x0, x1).indices(surface.width)
            top, bottom, _ = slice(y0, y1).indices(surface.height)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"preview area {cfg.area} needs four integer coordinates") from exc
        if left >= right or top >= bottom:
            raise ValueError(f"preview area {cfg.area} is empty on a {surface.width}×{surface.height} surface")


def run(surface_path: str, out_dir: str, reader_names: Sequence[str], cfg: SweepConfig, *,
        plugins: Sequence[str] = (), ckpt_dir: str = "checkpoints", download: bool = True,
        devices: Sequence[str] = ("cuda",), phase_mask_spec: Optional[str] = None,
        voxel_um: Optional[float] = None, explicit_checkpoints: Optional[dict] = None,
        overrides: Optional[dict] = None, ensemble_cfg: Optional[dict] = None, command: str = "",
        name: Optional[str] = None) -> dict:
    """The whole run; returns the ``ink.json`` dict (also written to ``out_dir/ink.json``)."""
    cfg.validate()
    if phase_mask_spec is not None and cfg.phase_merge != "select":
        raise ValueError("a phase mask requires a select merge with two phases")
    if cfg.phase_merge == "select" and not phase_mask_spec:
        raise ValueError("a select merge needs a phase mask")
    if len(reader_names) == 0:
        raise ValueError("at least one sweep reader is required")
    if len(devices) == 0:
        raise ValueError("at least one sweep device is required")
    parsed_devices = []
    for device in devices:
        try:
            parsed_devices.append(torch.device(device))
        except RuntimeError as exc:
            raise ValueError(f"invalid sweep device {device!r}") from exc
    backends = {device.type for device in parsed_devices}
    if len(backends) > 1:
        raise ValueError("sweep devices must use the same backend")
    backend = backends.pop()
    if backend == "cuda" and len(parsed_devices) > 1:
        # Workers are spawned fresh, so an unindexed CUDA device starts at index 0.
        indices = {device.index if device.index is not None else 0 for device in parsed_devices}
        if len(indices) != len(parsed_devices):
            raise ValueError(f"duplicate CUDA sweep device in {list(devices)!r}")
    cfg.validate_backend(backend)
    ecfg = _ensemble_config(ensemble_cfg)
    t_start = time.time()
    specs = make_specs(reader_names, plugins, overrides)
    out = Path(out_dir)
    surface = iox.open_surface(surface_path, voxel_size_um=voxel_um, name=name)
    if ecfg is not None:
        _check_preview(surface, ecfg)
        ecfg.voxel_um = surface.voxel_size_um
    phase_mask = iox.load_phase_mask(phase_mask_spec, (surface.height, surface.width)) if phase_mask_spec else None
    out.mkdir(parents=True, exist_ok=True)
    paths, ck_records = resolve_checkpoints(specs, ckpt_dir, download, explicit_checkpoints)
    checkpoint_hashes = {name: [entry["sha256"] for entry in entries] for name, entries in ck_records.items()}
    surface_args = dict(path=str(surface_path), voxel_size_um=voxel_um, name=name)
    t_sweep = time.time()
    if len(devices) > 1:
        # Include built-ins too: a renamed plugin can start or stop shadowing one.
        plugin_hashes = {s.name: s._plugin_source_sha256 for s in specs}
        factory = partial(_worker_specs, list(reader_names), list(plugins), overrides, plugin_hashes)
        records = run_parallel(factory, surface_args, str(out), cfg, paths, list(devices), phase_mask,
                               checkpoint_hashes=checkpoint_hashes, parent_surface=surface)
        load_s = None
    else:
        sweep = Sweep(surface, out, cfg, device=devices[0], phase_mask=phase_mask,
                      checkpoint_hashes=checkpoint_hashes, _borrow_surface=True)
        load_s = sweep.load_seconds
        records = []
        for s in specs:
            computed = sweep.run_reader(s, paths[s.name], on_resume=records.append)
            records.extend(asdict(r) for r in computed)
        del sweep
    sweep_s = time.time() - t_sweep
    ink = dict(schema="inksweep/ink/1", command=command,
               surface=dict(path=str(surface_path), name=surface.name, kind=surface.kind, shape=list(surface.shape),
                            voxel_size_um=surface.voxel_size_um, meta=surface.meta,
                            volume_mb=round(float(np.prod(surface.shape)) / 2**20, 1)),   # its size on the GPU
               readers={s.name: dict(spec=s.describe(), checkpoints=ck_records[s.name]) for s in specs},
               settings=asdict(cfg) | dict(phase_mask=phase_mask_spec, devices=list(devices)),
               timings=dict(volume_load_s=load_s, sweep_wall_s=round(sweep_s, 2)), maps=records,
               software=software())
    ink["timings"]["per_reader"] = summarise_records(records)
    iox.write_json(out / "ink.json", ink)
    if ecfg is not None:
        ecfg.bins = ens.ensemble_bins(ink)
        t_e = time.time()
        ink["ensemble"] = ens.compute(out, surface, ecfg)
        ink["ensemble_settings"] = asdict(ecfg)
        ink["timings"]["ensemble_s"] = round(time.time() - t_e, 2)
    ink["timings"]["total_s"] = round(time.time() - t_start, 2)
    iox.write_json(out / "ink.json", ink)
    return ink
