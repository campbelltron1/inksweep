"""The sweep engine: every reader x depth x tile phase x orientation in one GPU-resident process per GPU.

The surface volume is copied to the GPU once. For each reader (loaded once) and each depth, orientation and tile phase
the engine builds the depth window on the GPU (or the resampled window, for readers at another voxel size), lays out
the reader's tile grid, drops empty tiles, normalises and runs the tiles in batches, and blends them into the map.
Nothing goes through disk between steps, no process is started per map, and the CPU never touches a tile.

Two modes:

* ``exact``: the reference numerics. Autocast dtype, TF32 and matmul-precision policy of each reference command, its
  batch size, deterministic cuDNN, eager execution, and the same per-pixel accumulation order as the reference (tiles
  added one by one in grid order). The resampling of Hecate inputs and the resize of its maps run in OpenCV exactly as
  in the reference scripts. Where the reference is deterministic the maps are bit-identical; elsewhere they differ only
  by the GPU's own run-to-run noise (cuDNN algorithm choice).
* ``fast``: TF32, the reader's training autocast dtype (bf16 when it has none), cuDNN autotuning, channels-last
  weights, large batches, vectorised accumulation, GPU resampling, and optionally ``torch.compile`` and CUDA graphs.

Tile phases (``pad_rows, pad_cols``) are virtual zero padding on the top and left of the canvas, as the PHerc. 343
recipe's ``pad_render.py`` does physically. A ``select`` merge can skip work outside each phase's selected pixels.
Exact mode skips whole batches. Fast mode filters tiles before forming batches.

Outputs per reader ``R``, orientation side ``S`` (``reading`` or ``blind``) and depth ``d`` (see docs/guide.md,
"Inputs and outputs"):

* ``ink/R/dNN.tif`` (reading side) or ``ink/R/blind/dNN.tif``: float32 [0, 1] on the render grid (the contract map:
  the reader's calibrated probability, from the emulated reference storage when ``reference_storage`` is on);
* ``ink/R/raw/S/dNN.tif``: the blended probability before calibration, on the reader's own grid (for
  ``inksweep compare``);
* ``ink/R/.done/S_dNN.json``: the resume marker with the map's timing and settings.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import time
import traceback
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from queue import Empty
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import numpy as np
import torch

from . import io as iox
from .readers.spec import ReaderSpec, as_probability_batch
from .resample import (crop_offsets, mask_to_grid, resample_window_cpu, resample_window_gpu, resampled_shape,
                       to_render_grid, xy_scale)
from .tiling import (blend_window, centre_out, depth_tag, inside_mask_positions, sliding_grid, tiles_touching,
                     v8in_coverage, window_indices, window_positions)

LOG = logging.getLogger("inksweep")
MPS_GROUP_BYTES = 1 << 27     # tile group cap on Apple GPUs (unified memory), see Sweep.phase_map
ORIENTATIONS = ("forward", "reverse")


def tile_rate(tiles: int, seconds: float) -> Optional[float]:
    """Map times are recorded to milliseconds and can round to zero."""
    return tiles / seconds if seconds > 0 else None


def format_tile_rate(rate: Optional[float]) -> str:
    if rate is None:
        return "-"
    return f"{rate:.2g}" if 0 < rate < 0.01 else f"{rate:.2f}"


def _validate_orientations(orientations: Sequence[str]) -> None:
    if not orientations:
        raise ValueError("a sweep requires at least one orientation")
    for orientation in orientations:
        if orientation not in ORIENTATIONS:
            raise ValueError(f"orientation {orientation!r} not in {ORIENTATIONS}")
    if len(set(orientations)) != len(orientations):
        raise ValueError("duplicate sweep orientations would overwrite maps")


@dataclass
class SweepConfig:
    """Everything that defines a sweep (recorded in ``ink.json`` and hashed into the resume markers)."""

    depths: list[int]
    orientations: tuple[str, ...] = ("reverse", "forward")
    reading: str = "reverse"
    phases: tuple[tuple[int, int], ...] = ((0, 0),)
    phase_merge: str = "none"                 # none | select | mean
    mode: str = "exact"                       # exact | fast
    precision: str = "reference"              # reference | fp32 | bf16 | fp16 (fast: reference = training dtype)
    batch: Optional[int] = None
    compile: bool = False
    cuda_graphs: bool = False
    channels_last: bool = True                # fast mode only
    reference_storage: bool = True
    keep_raw: bool = True
    keep_phases: bool = False
    need_masks: bool = True
    resample_threads: int = 8
    group_bytes: int = 1 << 29                # tiles preprocessed together (bytes of float32 input), see phase_map
    max_gpu_mem_gb: Optional[float] = None    # cap of the CUDA caching allocator (GiB), see cap_gpu_memory
    verify_output_hashes: bool = False

    def validate(self) -> None:
        if len(self.depths) == 0:
            raise ValueError("a sweep requires at least one depth")
        _validate_orientations(self.orientations)
        if self.reading not in ORIENTATIONS:
            raise ValueError("reading orientation must be forward or reverse")
        if self.mode not in ("exact", "fast"):
            raise ValueError("mode must be exact or fast")
        if self.precision not in ("reference", "fp32", "bf16", "fp16"):
            raise ValueError("precision must be reference, fp32, bf16 or fp16")
        if self.batch is not None and self.batch < 0:
            raise ValueError("batch must be nonnegative")
        if len(self.phases) == 0:
            raise ValueError("a sweep requires at least one phase")
        for phase in self.phases:
            if len(phase) != 2 or any(not isinstance(pad, Integral) or pad < 0 for pad in phase):
                raise ValueError(f"phase {phase!r} must contain two nonnegative integers")
        if self.keep_phases and len(set(map(tuple, self.phases))) != len(self.phases):
            raise ValueError("per-phase TIFFs require distinct phase pads")
        if self.phase_merge not in ("none", "select", "mean"):
            raise ValueError("phase_merge must be none, select or mean")
        if self.phase_merge == "select" and len(self.phases) != 2:
            raise ValueError("a select merge needs exactly two phases")
        if self.phase_merge == "none" and len(self.phases) != 1:
            raise ValueError("several phases need a merge (select or mean)")
        _validate_gpu_memory_cap(self.max_gpu_mem_gb)

    def validate_backend(self, backend: str) -> None:
        if backend == "cuda":
            return
        if self.max_gpu_mem_gb is not None:
            raise ValueError("max_gpu_mem_gb requires a CUDA device")
        if self.cuda_graphs:
            raise ValueError("cuda_graphs requires a CUDA device")

    @property
    def compile_enabled(self) -> bool:
        return self.mode == "fast" and bool(self.compile)

    def side(self, orientation: str) -> str:
        return "reading" if orientation == self.reading else "blind"

    def digest(self, spec: ReaderSpec) -> str:
        """Hash of every setting that changes a map of ``spec`` (resume markers refuse to mix settings)."""
        keys = dict(mode=self.mode, precision=self.precision, phases=[list(p) for p in self.phases],
                    phase_merge=self.phase_merge, reference_storage=self.reference_storage,
                    batch=self.batch if self.mode == "exact" else None, reader=spec.describe())
        return hashlib.sha256(json.dumps(keys, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class MapRecord:
    reader: str
    orientation: str
    side: str
    depth: int
    seconds: float
    tiles: int
    shape_model: tuple[int, int]
    files: dict[str, str] = field(default_factory=dict)
    phases: list[dict] = field(default_factory=list)
    digest: str = ""
    skipped: str = ""
    gpu_peak_allocated_mb: Optional[float] = None     # peak of torch.cuda.max_memory_allocated during the map (MiB)
    gpu_peak_reserved_mb: Optional[float] = None      # peak held by the caching allocator (MiB); None off CUDA
    profile: Optional[dict] = None                    # seconds and calls per stage (StageTimer), when profiling


# ----------------------------------------------------------------------------------------------- profiling
class StageTimer:
    """Wall time per stage of a map, with CUDA or MPS synchronisation at stage boundaries on those devices.

    Stages: ``read`` (the depth window: gather or resampling, and the tiles taken from it), ``schedule`` (tile grid,
    empty and needed tiles), ``normalise`` (the reader's preprocess), ``forward`` (network and postprocess), ``blend``
    (weighting and accumulation of the tiles, the final division, the phase merge) and ``storage`` (copy to the host,
    calibration, file writes). Only used when profiling: the synchronisations make each stage's time its own (GPU work
    is otherwise asynchronous) but cost throughput, so a profiled run gives the split, not the speed.
    """

    STAGES = ("read", "schedule", "normalise", "forward", "blend", "storage")

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.reset()

    def reset(self) -> None:
        self.seconds = dict.fromkeys(self.STAGES, 0.0)
        self.calls = dict.fromkeys(self.STAGES, 0)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t0
            self.calls[name] = self.calls.get(name, 0) + 1

    def snapshot(self) -> dict:
        return dict(seconds={k: round(v, 6) for k, v in self.seconds.items()}, calls=dict(self.calls))


_NO_STAGE = contextlib.nullcontext()                  # reusable: what Sweep._stage returns when not profiling


# ----------------------------------------------------------------------------------------------- GPU memory
MIB = float(1 << 20)
_CAPPED: set[int] = set()                             # CUDA devices on which this process has set a cap


def _validate_gpu_memory_cap(gb: Optional[float]) -> None:
    if gb is not None and (not math.isfinite(gb) or gb <= 0):
        raise ValueError("max_gpu_mem_gb must be finite and positive")


def cap_gpu_memory(device: torch.device, gb: Optional[float]) -> Optional[float]:
    """Cap this process's CUDA caching allocator on ``device`` at ``gb`` GiB, to emulate a smaller card.

    Calls ``torch.cuda.set_per_process_memory_fraction`` (so call it before anything is allocated) and returns the
    fraction set, or ``None`` when there is no cap or the device is not CUDA; ``gb=None`` lifts a cap that an earlier
    sweep of this process set. A test aid: the CUDA context and memory that libraries allocate outside PyTorch's
    allocator are not counted, so emulate a card with a margin below its size.
    """
    if device.type != "cuda":
        return None
    _validate_gpu_memory_cap(gb)
    index = device.index if device.index is not None else torch.cuda.current_device()
    if gb is None:
        if index in _CAPPED:
            torch.cuda.set_per_process_memory_fraction(1.0, device)
            _CAPPED.discard(index)
        return None
    total = float(torch.cuda.get_device_properties(device).total_memory)
    fraction = min(1.0, float(gb) * (1 << 30) / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    _CAPPED.add(index)
    return fraction


def resolve_device(name: str) -> str:
    """``auto`` -> ``cuda`` when a CUDA GPU is visible, else ``mps`` on an Apple GPU, else ``cpu``; other names as given."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    LOG.warning("--device auto: no CUDA or Apple GPU is visible, so this runs on the CPU (slow); "
                "pass --device cpu to choose that, or --device cuda to fail instead")
    return "cpu"


def empty_cache(device: torch.device) -> None:
    """Release the caching allocator's unused blocks on a CUDA or Apple (MPS) device; a no-op on the CPU."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def reset_gpu_peaks(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def gpu_peaks(device: torch.device) -> tuple[Optional[float], Optional[float]]:
    """(peak allocated, peak reserved) in MiB since the last :func:`reset_gpu_peaks`; ``(None, None)`` off CUDA."""
    if device.type != "cuda":
        return None, None
    return (round(torch.cuda.max_memory_allocated(device) / MIB, 1),
            round(torch.cuda.max_memory_reserved(device) / MIB, 1))


# ----------------------------------------------------------------------------------------------- numerics
@contextlib.contextmanager
def numerics(spec: ReaderSpec, cfg: SweepConfig) -> Iterable[None]:
    """Global PyTorch flags for one reader (exact: the reference's; fast: speed), restored afterwards."""
    cudnn = torch.backends.cudnn
    saved = (cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
             torch.get_float32_matmul_precision())
    try:
        if cfg.mode == "exact":
            cudnn.deterministic, cudnn.benchmark = True, False
            if cfg.precision == "fp32":
                cudnn.allow_tf32 = False
                torch.set_float32_matmul_precision("highest")
            else:
                if spec.conv_tf32 is not None:
                    cudnn.allow_tf32 = bool(spec.conv_tf32)
                if spec.matmul_precision:
                    torch.set_float32_matmul_precision(spec.matmul_precision)
        else:
            cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32 = False, True, True
            torch.set_float32_matmul_precision("high")
        yield
    finally:
        cudnn.deterministic, cudnn.benchmark, cudnn.allow_tf32 = saved[0], saved[1], saved[2]
        torch.backends.cuda.matmul.allow_tf32 = saved[3]
        torch.set_float32_matmul_precision(saved[4])


def autocast_dtype(spec: ReaderSpec, module: torch.nn.Module, cfg: SweepConfig) -> Optional[torch.dtype]:
    """The autocast dtype for this reader and mode (``None`` = no autocast)."""
    if cfg.precision == "fp32":
        return None
    if cfg.precision == "bf16":
        return torch.bfloat16
    if cfg.precision == "fp16":
        return torch.float16
    ref = getattr(module, "inksweep_amp_dtype", spec.amp_dtype)
    if cfg.mode == "exact":
        return ref
    return ref if ref is not None else torch.bfloat16


def fast_batch(spec: ReaderSpec) -> int:
    if "fast_batch" in spec.options:
        return int(spec.options["fast_batch"])
    return {"villa": 64 if spec.tile <= 128 else 16, "hecate": 32 if spec.tile <= 64 else 2, "v8in": 32,
            "canonical": 4}.get(spec.family, 16)


# ----------------------------------------------------------------------------------------------- the engine
class _CheckpointPaths(list):
    """Carry the local file identities through worker spawn, keeping resume keys content-based."""

    def __init__(self, paths: Iterable[str]) -> None:
        super().__init__(paths)
        self._snapshot = [(p, iox.file_identity(Path(p))) for p in self]

    def check(self) -> None:
        if len(self) != len(self._snapshot):
            raise RuntimeError("checkpoint list changed")
        for path, (original, identity) in zip(self, self._snapshot):
            if path != original or identity is None or iox.file_identity(Path(path)) != identity:
                raise RuntimeError(f"checkpoint changed during verification or loading: {original}")


class Sweep:
    """GPU-resident sweep of one surface volume on one device."""

    def __init__(self, surface: iox.SurfaceVolume, out_dir: str | os.PathLike, cfg: SweepConfig,
                 device: str | torch.device = "cuda", phase_mask: Optional[np.ndarray] = None,
                 profile: bool = False, *,
                 checkpoint_hashes: Optional[dict[str, list[str]]] = None, _borrow_surface: bool = False) -> None:
        cfg.validate()
        if surface.voxel_size_um is None:
            raise ValueError("the surface volume's voxel size is unknown: pass --voxel-um or a surface.json")
        try:
            self.voxel_um = float(surface.voxel_size_um)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("surface voxel size must be finite and positive") from exc
        if (isinstance(surface.voxel_size_um, (bool, np.bool_)) or
                not math.isfinite(self.voxel_um) or self.voxel_um <= 0):
            raise ValueError("surface voxel size must be finite and positive")
        if phase_mask is not None and cfg.phase_merge != "select":
            raise ValueError("a phase mask requires a select merge with two phases")
        self.phase_mask = None
        self._phase_mask_digest = None
        if cfg.phase_merge == "select":
            if phase_mask is None or phase_mask.shape != (surface.height, surface.width):
                raise ValueError("a select merge needs a phase mask of the render shape")
            if np.ma.is_masked(phase_mask):
                raise ValueError("phase mask has masked pixels. Fill them with 0 or 1 before selecting a phase")
            phase_mask = np.asarray(phase_mask)
            if phase_mask.dtype.kind not in "buifc":
                raise ValueError(f"expected a numeric phase mask, got {phase_mask.dtype}")
            if phase_mask.dtype.kind in "fc":
                # NaN and infinity select the second phase when cast to bool. Reuse the
                # validation buffer for the private, contiguous mask used by the digest.
                self.phase_mask = np.isfinite(phase_mask, order="C")
                if not self.phase_mask.all():
                    raise ValueError("phase mask contains non-finite values")
                np.not_equal(phase_mask, 0, out=self.phase_mask)
            else:
                # A bool copy can preserve noncanonical true bytes (e.g. 255).
                # Hash the selection, independent of its underlying byte values.
                self.phase_mask = np.not_equal(phase_mask, 0, order="C")
            self._phase_mask_digest = hashlib.sha256(self.phase_mask).hexdigest()
        self.cfg = cfg
        # Keep the ordered checkpoint identities stable across writes and resumes.
        self._checkpoint_hashes = {name: list(hashes) for name, hashes in (checkpoint_hashes or {}).items()}
        self.out = Path(out_dir)
        self.surface = surface
        self.device = torch.device(device)
        cfg.validate_backend(self.device.type)
        if self.device.type == "cuda":
            if self.device.index is None:                     # "cuda" -> the current device, with its index
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)
        self.memory_fraction = cap_gpu_memory(self.device, cfg.max_gpu_mem_gb)   # before anything is allocated
        self._last_reader: Optional[str] = None
        self.profiler: Optional[StageTimer] = StageTimer(self.device) if profile else None
        t0 = time.time()
        self.vol_cpu = surface.read()                                   # (L, H, W) uint8, kept for exact resampling
        # The digest, CPU tensor and exact resampler must see the same bytes even if
        # the caller reuses its input buffer. File runners own their layers already.
        if (not _borrow_surface and isinstance(surface.layers, (np.ndarray, torch.Tensor))
                and np.shares_memory(self.vol_cpu, surface.layers)):
            self.vol_cpu = self.vol_cpu.copy()
        self.vol = torch.from_numpy(self.vol_cpu).to(self.device)       # GPU-resident for the whole sweep
        self.load_seconds = time.time() - t0
        self.L, self.H, self.W = (int(v) for v in self.vol.shape)
        self._surface_digest = iox.surface_digest(self.vol_cpu, self.voxel_um)
        # The original digest is layer-major. A lazy redraw reads all layers a few rows at a time.
        layers = iox.SurfaceLayersDigest(self.vol_cpu.shape, self.voxel_um)
        layers.update(self.vol_cpu)
        self._surface_layers_digest = layers.hexdigest()
        # Reduce before converting to bool: a per-voxel comparison needs another volume on the device.
        if self.device.type == "cpu" and self.vol.dtype == torch.uint8 and self.L:
            # Reuse the reduced plane. Only canonical 0/1 bytes are safe to view as bool.
            self.occupancy = self.vol.amax(0).clamp_max_(1).view(torch.bool)
        else:
            self.occupancy = self.vol.any(0).bool()
        self._graphs: dict[Any, Any] = {}

    def _stage(self, name: str) -> contextlib.AbstractContextManager:
        """A timed stage when profiling, else a no-op context (no synchronisation, nothing changes)."""
        return self.profiler.stage(name) if self.profiler is not None else _NO_STAGE

    # ------------------------------------------------------------------ paths
    def map_path(self, spec: ReaderSpec, side: str, d: int) -> Path:
        base = self.out / "ink" / spec.name
        return (base if side == "reading" else base / "blind") / f"{depth_tag(d)}.tif"

    def raw_path(self, spec: ReaderSpec, side: str, d: int, phase: Optional[tuple[int, int]] = None) -> Path:
        base = self.out / "ink" / spec.name / "raw" / side
        if phase is not None:
            base = base / f"phase_{phase[0]}_{phase[1]}"
        return base / f"{depth_tag(d)}.tif"

    def done_path(self, spec: ReaderSpec, side: str, d: int) -> Path:
        return iox.receipt_path(self.out, spec.name, side, d)

    def _batch_size(self, spec: ReaderSpec) -> int:
        batch = self.cfg.batch or (spec.reference_batch if self.cfg.mode == "exact" else fast_batch(spec))
        # A negative range step would silently skip every tile and mark a blank map complete.
        if batch <= 0:
            raise ValueError(f"{spec.name}: batch size must be positive, got {batch}")
        return batch

    def _group_tiles(self, spec: ReaderSpec, batch_size: int) -> int:
        # Apple GPUs share system memory. Always fit at least one forward batch.
        budget = min(self.cfg.group_bytes, MPS_GROUP_BYTES) if self.device.type == "mps" else self.cfg.group_bytes
        return max(batch_size, int(budget // max(1, spec.window_layers * spec.tile * spec.tile * 4)))

    def is_done(self, spec: ReaderSpec, orientation: str, d: int) -> bool:
        return self._completed_record(spec, orientation, d) is not None

    def _completed_record(self, spec: ReaderSpec, orientation: str, d: int) -> Optional[dict]:
        cfg = self.cfg
        side = cfg.side(orientation)
        p = self.done_path(spec, side, d)
        before = {p: iox.file_identity(p)} if cfg.verify_output_hashes else {}
        rec = iox.read_receipt(p, spec.name, side, d)
        if rec is None:
            return None
        if rec.get("digest") != self.cfg.digest(spec):
            raise RuntimeError(f"{p}: made with other settings (digest {rec.get('digest')} != "
                               f"{self.cfg.digest(spec)}); use a new output folder or delete the reader's maps")
        recorded_orientation = rec.get("orientation")
        if recorded_orientation != orientation:
            raise RuntimeError(f"{p}: made for orientation {recorded_orientation!r}, requested {orientation!r}; "
                               "use a new output folder or delete the reader's maps")
        if self.cfg.mode == "fast":
            batch = self._batch_size(spec)
            if rec.get("batch") != batch:
                raise RuntimeError(f"{p}: made with batch {rec.get('batch')}, requested {batch}; "
                                   "use a new output folder or delete the reader's maps")
        recorded_plugin = rec.get("plugin_source_sha256")
        if recorded_plugin is not None and recorded_plugin != spec._plugin_source_sha256:
            raise RuntimeError(f"{p}: made with a different reader plugin; "
                               "use a new output folder or delete the reader's maps")
        recorded_device = rec.get("device")
        if recorded_device is None:
            return None  # a legacy marker cannot establish which backend produced the map
        recorded_backend = recorded_device.partition(":")[0]
        if recorded_backend != self.device.type:
            raise RuntimeError(f"{p}: made on backend {recorded_backend!r}, requested {self.device.type!r}; "
                               "use a new output folder or delete the reader's maps")
        surface_digest = rec.get("surface_digest")
        if surface_digest is None:
            return None  # a legacy marker cannot establish which surface produced the map
        if (surface_digest != self._surface_digest or
                rec.get("surface_layers_digest", self._surface_layers_digest) != self._surface_layers_digest):
            raise RuntimeError(f"{p}: made with a different surface; "
                               "use a new output folder or delete the reader's maps")
        if self._phase_mask_digest is not None:
            phase_mask_digest = rec.get("phase_mask_digest")
            if phase_mask_digest is None:
                return None  # a legacy select marker cannot verify the mask
            if phase_mask_digest != self._phase_mask_digest:
                raise RuntimeError(f"{p}: made with a different phase selection mask; "
                                   "use a new output folder or delete the reader's maps")
        checkpoint_hashes = self._checkpoint_hashes.get(spec.name)
        if checkpoint_hashes is not None:
            recorded_hashes = rec.get("checkpoint_hashes")
            if recorded_hashes is None:
                return None  # a legacy marker cannot verify the checkpoint files
            if recorded_hashes != checkpoint_hashes:
                raise RuntimeError(f"{p}: made with different checkpoints; "
                                   "use a new output folder or delete the reader's maps")
        if spec._plugin_source_sha256 is not None and recorded_plugin is None:
            return None  # a legacy marker cannot verify the reader plugin
        # Grouping can change tensor strides and thus floating-point reductions in the model.
        recorded_limit = rec.get("group_tiles")
        if recorded_limit is None:
            return None  # a legacy marker cannot verify the preprocessing group limit
        limit = self._group_tiles(spec, self._batch_size(spec))
        if type(recorded_limit) is not int or recorded_limit != limit:
            raise RuntimeError(f"{p}: made with tile group limit {recorded_limit!r}, requested {limit}. "
                               "Use a new output folder or restore the original group budget.")
        # Validate inputs above even for an interrupted write. A retry must use the same inputs.
        if rec.get("write_pending") or rec.get("pending"):
            return None
        # Older markers cannot tell us whether short batches were padded.
        if rec.get("compile_enabled") is not cfg.compile_enabled:
            return None
        # Weight layout can change convolution rounding even with identical checkpoint values.
        if cfg.mode == "fast" and rec.get("channels_last") is not bool(cfg.channels_last):
            return None
        # Pruning can change batch composition in fast mode and group strides in either mode.
        if cfg.phase_merge == "select" and rec.get("need_masks") is not bool(cfg.need_masks):
            return None
        files = rec.get("files")
        expected = {"map": self.map_path(spec, side, d)}
        if cfg.keep_raw:
            expected["raw"] = self.raw_path(spec, side, d)
        if not isinstance(files, dict) or any(files.get(k) != str(path.relative_to(self.out))
                                              for k, path in expected.items()):
            return None
        paths = list(expected.values())
        if cfg.keep_phases and len(cfg.phases) > 1:
            # A map-only repair can leave old phase TIFFs behind. Pruned phases may omit
            # tiles outside the selected pixels.
            phases = [self.raw_path(spec, side, d, tuple(pad)) for pad in cfg.phases]
            if rec.get("phase_outputs") != [str(path.relative_to(self.out)) for path in phases]:
                return None
            if cfg.phase_merge == "select" and not cfg.need_masks and rec.get("full_phase_maps") is not True:
                return None
            paths.extend(phases)
        if cfg.verify_output_hashes:
            before.update((path, iox.file_identity(path)) for path in paths)
        matches = all(iox.matches_receipt(self.out, path, rec, verify_hash=cfg.verify_output_hashes)
                      for path in paths)
        # A writer can replace an earlier TIFF or start a repair while we hash a later file.
        # Check even on a mismatch, before deciding to overwrite the writer's work.
        for path, identity in before.items():
            if iox.file_identity(path) != identity:
                raise RuntimeError(f"{path}: file changed during verification. Retry when writes have finished")
        return rec if matches else None

    # ------------------------------------------------------------------ geometry
    def model_shape(self, spec: ReaderSpec, pad: tuple[int, int] = (0, 0)) -> tuple[int, int]:
        h, w = self.H + pad[0], self.W + pad[1]
        if spec.needs_resampling(self.voxel_um):
            return resampled_shape(h, w, self.voxel_um, spec.voxel_size_um)
        return h, w

    def depth_ok(self, spec: ReaderSpec, d: int) -> bool:
        try:
            if spec.needs_resampling(self.voxel_um):
                window_positions(self.L, d, spec.window_layers, spec.voxel_size_um / self.voxel_um)
            else:
                window_indices(self.L, d, spec.window_layers)
            return True
        except ValueError:
            return False

    def canvas(self, spec: ReaderSpec, d: int, orientation: str, pad: tuple[int, int]) -> torch.Tensor:
        """The reader's input canvas for one depth: uint8 ``[W, Hc, Wc]`` on the GPU, in model depth order."""
        if not spec.needs_resampling(self.voxel_um):
            layers = window_indices(self.L, d, spec.window_layers, orientation)
            if self.device.type in ("cpu", "mps") and any(pad) and min(pad) >= 0:
                # Write into the padded canvas directly. A gather would keep a second full window live.
                rows, cols = pad
                planes = self.vol.new_zeros((len(layers), self.H + rows, self.W + cols))
                interior = planes[:, rows:, cols:]
                if orientation == "forward":
                    interior.copy_(self.vol[layers[0]:layers[-1] + 1])
                else:
                    for plane, layer in zip(interior, layers):
                        plane.copy_(self.vol[layer])
                return planes
            planes = self.vol.index_select(0, torch.tensor(layers, device=self.device))
            if pad != (0, 0):
                planes = torch.nn.functional.pad(planes, (pad[1], 0, pad[0], 0))
            return planes
        step = spec.voxel_size_um / self.voxel_um
        pos = window_positions(self.L, d, spec.window_layers, step)
        if orientation == "reverse":
            # Reverse the short list of layer positions instead of copying the whole resampled canvas.
            pos = pos[::-1].copy()
        if self.cfg.mode == "exact":
            planes_np = resample_window_cpu(self.vol_cpu, pos, self.voxel_um, spec.voxel_size_um, pad=pad,
                                            threads=self.cfg.resample_threads)
            planes = torch.from_numpy(planes_np).to(self.device)
        else:
            planes = resample_window_gpu(self.vol, pos, self.voxel_um, spec.voxel_size_um, pad=pad)
        return planes

    def need_mask(self, spec: ReaderSpec, phase_index: int, pad: tuple[int, int],
                  canvas_shape: tuple[int, int]) -> Optional[np.ndarray]:
        """Pixels of the padded canvas that the merge takes from this phase (None = all)."""
        if self.cfg.phase_merge != "select" or not self.cfg.need_masks or self.phase_mask is None:
            return None
        plain = self.model_shape(spec)
        take_second = mask_to_grid(self.phase_mask, plain)
        mine = take_second if phase_index == 1 else ~take_second
        scale = xy_scale(self.voxel_um, spec.voxel_size_um) if spec.needs_resampling(self.voxel_um) else 1.0
        dr, dc = crop_offsets(canvas_shape, plain, pad, scale)
        need = np.zeros(canvas_shape, bool)
        need[dr:dr + plain[0], dc:dc + plain[1]] = mine
        return need

    # ------------------------------------------------------------------ one map
    def _box_counts(self, mask: torch.Tensor, origins: np.ndarray, tile: int) -> np.ndarray:
        """Number of True pixels of ``mask`` (GPU, ``[h, w]``) inside each tile, for origins ``[N, 2]``."""
        h, w = mask.shape
        integral = torch.nn.functional.pad(mask.to(torch.int32).cumsum(0).cumsum(1), (1, 0, 1, 0))
        o = torch.from_numpy(origins).to(mask.device)
        y0 = torch.clamp(o[:, 0], 0, h)
        x0 = torch.clamp(o[:, 1], 0, w)
        y1 = torch.clamp(o[:, 0] + tile, 0, h)
        x1 = torch.clamp(o[:, 1] + tile, 0, w)
        return (integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]).cpu().numpy()

    def tile_batches(self, spec: ReaderSpec, canvas: torch.Tensor, need: Optional[np.ndarray], pad: tuple[int, int],
                     batch_size: int) -> list[np.ndarray]:
        """The batches of tile origins ``(y, x)`` to run, in the reference's order.

        Exact mode reproduces the reference's batch composition: the scheduled grid (``spec.schedule``) is cut into
        batches of ``batch_size`` and tiles are dropped within each batch as the reference drops them
        (``spec.skip_empty``). A batch with no tile touching a needed pixel is skipped as a whole, the others run
        whole, so every forward pass has the reference's shape. Fast mode drops everything not needed first.
        """
        _, hc, wc = canvas.shape
        tile = spec.tile
        if spec.grid == "sliding":
            grid = sliding_grid(hc, wc, tile, spec.stride)
        else:
            grid = inside_mask_positions(v8in_coverage(canvas.amax(0).cpu().numpy()), tile, spec.stride)
        if len(grid) == 0:
            return []
        if spec.schedule == "occupancy":
            if spec.needs_resampling(self.voxel_um):
                occ = (canvas != 0).any(0)                                # resampled readers: the window's data
            else:
                occ = torch.nn.functional.pad(self.occupancy, (pad[1], 0, pad[0], 0))
            grid = grid[self._box_counts(occ, grid, tile) > 0]
            if len(grid) == 0:
                return []
        if spec.skip_empty == "none":
            nonempty = np.ones(len(grid), bool)
        else:
            nonempty = self._box_counts((canvas != 0).any(0), grid, tile) > 0
        needed = tiles_touching(grid, tile, need) if need is not None else np.ones(len(grid), bool)
        if self.cfg.mode == "fast":
            keep = grid[nonempty & needed]
            return [keep[i:i + batch_size] for i in range(0, len(keep), batch_size)]
        batches = []
        for i in range(0, len(grid), batch_size):
            sl = slice(i, i + batch_size)
            ne, nd = nonempty[sl], needed[sl]
            if spec.skip_empty == "tile":
                if (ne & nd).any():
                    batches.append(grid[sl][ne])
            elif spec.skip_empty == "batch":
                if ne.any() and nd.any():
                    batches.append(grid[sl])
            elif nd.any():
                batches.append(grid[sl])
        return batches

    def _forward_fn(self, spec: ReaderSpec, module: torch.nn.Module, batch_size: int,
                    amp: Optional[torch.dtype]) -> Callable[[torch.Tensor], torch.Tensor]:
        """forward(x) under the reader's autocast; with CUDA graphs a captured replay for full batches."""
        def plain(x: torch.Tensor) -> torch.Tensor:
            # The reference autocast dtype on CUDA and on Apple GPUs (MPS autocast has fp16 and bf16); the CPU runs fp32.
            ctx = torch.autocast(self.device.type, dtype=amp) \
                if (amp is not None and self.device.type in ("cuda", "mps")) else contextlib.nullcontext()
            with ctx:
                return spec.forward(module, x)

        if not (self.cfg.cuda_graphs and self.device.type == "cuda" and not self.cfg.compile_enabled):
            return plain
        state: dict[str, Any] = {}
        any_shape = self.cfg.mode == "exact"          # exact batches vary in size (the reference's composition)

        def graphed(x: torch.Tensor) -> torch.Tensor:
            if x.shape[0] != batch_size and not any_shape:
                return plain(x)
            key = (spec.name, tuple(x.shape), x.dtype)
            if key not in self._graphs:
                static_in = x.clone()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        with torch.autocast("cuda", dtype=amp, cache_enabled=False, enabled=amp is not None):
                            spec.forward(module, static_in)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    with torch.autocast("cuda", dtype=amp, cache_enabled=False, enabled=amp is not None):
                        static_out = spec.forward(module, static_in)
                self._graphs[key] = (graph, static_in, static_out)
            graph, static_in, static_out = self._graphs[key]
            static_in.copy_(x)
            graph.replay()
            return static_out.clone()

        state["fn"] = graphed
        return graphed

    @torch.inference_mode()
    def phase_map(self, spec: ReaderSpec, module: torch.nn.Module, d: int, orientation: str,
                  pad: tuple[int, int], phase_index: int, forward: Callable[[torch.Tensor], torch.Tensor],
                  batch_size: int) -> tuple[torch.Tensor, int]:
        """The blended probability map of one tile phase, cropped to the unpadded reader grid; and the tile count.

        The ``with stage(...)`` blocks only time the work when profiling (``inksweep bench --profile``); otherwise
        they are no-ops and the kernels run exactly as without them.
        """
        stage = self._stage
        with stage("read"):
            canvas = self.canvas(spec, d, orientation, pad)
        _, hc, wc = canvas.shape
        with stage("schedule"):
            need = self.need_mask(spec, phase_index, pad, (hc, wc))
            batches = self.tile_batches(spec, canvas, need, pad, batch_size)
        p = spec.tile
        hb, wb = max(hc, p), max(wc, p)                              # canvases smaller than a tile: zero-pad
        if (hb, wb) != (hc, wc):
            canvas = torch.nn.functional.pad(canvas, (0, wb - wc, 0, hb - hc))
        num = torch.zeros((hb, wb), dtype=torch.float32, device=self.device)
        den = torch.zeros_like(num)
        w = blend_window(spec.blend, p, spec.blend_floor).to(self.device)
        wden = torch.ones_like(w) if spec.stitch == "count" else w
        ar = torch.arange(p, device=self.device)
        exact = self.cfg.mode == "exact"
        if not batches:
            n = 0
        else:
            # All origins go to the GPU once; tiles are gathered and preprocessed in groups of whole batches (the
            # group size can affect tensor strides). Forward passes then run batch by batch
            # in the reference's composition, with no host synchronisation inside a group.
            sizes = [len(b) for b in batches]
            bounds = np.cumsum([0] + sizes)
            n = int(bounds[-1])
            origins = torch.from_numpy(np.concatenate(batches)).to(self.device)
            group_tiles = self._group_tiles(spec, batch_size)
            bi = 0
            while bi < len(batches):
                bj, count = bi, 0
                while bj < len(batches) and (count == 0 or count + sizes[bj] <= group_tiles):
                    count += sizes[bj]
                    bj += 1
                g0, g1 = int(bounds[bi]), int(bounds[bj])
                with stage("read"):
                    og = origins[g0:g1]
                    rows_g = (og[:, 0:1] + ar)[:, :, None]                   # [G, p, 1]
                    cols_g = (og[:, 1:2] + ar)[:, None, :]                   # [G, 1, p]
                    tiles_g = canvas[:, rows_g, cols_g].permute(1, 0, 2, 3)  # [G, W, p, p] uint8
                with stage("normalise"):
                    x_g = (spec.preprocess(tiles_g) if spec.batched
                           else torch.stack([spec.preprocess(t) for t in tiles_g]))
                    support_g = tiles_g.any(1) if spec.zero_empty_columns else None
                del tiles_g
                for b in range(bi, bj):
                    a0, a1 = int(bounds[b]) - g0, int(bounds[b + 1]) - g0
                    k = a1 - a0
                    with stage("forward"):
                        x = x_g[a0:a1]
                        if self.cfg.compile_enabled and k < batch_size:  # fixed shapes for the compiled graph
                            x = torch.cat([x, x.new_zeros((batch_size - k,) + tuple(x.shape[1:]))])
                        prob = as_probability_batch(spec.postprocess(forward(x)), p)[:k]
                    with stage("blend"):
                        if support_g is not None:
                            prob = prob * support_g[a0:a1].to(prob.dtype)
                        contrib = prob * w
                        if exact:                                            # the reference's addition order
                            for j, (y, xx) in enumerate(batches[b].tolist()):
                                num[y:y + p, xx:xx + p] += contrib[j]
                                den[y:y + p, xx:xx + p] += wden
                        else:
                            lin = (rows_g[a0:a1] * wb + cols_g[a0:a1]).reshape(-1)   # linear pixel indices
                            num.view(-1).index_add_(0, lin, contrib.reshape(-1))
                            den.view(-1).index_add_(0, lin, wden.expand(k, p, p).reshape(-1))
                            del lin
                    del x, prob, contrib
                # Release the group before allocating the next one or blending the final map.
                del x_g, support_g
                bi = bj
        with stage("blend"):
            # Both accumulators are private to this phase. Reuse them instead of allocating more full maps.
            if spec.stitch == "clamp":
                num.div_(den.clamp_min_(spec.min_weight))
            else:
                valid = den > spec.min_weight
                den.masked_fill_(den <= 0, 1.0)
                num.div_(den).masked_fill_(~valid, 0.0)
            m = num.nan_to_num_().clamp_(0.0, 1.0)
            if (hb, wb) != (hc, wc):  # don't retain a full tile for a small canvas
                m = m[:hc, :wc].clone()
        plain = self.model_shape(spec)
        scale = xy_scale(self.voxel_um, spec.voxel_size_um) if spec.needs_resampling(self.voxel_um) else 1.0
        dr, dc = crop_offsets((hc, wc), plain, pad, scale) if pad != (0, 0) else (0, 0)
        return m[dr:dr + plain[0], dc:dc + plain[1]], n

    # ------------------------------------------------------------------ calibration and writing
    def calibrate(self, spec: ReaderSpec, m_model: np.ndarray) -> np.ndarray:
        """Contract map (float32 [0, 1], render grid) from a blended reader-grid map; docs/guide.md, "Map values"."""
        m = np.clip(np.asarray(m_model, dtype=np.float32), 0, 1)
        emulate = self.cfg.reference_storage and spec.reference_storage is not None
        if emulate:
            if spec.reference_storage == "u8_floor":
                q = (m * np.float32(255)).astype(np.uint8)          # villa: probability *= 255; astype(uint8)
            else:
                q = np.rint(m * np.float32(255)).astype(np.uint8)   # Hecate: rint(prob.clip(0, 1) * 255)
            if spec.calibration == "label_smoothing_0.5":
                u = np.clip((q.astype(np.float32) - 64.0) / 128.0, 0, 1)
            else:
                u = q.astype(np.float32) / 255.0
        elif spec.calibration == "label_smoothing_0.5":
            u = np.clip((m - np.float32(0.25)) / np.float32(0.5), 0, 1)
        else:
            u = m
        return to_render_grid(u.astype(np.float32), (self.H, self.W))

    def merge(self, spec: ReaderSpec, maps: list[torch.Tensor]) -> torch.Tensor:
        if len(maps) == 1:
            return maps[0]
        if self.cfg.phase_merge == "mean":
            # Average two probability maps in one output buffer, without stacking two more full planes.
            if len(maps) == 2:
                a, b = maps
                if a.device.type in ("cpu", "mps") and a.dtype == b.dtype == torch.float32 and a.shape == b.shape:
                    return (a + b).mul_(0.5)
            return torch.stack(maps).mean(0)
        take_second = torch.from_numpy(mask_to_grid(self.phase_mask, tuple(maps[0].shape))).to(maps[0].device)
        return torch.where(take_second, maps[1], maps[0])

    def run_map(self, spec: ReaderSpec, module: torch.nn.Module, d: int, orientation: str) -> MapRecord:
        cfg = self.cfg
        side = cfg.side(orientation)
        reset_gpu_peaks(self.device)                    # the record's peaks cover this map (weights and volume included)
        if self.profiler is not None:
            self.profiler.reset()
        t0 = time.time()
        amp = autocast_dtype(spec, module, cfg)
        bs = self._batch_size(spec)
        forward = self._forward_fn(spec, module, bs, amp)
        provenance = dict(reader=spec.name, side=side, depth=int(d),
                          digest=cfg.digest(spec), orientation=orientation, batch=bs, amp=str(amp),
                          group_tiles=self._group_tiles(spec, bs), compile_enabled=cfg.compile_enabled,
                          device=str(self.device), surface_digest=self._surface_digest,
                          surface_layers_digest=self._surface_layers_digest,
                          phase_mask_digest=self._phase_mask_digest,
                          checkpoint_hashes=self._checkpoint_hashes.get(spec.name))
        if cfg.mode == "fast":
            provenance["channels_last"] = bool(cfg.channels_last)
        if cfg.phase_merge == "select":
            provenance["need_masks"] = bool(cfg.need_masks)
        if spec._plugin_source_sha256 is not None:
            provenance["plugin_source_sha256"] = spec._plugin_source_sha256
        marker_path = self.done_path(spec, side, d)
        # An interrupted repair must not leave the previous receipt certifying a mix of old and new files.
        iox.write_json(marker_path, provenance | {"write_pending": True})
        phase_outputs = []
        maps, tiles, phase_recs = [], 0, []
        for i, pad in enumerate(cfg.phases):
            tp = time.time()
            m, n = self.phase_map(spec, module, d, orientation, tuple(pad), i, forward, bs)
            maps.append(m)
            tiles += n
            phase_recs.append(dict(pad=list(pad), tiles=n, seconds=round(time.time() - tp, 3)))
            if cfg.keep_phases and len(cfg.phases) > 1:
                with self._stage("storage"):
                    path = iox.write_tif(self.raw_path(spec, side, d, tuple(pad)), m.cpu().numpy())
                    phase_outputs.append(str(path.relative_to(self.out)))
        with self._stage("blend"):
            merged_gpu = self.merge(spec, maps)
        with self._stage("storage"):
            merged = merged_gpu.cpu().numpy().astype(np.float32)
            del merged_gpu
            files = {}
            if cfg.keep_raw:
                files["raw"] = str(iox.write_tif(self.raw_path(spec, side, d), merged).relative_to(self.out))
            files["map"] = str(iox.write_tif(self.map_path(spec, side, d), self.calibrate(spec, merged))
                               .relative_to(self.out))
        peak_allocated, peak_reserved = gpu_peaks(self.device)
        rec = MapRecord(reader=spec.name, orientation=orientation, side=side, depth=int(d),
                        seconds=round(time.time() - t0, 3), tiles=tiles, shape_model=tuple(merged.shape),
                        files=files, phases=phase_recs, digest=provenance["digest"],
                        gpu_peak_allocated_mb=peak_allocated, gpu_peak_reserved_mb=peak_reserved,
                        profile=self.profiler.snapshot() if self.profiler is not None else None)
        marker = asdict(rec) | provenance
        marker["file_sizes"] = {name: (self.out / name).stat().st_size for name in (*files.values(), *phase_outputs)}
        if cfg.verify_output_hashes:
            marker["output_sha256"] = {name: iox.sha256_file(self.out / name) for name in marker["file_sizes"]}
        if phase_outputs:
            marker["phase_outputs"] = phase_outputs
            if cfg.phase_merge == "select" and not cfg.need_masks:
                marker["full_phase_maps"] = True
        iox.write_json(marker_path, marker)
        return rec

    def load_module(self, spec: ReaderSpec, paths: Any) -> torch.nn.Module:
        if isinstance(paths, _CheckpointPaths):
            paths.check()
            module = spec.load(list(paths), self.device)
            paths.check()
        else:
            module = spec.load(paths, self.device)
        return self.prepare_module(spec, module)

    def prepare_module(self, spec: ReaderSpec, module: torch.nn.Module) -> torch.nn.Module:
        """Fast-mode module transforms (channels-last weights, torch.compile)."""
        if self.cfg.mode != "fast":
            return module
        if self.cfg.channels_last:
            for prm in module.parameters():
                if prm.ndim == 4:
                    prm.data = prm.data.contiguous(memory_format=torch.channels_last)
                elif prm.ndim == 5:
                    prm.data = prm.data.contiguous(memory_format=torch.channels_last_3d)
        if self.cfg.compile_enabled:
            mode = "reduce-overhead" if self.cfg.cuda_graphs else "max-autotune-no-cudagraphs"
            module = torch.compile(module, mode=mode, dynamic=False)
        return module

    def run_reader(self, spec: ReaderSpec, checkpoint_paths: Any,
                   depths: Optional[Sequence[int]] = None,
                   orientations: Optional[Sequence[str]] = None,
                   module: Optional[torch.nn.Module] = None, *,
                   on_map: Optional[Callable[[MapRecord], None]] = None,
                   on_resume: Optional[Callable[[dict], None]] = None) -> list[MapRecord]:
        """Run pending maps, with separate callbacks for computed maps and reused markers."""
        depths = centre_out(self.cfg.depths if depths is None else depths)
        if not depths:
            raise ValueError("a sweep requires at least one depth")
        orientations = list(self.cfg.orientations if orientations is None else orientations)
        _validate_orientations(orientations)
        todo = []
        records: list[MapRecord] = []
        for o in orientations:
            for d in depths:
                if not self.depth_ok(spec, d):
                    records.append(MapRecord(spec.name, o, self.cfg.side(o), d, 0.0, 0, (0, 0),
                                             skipped="window outside the stack"))
                    continue
                completed = self._completed_record(spec, o, d)
                if completed is None:
                    todo.append((o, d))
                elif on_resume is not None:
                    on_resume(completed | {"resumed": True})
        if not todo:
            return records
        if self._last_reader != spec.name:
            empty_cache(self.device)                         # release the previous reader's cached blocks, so that
        self._last_reader = spec.name                        # each reader's memory peaks start from its own needs
        t0 = time.time()
        if module is None:                                   # a module passed in is already prepared
            module = self.load_module(spec, checkpoint_paths)
        LOG.info("%s: loaded in %.1fs; %d maps to do", spec.name, time.time() - t0, len(todo))
        with numerics(spec, self.cfg):
            for o, d in todo:
                rec = self.run_map(spec, module, d, o)
                LOG.info("%s %s %s: %d tiles in %.1fs (%s tiles/s)", spec.name, rec.side, depth_tag(d),
                         rec.tiles, rec.seconds, format_tile_rate(tile_rate(rec.tiles, rec.seconds)))
                records.append(rec)
                if on_map is not None:
                    on_map(rec)
        self._graphs.clear()
        return records


# ----------------------------------------------------------------------------------------------- orchestration
@dataclass
class Job:
    reader: str
    orientation: str
    depth: int


def plan_jobs(specs: Sequence[ReaderSpec], cfg: SweepConfig) -> list[Job]:
    """Jobs reader-major, centre-out in depth, reading side first."""
    orientations = sorted(cfg.orientations, key=lambda o: o != cfg.reading)
    return [Job(s.name, o, d) for s in specs for o in orientations for d in centre_out(cfg.depths)]


def _worker(rank: int, device: str, surface_args: dict, out_dir: str, cfg: SweepConfig, specs_factory: Callable,
            checkpoints: dict, jobs: "Any", results: "Any", phase_mask: Optional[np.ndarray],
            checkpoint_hashes: Optional[dict[str, list[str]]] = None, *, report_surface: bool = False) -> None:
    """One GPU: pull jobs, keep the current reader loaded, push records (or errors)."""
    logging.basicConfig(level=logging.INFO, format=f"[gpu{rank}] %(asctime)s %(message)s")
    try:
        specs = {s.name: s for s in specs_factory()}
        surface = iox.open_surface(**surface_args)
        sweep = Sweep(surface, out_dir, cfg, device=device, phase_mask=phase_mask,
                      checkpoint_hashes=checkpoint_hashes, _borrow_surface=True)
        if report_surface:
            results.put(("surface", (rank, sweep._surface_digest, sweep.vol_cpu.shape, sweep.voxel_um)))
        current, module = None, None
        while True:
            job = jobs.get()
            if job is None:                                   # one sentinel per worker ends the queue
                break
            spec = specs[job.reader]
            if sweep.depth_ok(spec, job.depth):
                completed = sweep._completed_record(spec, job.orientation, job.depth)
                if completed is not None:
                    results.put(("ok", completed | {"resumed": True}))
                    continue
                if current != spec.name:
                    module = None
                    empty_cache(sweep.device)
                    module = sweep.load_module(spec, checkpoints[spec.name])
                    current = spec.name
            recs = sweep.run_reader(spec, checkpoints[spec.name], depths=[job.depth], orientations=[job.orientation],
                                    module=module)
            for r in recs:
                results.put(("ok", asdict(r)))
        results.put(("done", rank))
    except Exception:
        results.put(("error", (rank, traceback.format_exc())))


def run_parallel(specs_factory: Callable[[], Sequence[ReaderSpec]], surface_args: dict, out_dir: str,
                 cfg: SweepConfig, checkpoints: dict, devices: Sequence[str],
                 phase_mask: Optional[np.ndarray] = None, *,
                 checkpoint_hashes: Optional[dict[str, list[str]]] = None,
                 parent_surface: Optional[iox.SurfaceVolume] = None) -> list[dict]:
    """Run the sweep over several GPUs (one process each, a shared job queue). Returns the map records."""
    import multiprocessing as mp

    planned = plan_jobs(list(specs_factory()), cfg)
    # A multi-page TIFF is already in memory and may be used for the ensemble.
    # Never materialize a lazy stack or Zarr array just to check the parent.
    parent_digest = None
    if (parent_surface is not None and parent_surface.voxel_size_um is not None
            and isinstance(parent_surface.layers, np.ndarray)):
        parent_digest = iox.surface_digest(parent_surface.layers, parent_surface.voxel_size_um)
    ctx = mp.get_context("spawn")
    jobs, results = ctx.Queue(), ctx.Queue()
    surfaces = {}
    procs = [ctx.Process(target=_worker, args=(i, dev, surface_args, out_dir, cfg, specs_factory, checkpoints, jobs,
                                               results, phase_mask, checkpoint_hashes),
                         kwargs={"report_surface": True}) for i, dev in enumerate(devices)]
    started = []
    records, errors = [], []
    pending = set(range(len(procs)))
    try:
        for process in procs:
            process.start()
            started.append(process)
        while pending:
            try:
                kind, payload = results.get(timeout=1)
            except Empty:
                exited = [(rank, procs[rank].exitcode) for rank in sorted(pending)]
                missing = [(rank, code) for rank, code in exited if code is not None]
                if not missing:
                    continue
                # A worker may have flushed its terminal message between the timeout
                # and the exit-code check. Check the queue again after observing exit.
                try:
                    kind, payload = results.get_nowait()
                except Empty:
                    errors.extend(f"gpu{rank} exited with code {code} without reporting completion"
                                  for rank, code in missing)
                    raise RuntimeError("worker failure:\n" + "\n".join(errors)) from None
            if kind == "surface":
                rank, digest, shape, voxel_um = payload
                surfaces[rank] = digest
                if parent_surface is not None and (
                    shape != parent_surface.shape or voxel_um != parent_surface.voxel_size_um
                    or (parent_digest is not None and digest != parent_digest)
                ):
                    errors.append(f"gpu{rank} loaded a different surface from the parent")
            elif kind == "ok":
                records.append(payload)
            elif kind == "done":
                pending.remove(payload)
            else:
                rank, detail = payload
                errors.append(f"gpu{rank}: {detail}")
                pending.remove(rank)
            # Workers open the input independently. Compare their resume fingerprints before
            # releasing any jobs. On startup failure, unblock waiting peers with sentinels only.
            if planned is not None and (errors or len(surfaces) == len(procs)):
                if len(set(surfaces.values())) > 1:
                    errors.append("workers loaded different surface volumes")
                if not errors:
                    for job in planned:
                        jobs.put(job)
                for _ in procs:
                    jobs.put(None)
                planned = None
        for rank, process in enumerate(procs):
            process.join()
            if process.exitcode:
                errors.append(f"gpu{rank} exited with code {process.exitcode}")
    except BaseException:
        for process in started:
            if process.is_alive():
                process.kill()
        for process in started:
            process.join()
        raise
    finally:
        # Aborted workers can leave queued jobs unread. Don't wait for the
        # parent's feeder thread to flush them at interpreter shutdown.
        jobs.cancel_join_thread()
        jobs.close()
        results.close()
    if errors:
        raise RuntimeError("worker failure:\n" + "\n".join(errors))
    return records
