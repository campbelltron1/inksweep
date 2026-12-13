"""v8-in (Youssef Nader's 8 µm reader, huggingface.co/YoussefMoNader/ink-8um-v8in, MIT).

Reference: ``ink8um.inference.predict_stack`` at revision ``d89166b4`` with one fix:

* window: 24 layers, ``s = L//2 + d - 12`` (layers ``d - 11.5 .. d + 11.5``); ``reverse`` flips the depth axis;
* intensities clipped to 0..200, then ``* float32(1/255)``;
* coverage = window maximum > 0, closed with a 7x7 ellipse; only 64 px tiles lying entirely inside it, stride 21
  (no edge-aligned tile);
* fp16 autocast on CUDA, sigmoid on the fp16 logits, bilinear resize to the tile if needed;
* blending with ``gkern(64, 1) / max``. **Stitching fix**: the released code divides the weighted sum by the number
  of overlapping tiles (``count += 1``), leaving a 21 px grid of +-10-19 % on every map; inksweep divides by the summed
  weight (``count += blend``), the one-line patch of EconLearn/vesuvius-first-letters-stage-loss
  (``patches/v8in-stitching-normalise-by-blend-weight.patch``, MIT). ``stitch="count"`` reproduces the released maps.

The model class (``ink8um.modeling.InkDetector``) and weights are fetched from the model repository at the pinned
revision and checked against their sha256 before import; nothing of them is copied into inksweep.
For an explicit override, point to model.safetensors in a trusted copy of the same layout. The configuration and
Python sources alongside it are included in the checkpoint record. Local overrides execute local model code.
"""
from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .checkpoints import V8IN_FILES
from .spec import ReaderSpec

CLIP_MAX = 200


def checkpoint_paths(paths: Any) -> list[Path]:
    """Expand a local model.safetensors to the same package layout as the pinned download."""
    files = [Path(paths)] if isinstance(paths, (str, os.PathLike)) else list(map(Path, paths))
    weights = [p for p in files if p.name == "model.safetensors"]
    if len(weights) != 1:
        raise ValueError("v8-in requires one model.safetensors")
    expected = [weights[0].parent / Path(key).relative_to("v8in") for key in V8IN_FILES]
    supplied = set(files)
    if len(supplied) != len(files) or not supplied.issubset(expected):
        raise ValueError("v8-in checkpoint files must belong to a single package without duplicates")
    return expected


def _load(paths: Any, device: torch.device | str) -> nn.Module:
    """Load the detector defined alongside these weights, even after loading another package."""
    files = checkpoint_paths(paths)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    folder = files[0].parent
    # The released modeling.py is self-contained. Read the source directly so neither an
    # existing ink8um import nor timestamp-based bytecode can override the selected file.
    source = folder / "ink8um/modeling.py"
    namespace = {"__name__": "_inksweep_v8in", "__file__": str(source)}
    exec(compile(source.read_bytes(), str(source), "exec", dont_inherit=True), namespace)
    model = namespace["InkDetector"].from_pretrained(str(folder))
    if (model.in_depth, model.tile_size, model.stride, model.clip_max) != (24, 64, 21, CLIP_MAX):
        raise ValueError("unexpected v8-in configuration")
    return model.eval().to(device)


def _preprocess(stack: torch.Tensor) -> torch.Tensor:
    """uint8 ``[B, 24, 64, 64]`` -> float32, clipped to 0..200 and scaled by float32(1/255)."""
    if stack.ndim == 3:
        stack = stack[None]
    return torch.clamp(stack, 0, CLIP_MAX).to(torch.float32).mul_(1.0 / 255.0)


def _forward(module: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    return module(batch)


def _postprocess(logits: torch.Tensor, *, tile: int) -> torch.Tensor:
    p = torch.sigmoid(logits).float()           # sigmoid in the logits' dtype (fp16 under autocast), as released
    if tuple(p.shape[-2:]) != (tile, tile):
        p = F.interpolate(p, size=(tile, tile), mode="bilinear")
    return p


def v8in_reader(released_stitching: bool = False) -> ReaderSpec:
    name = "v8in_released" if released_stitching else "v8in"
    return ReaderSpec(
        name=name, window_layers=24, voxel_size_um=8.0, tile=64, stride=21,
        load=_load, preprocess=_preprocess, forward=_forward, postprocess=partial(_postprocess, tile=64),
        batched=True, blend="v8in_gaussian", grid="inside_mask", min_weight=0.0, schedule="grid", skip_empty="none",
        stitch="count" if released_stitching else "threshold", zero_empty_columns=False,
        resample_tolerance=0.20, calibration="identity", reference_storage=None, amp_dtype=torch.float16,
        conv_tf32=None, matmul_precision=None, reference_batch=16, checkpoints=V8IN_FILES, family="v8in",
        citation="Y. Nader, v8-in (huggingface.co/YoussefMoNader/ink-8um-v8in), MIT", licence="MIT",
        notes=("released stitching (divide by tile count)" if released_stitching
               else "stitching fixed: divide by the summed blend weight (EconLearn patch)"),
    )


def builtin_readers() -> dict[str, ReaderSpec]:
    return {"v8in": v8in_reader(False), "v8in_released": v8in_reader(True)}
