"""The PHerc. 343 ensemble: one contrast stretch per model over all depths, the mean of per-model z-scores, images.

Transcription of ``ink/scripts/ensemble_maps.py`` and of the overlay step of ``make_submission_image.py``
(Nieuwlaar/pherc343-first-letters, MIT, Copyright (c) 2026 Erwin Nieuwlaar). All statistics come from the reading side;
the blind side is shown with the reading side's statistics, never its own.

* valid pixels: CT > 0 in every layer of the surface volume;
* per model: ``p1`` and ``p99.5`` of all valid pixels of all reading-side maps at the stat depths, exact from a
  histogram (129 bins for the 8-bit villa maps, 65536 bins for continuous values); pooled mean and SD (float64 sums,
  ``sd = sqrt(max(E[v^2] - mean^2, 0)) + 1e-6``);
* ensemble: mean of the models' z-scores ``(map - mean) / sd`` (float32, summed in recipe order); one ensemble stretch
  ``p1 .. p99.5`` over a fixed grid (every 8th row and column, from 4) of valid pixels at every depth where all
  models exist;
* CT: layer ``L//2 + d``, one stretch ``p1 .. p99.5`` of the valid pixels of layers ``L//2 - 15 .. L//2 + 15``;
* images: ``uint8(clip((x - lo) / (hi - lo), 0, 1) * 255)``, invalid pixels black, reading orientation = rotated
  180 degrees (configurable).

Outputs (the "ink outputs" contract plus extras): ``ink/ensemble.tif`` (the stretched ensemble at the display depth,
float32 [0, 1]), ``ink/ensemble/dNN.tif`` (raw z-mean per depth; ``blind/`` for the blind side),
``ink/preview_dNN.png`` (ensemble in yellow over the dimmed CT, 1 cm scale bar), ``ink/grey/*.png`` (the recipe's grey
images, named as the recipe names them), ``ink/stats.json`` (the recipe's statistics file) and ``ink/valid.tif``.
"""
from __future__ import annotations

import json
import math
import operator
import os
import shutil
import stat
import zlib
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from typing import Optional, Sequence

import numpy as np

from . import io as iox
from .tiling import depth_tag

P_LO, P_HI = 1.0, 99.5
FINE = 65536
SUB = 8
# the recipe's short names in its stats.json / image names
RECIPE_NAMES = {"dnative": "dnative", "hecate": "hecate", "ink9_s42": "ink9-42", "ink9_s43": "ink9-43"}
STYLES = {"dimmed-ct": dict(color=(255, 235, 120), alpha=0.9, threshold=0.35, full=0.75, ct_dim=0.45),
          "default": dict(color=(255, 140, 0), alpha=0.75, threshold=0.5, full=0.9, ct_dim=1.0)}


def pct_hist(hist: np.ndarray, values: np.ndarray, qs: Sequence[float]) -> list[float]:
    """``np.percentile`` (linear) computed exactly from a histogram over discrete values (recipe ``pct_hist``)."""
    c = np.cumsum(hist)
    n = int(c[-1])
    out = []
    for q in qs:
        pos = q / 100.0 * (n - 1)
        lo = int(math.floor(pos))
        fr = pos - lo
        i_lo = int(np.searchsorted(c, lo + 1))
        i_hi = int(np.searchsorted(c, min(lo + 2, n))) if fr > 0 else i_lo
        out.append(float(values[i_lo] + fr * (values[i_hi] - values[i_lo])))
    return out


def to8(m: np.ndarray, lo: float, hi: float, valid: np.ndarray, flip: tuple[bool, bool]) -> np.ndarray:
    """Recipe ``to8``: stretch, clip, 8 bit (truncating), invalid black, then the display flips (ud, lr)."""
    b = (np.clip((m - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    b[~valid] = 0
    return orient(b, flip)


def orient(a: np.ndarray, flip: tuple[bool, bool]) -> np.ndarray:
    if flip[0]:
        a = a[::-1]
    if flip[1]:
        a = a[:, ::-1]
    return np.ascontiguousarray(a)


def parse_flip(orientation: str) -> tuple[bool, bool]:
    """``reading`` (the recipe default: rows and columns reversed), ``raw``, ``ud`` or ``lr``."""
    return {"reading": (True, True), "both": (True, True), "raw": (False, False), "none": (False, False),
            "ud": (True, False), "lr": (False, True)}[orientation]


@dataclass
class EnsembleConfig:
    models: list[str]
    stat_depths: list[int]
    write_depths: list[int]
    display_depth: int = 1
    orientation: str = "reading"
    style: str = "dimmed-ct"
    area: Optional[tuple[int, int, int, int]] = None        # x0, y0, x1, y1 in raw render pixels (exclusive)
    voxel_um: Optional[float] = None
    bins: dict[str, str] = field(default_factory=dict)      # model -> "villa129" | "fine"
    grey: bool = True


def map_file(out: Path, model: str, side: str, d: int) -> Path:
    base = out / "ink" / model
    return (base if side == "reading" else base / "blind") / f"{depth_tag(d)}.tif"


def _ct_stats(surface: iox.SurfaceVolume, write_depths: Sequence[int]) -> tuple[np.ndarray, list, dict]:
    mid = surface.n_layers // 2
    lo_l, hi_l = max(0, mid - 15), min(surface.n_layers - 1, mid + 15)
    valid = np.zeros((surface.height, surface.width), bool)
    hist = np.zeros(256, np.int64)
    layers: dict[int, list[np.ndarray]] = {}
    for r0, blk in surface.iter_row_blocks(128):
        g = (blk > 0).all(0)
        valid[r0:r0 + blk.shape[1]] = g
        sel = blk[lo_l:hi_l + 1]
        hist += np.bincount(sel[:, g].ravel(), minlength=256)
        for d in write_depths:
            layers.setdefault(d, []).append(blk[mid + d])
    ct_lo, ct_hi = pct_hist(hist, np.arange(256, dtype=float), [P_LO, P_HI])
    ct = {d: np.concatenate(v, axis=0) for d, v in layers.items()}
    return valid, [ct_lo, ct_hi], dict(ct=ct, layers=[lo_l, hi_l], mid=mid)


def compute(out_dir: str | Path, surface: iox.SurfaceVolume, cfg: EnsembleConfig) -> dict:
    """The recipe's statistics, the ensemble maps and the images; returns the stats dict (also ``ink/stats.json``)."""
    out = Path(out_dir)
    flip = parse_flip(cfg.orientation)
    h, w = surface.height, surface.width
    valid, (ct_lo, ct_hi), ctx = _ct_stats(surface, sorted(set(cfg.write_depths) | {cfg.display_depth}))
    sub = np.zeros_like(valid)
    sub[SUB // 2::SUB, SUB // 2::SUB] = True
    sub &= valid
    stats: dict = dict(surface=surface.name, H=h, W=w, valid_px=int(valid.sum()),
                       ct=dict(p1=ct_lo, p99_5=ct_hi, layers=ctx["layers"]), models={})
    subs: dict[str, np.ndarray] = {}
    for model in cfg.models:
        villa = cfg.bins.get(model, "fine") == "villa129"
        hist = np.zeros(129 if villa else FINE, np.int64)
        s1 = s2 = 0.0
        n = 0
        ds, sv = [], []
        for d in cfg.stat_depths:
            p = map_file(out, model, "reading", d)
            if not p.is_file():
                continue
            m = iox.read_tif(p).astype(np.float32, copy=False)
            if m.shape != (h, w):
                raise ValueError(f"{p}: shape {m.shape} != surface {(h, w)}")
            v = m[valid]
            if villa:
                hist += np.bincount(np.rint(v * 128).astype(np.int64), minlength=129)[:129]
            else:
                hist += np.bincount(np.minimum((v * FINE).astype(np.int64), FINE - 1), minlength=FINE)
            s1 += float(v.sum(dtype=np.float64))
            s2 += float(np.square(v, dtype=np.float64).sum())
            n += v.size
            sv.append(m[sub].astype(np.float32))
            ds.append(d)
        if not ds:
            stats["models"][model] = dict(depths=[])
            continue
        values = (np.arange(129) / 128.0) if villa else (np.arange(FINE) / FINE)
        lo, hi = pct_hist(hist, values, [P_LO, P_HI])
        mu = s1 / n
        sd = math.sqrt(max(s2 / n - mu * mu, 0.0)) + 1e-6
        stats["models"][model] = dict(depths=ds, p1=lo, p99_5=hi, mean=mu, sd=sd, n_px=n,
                                      bins="villa129" if villa else "fine")
        subs[model] = np.stack(sv)
    ens_models = [m for m in cfg.models if stats["models"][m].get("depths")]
    common = sorted(set.intersection(*[set(stats["models"][m]["depths"]) for m in ens_models])) if ens_models else []
    ens: dict = dict(models=ens_models, depths=common)
    if len(ens_models) >= 2 and common:
        e = None
        for m in ens_models:
            s = stats["models"][m]
            idx = [s["depths"].index(d) for d in common]
            z = (subs[m][idx] - s["mean"]) / s["sd"]
            e = z if e is None else e + z
        e /= len(ens_models)
        ens["p1"], ens["p99_5"] = (float(x) for x in np.percentile(e.ravel(), [P_LO, P_HI]))
        ens["n_grid"] = int(e.size)
    stats["ensemble"] = ens
    stats["orientation"] = cfg.orientation
    iox.write_tif(out / "ink" / "valid.tif", valid.astype(np.uint8))

    for d in sorted(set(cfg.write_depths) | {cfg.display_depth}):
        ct = ctx["ct"][d].astype(np.float32)
        if cfg.grey:
            iox.write_png(out / "ink" / "grey" / f"{surface.name}__ct__d{d:+03d}.png",
                          to8(ct, ct_lo, ct_hi, valid, flip))
        for side, suffix in (("reading", ""), ("blind", "_blind")):
            acc, nmod = None, 0
            for model in cfg.models:
                s = stats["models"][model]
                if "p1" not in s:
                    continue
                p = map_file(out, model, side, d)
                if not p.is_file():
                    continue
                m = iox.read_tif(p).astype(np.float32, copy=False)
                if cfg.grey:
                    short = RECIPE_NAMES.get(model, model)
                    iox.write_png(out / "ink" / "grey" / f"{surface.name}__{short}{suffix}__d{d:+03d}.png",
                                  to8(m, s["p1"], s["p99_5"], valid, flip))
                if ens.get("p1") is not None and model in ens["models"]:
                    zc = (m - s["mean"]) / s["sd"]
                    acc = zc if acc is None else acc + zc
                    nmod += 1
            if ens.get("p1") is None or acc is None or nmod != len(ens["models"]):
                continue
            e = (acc / nmod).astype(np.float32)
            e_store = np.where(valid, e, np.float32(0))
            edir = out / "ink" / "ensemble" if side == "reading" else out / "ink" / "ensemble" / "blind"
            iox.write_tif(edir / f"{depth_tag(d)}.tif", e_store)
            if cfg.grey:
                iox.write_png(out / "ink" / "grey" / f"{surface.name}__ensemble{suffix}__d{d:+03d}.png",
                              to8(e, ens["p1"], ens["p99_5"], valid, flip))
            if side == "reading":
                u = np.clip((e - ens["p1"]) / max(ens["p99_5"] - ens["p1"], 1e-9), 0, 1).astype(np.float32)
                u[~valid] = 0
                if d == cfg.display_depth:
                    iox.write_tif(out / "ink" / "ensemble.tif", u)
                if d in cfg.write_depths or d == cfg.display_depth:
                    preview = overlay(ct, ct_lo, ct_hi, e, ens["p1"], ens["p99_5"], valid, flip, cfg, d,
                                      len(ens["models"]))
                    iox.write_png(out / "ink" / f"preview_{depth_tag(d)}.png", preview)
    # stats.json under the recipe's model names (dnative, hecate, ink9-42, ink9-43), so that the recipe's
    # make_submission_image.py can read it with --ink-stats
    out_stats = dict(stats)
    out_stats["models"] = {RECIPE_NAMES.get(m, m): dict(v, reader=m) for m, v in stats["models"].items()}
    out_stats["ensemble"] = dict(ens, models=[RECIPE_NAMES.get(m, m) for m in ens["models"]])
    iox.write_json(out / "ink" / "stats.json", out_stats)
    return out_stats


def overlay(ct: np.ndarray, ct_lo: float, ct_hi: float, e: np.ndarray, e_lo: float, e_hi: float, valid: np.ndarray,
            flip: tuple[bool, bool], cfg: EnsembleConfig, d: int, n_models: int) -> np.ndarray:
    """Ink in colour over the dimmed CT (the recipe's ``dimmed-ct`` overlay), with a 1 cm scale bar; BGR uint8."""
    import cv2

    st = STYLES[cfg.style]
    ct_u8 = (np.clip((ct - ct_lo) / max(ct_hi - ct_lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    ct_u8[~valid] = 0
    ink_u8 = (np.clip((e - e_lo) / max(e_hi - e_lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    ink_u8[~valid] = 0
    v = valid
    if cfg.area is not None:
        x0, y0, x1, y1 = cfg.area
        ct_u8, ink_u8, v = ct_u8[y0:y1, x0:x1], ink_u8[y0:y1, x0:x1], v[y0:y1, x0:x1]
    ct_r, ink_r, v_r = orient(ct_u8, flip), orient(ink_u8, flip), orient(v, flip)
    img = np.repeat(ct_r[..., None], 3, -1).astype(np.float32)
    if st["ct_dim"] != 1.0:
        img *= np.float32(st["ct_dim"])
    u = ink_r.astype(np.float32) / 255.0
    alpha = st["alpha"] * np.clip((u - st["threshold"]) / max(st["full"] - st["threshold"], 1e-6), 0, 1)
    r, g, b = st["color"]
    col = np.broadcast_to(np.array([b, g, r], np.float32), img.shape)
    img = img * (1 - alpha[..., None]) + col * alpha[..., None]
    img[~v_r] = 0
    panel = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    # bottom margin with a 1 cm scale bar and a one-line caption
    vox = cfg.voxel_um or 0.0
    margin = 70
    canvas = np.full((panel.shape[0] + margin, panel.shape[1], 3), 24, np.uint8)
    canvas[:panel.shape[0]] = panel
    y = panel.shape[0] + 20
    if vox > 0:
        bar = int(round(10000.0 / vox))
        x0b = 20
        cv2.rectangle(canvas, (x0b, y), (min(canvas.shape[1] - 1, x0b + bar), y + 10), (255, 255, 255), -1)
        cv2.putText(canvas, "1 cm", (x0b, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        xt = x0b + bar + 40
    else:
        xt = 20
    text = f"ink: mean z-score of {n_models} models, d = {d:+d}, stretch {e_lo:.2f}..{e_hi:.2f}"
    cv2.putText(canvas, text, (xt, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2, cv2.LINE_AA)
    return canvas


class DepthMeanInputError(ValueError):
    """Selected depth-mean inputs cannot refresh the requested maps."""


def _mean_index(value: int, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise DepthMeanInputError(f"{field} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise DepthMeanInputError(f"{field} must be an integer, got {value!r}") from exc


def _read_mean_map(path: Path) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as tif:
        # The default decode silently selects the first series and returns palette indices.
        if len(tif.pages) != 1 or len(tif.series) != 1 or len(tif.series[0].shape) != 2:
            raise ValueError("expected a single 2D ink map")
        page = tif.pages[0]
        if page.photometric == tifffile.PHOTOMETRIC.PALETTE:
            raise ValueError("palette indices cannot be used as ink values")
        size = tif.filehandle.size
        if any(offset + count > size for offset, count in zip(page.dataoffsets, page.databytecounts)):
            raise ValueError("truncated TIFF data")
        return tif.asarray()


def _mean_window(files: Sequence[Path]) -> np.ndarray:
    acc = None
    for path in files:
        try:
            image = _read_mean_map(path)
        except (OSError, ValueError, RuntimeError, zlib.error) as exc:
            raise DepthMeanInputError(f"cannot decode {path}: {exc}") from exc
        if image.ndim != 2 or not image.size:
            raise DepthMeanInputError(f"{path} has shape {image.shape}, expected a 2D ink map")
        if acc is not None and image.shape != acc.shape:
            raise DepthMeanInputError(f"{path} has shape {image.shape}, expected {acc.shape} from {files[0]}")
        if image.dtype.kind not in "buif":
            raise DepthMeanInputError(f"{path} must contain real samples, got {image.dtype}")
        # Check the sum to catch non-finite inputs and overflow in either the cast or addition.
        with np.errstate(over="ignore", invalid="ignore"):
            if acc is None:
                # Own the accumulator even when the decoder reuses a float32 buffer.
                acc = image.astype(np.float32)
            else:
                np.add(acc, image, out=acc, dtype=np.float32)
        # Reductions propagate NaNs without allocating a full-size mask.
        if not np.isfinite(acc.min()) or not np.isfinite(acc.max()):
            raise DepthMeanInputError(f"non-finite depth sum while adding {path}")
        del image
    acc /= len(files)
    return acc


def _input_id(path: Path) -> Optional[tuple[int, int, int, int, int]]:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _publish_depth_maps(staged: list[tuple[Path, Path]], retained: set[Path],
                        sources: dict[Path, Optional[tuple[int, int, int, int, int]]]) -> None:
    """Restore directory entries after a publication error or interrupt."""
    # Overlapping windows can read different versions of the same inode.
    # Check before creating hard-link backups, which can change ctime.
    for source, original in sources.items():
        if _input_id(source) != original:
            raise DepthMeanInputError(f"input changed while computing depth means: {source}")

    # Finish all backup writes before changing any live directory entry.
    prepared = []
    for temporary, target in staged:
        backup = temporary.with_suffix(".previous")
        if target.is_symlink():
            backup.symlink_to(target.readlink())
        elif target.exists():
            # Replacement unlinks the old name. Keep its inode without copying a full map.
            try:
                backup.hardlink_to(target)
            except OSError:
                shutil.copy2(target, backup)
        else:
            backup = None
        prepared.append((temporary, target, backup))

    attempted = []
    created = []
    try:
        published = {}
        for temporary, target, backup in prepared:
            missing = []
            for parent in (target.parent, *target.parent.parents):
                if parent.is_dir():
                    break
                missing.append(parent)
            for directory in reversed(missing):
                directory.mkdir()
                created.append(directory)

            installed = temporary.lstat()
            attempted.append((temporary, target, backup, installed))
            temporary.replace(target)
            published[installed.st_dev, installed.st_ino] = target

        # A rename or mkdir can redirect a selected symlink, even in an
        # incomplete window. Check actual filesystem lookup while we can undo it.
        for source, original in sources.items():
            current = _input_id(source)
            identity = current[:2] if current else None
            if identity != (original[:2] if original else None):
                output = published.get(identity, "output directory")
                raise DepthMeanInputError(f"{output} overlaps a selected input map: {source}")
    except (DepthMeanInputError, OSError, KeyboardInterrupt) as exc:
        for temporary, target, backup, installed in reversed(attempted):
            try:
                # An interrupt can arrive on either side of the atomic rename.
                try:
                    temporary.lstat()
                except FileNotFoundError:
                    pass
                else:
                    continue
                if not os.path.samestat(target.lstat(), installed):
                    raise OSError("destination changed after publication")
                if backup is None:
                    target.unlink()
                else:
                    backup.replace(target)
            except (OSError, KeyboardInterrupt) as rollback_error:
                if backup is not None:
                    retained.add(backup.parent)
                    exc.add_note(f"Could not restore {target} from {backup}: {rollback_error}")
                else:
                    exc.add_note(f"Could not remove {target}: {rollback_error}")
        for directory in reversed(created):
            try:
                directory.rmdir()
            except (OSError, KeyboardInterrupt) as cleanup_error:
                exc.add_note(f"Could not remove {directory}: {cleanup_error}")
        raise


def depth_mean(out_dir: str | Path, model: str, offsets: Sequence[int], depths: Sequence[int],
               new_name: Optional[str] = None) -> str:
    """A derived model whose map at ``d`` is the mean of ``model`` at ``d + offset`` (e.g. Hecate's +-1 ensemble or
    the z-window average of ``zavg_infer.sh``); written as ``ink/<new_name>/dNN.tif`` (and ``blind/``).

    Complete windows require 2D ink maps and output directories distinct from the source model
    directories and from each other. Incomplete windows are skipped unless a requested output TIFF already exists.
    The compressed outputs are staged on their destination filesystems before publication.
    """
    # Widen NumPy integers before addition so a window cannot wrap to another TIFF.
    depths = [_mean_index(d, "depth") for d in depths]
    offsets = [_mean_index(o, "offset") for o in offsets]
    if not offsets:
        raise DepthMeanInputError("depth mean requires at least one offset")
    out = Path(out_dir)
    name = new_name or f"{model}_dmean{'_'.join(str(o) for o in offsets)}"
    # Receipt lookup assumes that the selected name owns both output directories.
    if Path(name).name != name or name == "..":
        raise DepthMeanInputError(f"expected a single model name for --name, got {name!r}")
    if name.casefold() == "ensemble":
        raise DepthMeanInputError("the ensemble output name is reserved. Use a different --name")
    source_directories = [
        directory for side in ("reading", "blind")
        if (directory := map_file(out, model, side, 0).parent).is_dir()
    ]
    jobs = []
    sources = {}
    unique_depths = dict.fromkeys(depths)
    for side in ("reading", "blind"):
        for d in unique_depths:
            target = map_file(out, name, side, d)
            files = [map_file(out, model, side, d + o) for o in offsets]
            for path in files:
                if path not in sources:
                    sources[path] = _input_id(path)
            missing = next((path for path in files if sources[path] is None), None)
            if missing is None:
                # Replacing a sweep TIFF would leave its resume marker certifying a derived map.
                marker = out / "ink" / name / ".done" / f"{side}_{depth_tag(d)}.json"
                try:
                    marker.lstat()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise DepthMeanInputError(f"cannot check sweep receipt {marker}: {exc}") from exc
                else:
                    raise DepthMeanInputError(f"{target} has a sweep receipt at {marker}. Use a different --name")
                jobs.append((target, files))
            elif target.is_file():
                raise DepthMeanInputError(
                    f"cannot refresh {target}: missing input {missing}. Restore the input or use a new --name"
                )

    if not jobs:
        return name

    reading_directory = map_file(out, name, "reading", 0).parent
    blind_directory = map_file(out, name, "blind", 0).parent
    ensemble_dirs = [map_file(out, "ensemble", side, 0).parent for side in ("reading", "blind")]
    for directory in (reading_directory, blind_directory):
        if directory.is_symlink():
            raise DepthMeanInputError(f"output directory is a symlink: {directory}. Use a different --name")
        if directory.is_dir() and any(p.is_dir() and p.samefile(directory) for p in ensemble_dirs):
            raise DepthMeanInputError(f"{directory} overlaps ensemble outputs. Use a different --name")
    if (reading_directory.is_dir() and blind_directory.is_dir()
            and reading_directory.samefile(blind_directory)):
        raise DepthMeanInputError(
            f"reading and blind output directories overlap: {reading_directory} and {blind_directory}"
        )

    replacement_flags = stat.UF_IMMUTABLE | stat.SF_IMMUTABLE | stat.UF_APPEND | stat.SF_APPEND
    ancestors = {}
    for directory in dict.fromkeys(target.parent for target, _ in jobs):
        if directory.is_dir() and any(directory.samefile(source) for source in source_directories):
            raise DepthMeanInputError(f"output directory overlaps a source model directory: {directory}")
        for parent in (directory, *directory.parents):
            if parent.is_dir():
                if getattr(parent.stat(), "st_flags", 0) & replacement_flags:
                    raise DepthMeanInputError(f"output parent cannot be modified because of file flags: {parent}")
                ancestors[directory] = parent
                break
            if parent.exists() or parent.is_symlink():
                raise DepthMeanInputError(f"output parent is not a directory: {parent}")

    for target, _ in jobs:
        # Rename replaces the directory entry, so check any symlink's own metadata.
        try:
            entry = target.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(entry.st_mode):
            raise DepthMeanInputError(f"output TIFF path is a directory: {target}")
        if not (stat.S_ISREG(entry.st_mode) or stat.S_ISLNK(entry.st_mode)):
            raise DepthMeanInputError(f"expected a regular output TIFF or symlink: {target}")
        if getattr(entry, "st_flags", 0) & replacement_flags:
            raise DepthMeanInputError(f"output TIFF cannot be replaced because of file flags: {target}")

    retained: set[Path] = set()

    def clean_staging(directory: Path, _exc_type, exc, _traceback) -> None:
        if directory in retained:
            return
        try:
            shutil.rmtree(directory)
        except (OSError, KeyboardInterrupt) as cleanup_error:
            note = f"Could not remove staging directory {directory}: {cleanup_error}"
            if exc is None:
                cleanup_error.add_note(note)
                raise
            exc.add_note(note)

    with ExitStack() as stack:
        staging_dirs = {}
        staged = []
        for target, files in jobs:
            # Use the nearest existing destination ancestor so staging needs
            # neither a cross-filesystem rename nor early output directories.
            ancestor = ancestors[target.parent]
            if ancestor not in staging_dirs:
                directory = Path(mkdtemp(prefix=".depth-mean-", dir=ancestor))
                stack.push(partial(clean_staging, directory))
                staging_dirs[ancestor] = directory
            temporary = staging_dirs[ancestor] / f"{len(staged)}.tif"
            iox.write_tif(temporary, _mean_window(files))
            staged.append((temporary, target))

        _publish_depth_maps(staged, retained, sources)
    return name


def ensemble_bins(ink_json: dict) -> dict[str, str]:
    """Which histogram each model's stretch uses, from the readers recorded in ``ink.json``."""
    bins = {}
    for name, r in ink_json.get("readers", {}).items():
        spec = r.get("spec", {})
        emulated = ink_json.get("settings", {}).get("reference_storage") and spec.get("reference_storage") == "u8_floor"
        bins[name] = "villa129" if emulated and spec.get("calibration") == "label_smoothing_0.5" else "fine"
    return bins


def load_ink_json(out_dir: str | Path) -> dict:
    p = Path(out_dir) / "ink.json"
    return json.loads(p.read_text()) if p.is_file() else {}
