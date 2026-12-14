"""Render a tifxyz mesh into a surface volume (a stack of layers along the mesh normal) without VC3D.

Port of the clean-room Python renderer of EconLearn/vesuvius-first-letters-stage-loss (``tools/g12lib.py``, MIT,
Copyright (c) 2026 Jude Wallis), which reimplements the *behaviour* of ``vc_render_tifxyz`` (linear mode) from its
documentation and measured outputs; no VC3D code is used. Its author validated it against an organiser render
(PHerc1447 w058: r 0.99987, every voxel within one grey level); it is not bit-identical to VC3D.

Conventions (those of ``vc_render_tifxyz``):

* a tifxyz folder holds ``x.tif``, ``y.tif``, ``z.tif`` (level-0 voxel position of each grid node; -1 = no node) and
  ``meta.json`` with ``scale = [sx, sy]`` (grid nodes per surface voxel along columns and rows);
* the rounded canvas is centred on the mesh, with pixel steps ``(sy, sx) / render_scale`` in grid units
  and bilinear interpolation between the four nodes;
* normal: ``N = (P[r, c+1] - P[r, c-1]) x (P[r+1, c] - P[r-1, c])`` at the nearest node, normalised;
* layer ``i`` of ``n`` samples the CT at ``(i - (n - 1) / 2) * step`` voxels along ``N`` (``--flip-normals``: along
  ``-N``), trilinear, zero outside the volume, truncated to uint8.

Depth index ``d = i - n // 2`` increases with the layer index. To keep +d away from the scroll axis,
``--normal-sign auto`` measures the share of outward normals against the scroll's umbilicus and accounts for
the sign of the layer step when deciding whether to flip. It ignores tangent
normals and refuses meshes with a share between 0.2 and 0.8 or no radial measurements unless ``--force``. A forced render
with no measurement keeps the original sign. ``keep`` renders like ``vc_render_tifxyz`` without
``--flip-normals`` (the PHerc. 343 render), ``flip`` like ``--flip-normals``. The decision and the measured share are
written to ``surface.json``. (For model-order renders others use ``flip-normals = not left_handed_coordinates``; with the
contract's +d-outward stacks the readers' reading side is then the ``reverse`` orientation.)

CT access: level-0 chunks of an OME-Zarr v2 volume (local path or HTTPS URL of the open-data bucket), fetched once
into a disk cache. A missing chunk (HTTP 404) is recorded, never cached as zeros; if the volume's coarse level shows
data where a level-0 chunk is missing, the render stops (a fetch failure, not empty space).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import partial
from http.client import IncompleteRead
from io import BytesIO
from itertools import chain, islice, product
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Iterable, Optional, Sequence

import numpy as np

from . import __version__
from . import io as iox


# ----------------------------------------------------------------------------------------------- mesh geometry
def load_tifxyz(folder: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, dict]:
    """``P`` (H, W, 3) float32 XYZ with NaN at missing nodes, the validity mask, ``meta.json``."""
    import tifffile

    p, valid, meta = _load_grid(folder)
    path = Path(folder) / "mask.tif"
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        if path.is_symlink():
            raise
        return p, valid, meta

    with stream, tifffile.TiffFile(stream) as tif:
        # As in vc_reader, use the first page of a multi-page mask.
        page = tif.pages[0]
        if len(page.shape) != 2 or page.dtype.kind not in "buif" or page.photometric == tifffile.PHOTOMETRIC.PALETTE:
            raise ValueError(f"{path}: expected a single-channel mask")
        h, w = valid.shape
        mh, mw = page.shape
        if mh < h or mw < w or mh % h or mw % w:
            raise ValueError(f"{path}: mask shape {page.shape} must be a whole multiple of {valid.shape}")
        if any(offset + count > tif.filehandle.size for offset, count in zip(page.dataoffsets, page.databytecounts)):
            raise ValueError(f"{path}: truncated mesh mask")
        mask = page.asarray(out="memmap")
        # One zero anywhere in a vertex's block excludes it, even on a finer grid.
        valid &= mask.reshape(h, mh // h, w, mw // w).all(axis=(1, 3))
    np.copyto(p, np.nan, where=~valid[..., None])
    return p, valid, meta


def _load_grid(folder: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, dict]:
    import tifffile

    d = Path(folder)
    x = tifffile.imread(d / "x.tif").astype(np.float32)
    y = tifffile.imread(d / "y.tif").astype(np.float32)
    z = tifffile.imread(d / "z.tif").astype(np.float32)
    meta = json.loads((d / "meta.json").read_text())
    p = np.stack([x, y, z], -1)
    valid = (x != -1) & np.isfinite(x) & ~((x == 0) & (y == 0) & (z == 0))
    p[~valid] = np.nan
    return p, valid, meta


def vertex_normals(p: np.ndarray) -> np.ndarray:
    """``(P[r, c+1] - P[r, c-1]) x (P[r+1, c] - P[r-1, c])``; NaN on the border and next to missing nodes."""
    n = np.full(p.shape, np.nan, np.float32)
    xv = p[1:-1, 2:] - p[1:-1, :-2]
    yv = p[2:, 1:-1] - p[:-2, 1:-1]
    n[1:-1, 1:-1] = np.cross(xv, yv)
    return n


_GridScale = float | tuple[float, float]


def _scale_xy(grid_scale: _GridScale) -> tuple[float, float]:
    """Accept a scalar for square grids or an (x, y) pair in tifxyz order."""
    return grid_scale if isinstance(grid_scale, tuple) else (grid_scale, grid_scale)


def _raster_scales(scale: float, render_scale: float) -> tuple[float, float]:
    # The stored scales are floats. Keep extreme ratios that only fit in float64.
    with np.errstate(over="ignore", under="ignore"):
        grid, zoom = float(np.float32(scale)), float(np.float32(render_scale))
    if 0 < grid < math.inf and 0 < zoom < math.inf:
        return grid, zoom
    return scale, render_scale


def render_shape(p: np.ndarray, grid_scale: _GridScale, render_scale: float = 1.0) -> tuple[int, int]:
    max_index = int(np.iinfo(np.intp).max)

    def dimension(size: int, scale: float) -> int:
        grid, zoom = _raster_scales(scale, render_scale)
        scaled = size * (zoom / grid)
        if not math.isfinite(scaled) or scaled > max_index:
            raise ValueError("raster dimension exceeds the NumPy index range")
        # Nearest pixel, with half ties rounded up. Truncation can lose a whole
        # row or column even at a nominal 20 pixels per node (float32 0.05).
        return math.floor(scaled + 0.5)

    sx, sy = _scale_xy(grid_scale)
    height, width = dimension(p.shape[0], sy), dimension(p.shape[1], sx)
    # Bilinear interpolation creates a float64 XYZ array before casting to float32.
    bytes_per_pixel = 3 * np.dtype(np.float64).itemsize
    if height * width > max_index // bytes_per_pixel:
        raise ValueError("raster interpolation exceeds the NumPy index range")
    return height, width


def _grid_axis(pixels: np.ndarray, nodes: int, size: int, scale: float, render_scale: float) -> np.ndarray:
    grid, zoom = _raster_scales(scale, render_scale)
    step = grid / zoom
    # Centre the entire canvas, including when sampling just one planning block.
    # The surface centre and first pixel are stored in float32 surface units.
    with np.errstate(over="ignore", under="ignore"):
        centre = float(np.float32(0.5 * nodes / grid))
        first = float(np.float32(-0.5 * (size - 1) / zoom))
    if not (math.isfinite(centre) and math.isfinite(first)) or centre < np.finfo(np.float32).tiny:
        # Compute in grid units if large or tiny scales lose the surface centre.
        origin = 0.5 * (nodes - (size - 1) * step)
    else:
        origin = (centre + first) * grid
    return (origin + pixels.astype(np.float64) * step).astype(np.float32)


def surface_at_pixels(p: np.ndarray, n: np.ndarray, rows: np.ndarray, cols: np.ndarray, grid_scale: _GridScale,
                      render_scale: float = 1.0, pix_off: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear positions and nearest-node unit normals, NaN where invalid.

    By default centre the full canvas. An explicit offset uses (pixel + pix_off) * scale / render_scale.
    """
    sx, sy = _scale_xy(grid_scale)
    if pix_off is None:
        height, width = render_shape(p, grid_scale, render_scale)
        gr = _grid_axis(rows, p.shape[0], height, sy, render_scale)
        gc = _grid_axis(cols, p.shape[1], width, sx, render_scale)
    else:
        gr = (rows.astype(np.float64) + pix_off) * (sy / render_scale)
        gc = (cols.astype(np.float64) + pix_off) * (sx / render_scale)
    return _interpolate_grid(p, n, gr, gc)


def _interpolate_grid(p: np.ndarray, n: np.ndarray, gr: np.ndarray, gc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    GR, GC = np.meshgrid(gr, gc, indexing="ij")
    h, w = p.shape[:2]
    # At the last node use the final cell with weight one, never extrapolate.
    ok = (GR >= 0) & (GC >= 0) & (GR <= h - 1) & (GC <= w - 1) & (h >= 2) & (w >= 2)
    r0c = np.clip(np.floor(GR).astype(np.int64), 0, h - 2)
    c0c = np.clip(np.floor(GC).astype(np.int64), 0, w - 2)
    fr = (GR - r0c)[..., None]
    fc = (GC - c0c)[..., None]
    p00, p01 = p[r0c, c0c], p[r0c, c0c + 1]
    p10, p11 = p[r0c + 1, c0c], p[r0c + 1, c0c + 1]
    pts = (p00 * (1 - fr) * (1 - fc) + p01 * (1 - fr) * fc + p10 * fr * (1 - fc) + p11 * fr * fc).astype(np.float32)
    rn = np.clip(np.rint(GR).astype(np.int64), 0, h - 1)
    cn = np.clip(np.rint(GC).astype(np.int64), 0, w - 1)
    nrm = n[rn, cn].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        nrm = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)
    pts[~ok] = np.nan
    nrm[~ok] = np.nan
    return pts, nrm


def load_umbilicus(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load finite control points with one axis position per z, sorted by z."""
    cp = json.loads(Path(path).read_text())["control_points"]
    if not cp:
        raise ValueError(f"{path}: umbilicus needs at least one control point")
    points = np.array([(q["z"], q["x"], q["y"]) for q in cp], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: umbilicus control points must be finite")

    z, x, y = points[np.argsort(points[:, 0])].T
    same_height = z[1:] == z[:-1]
    conflicting = same_height & ((x[1:] != x[:-1]) | (y[1:] != y[:-1]))
    if conflicting.any():
        height = z[1:][conflicting][0]
        raise ValueError(f"{path}: conflicting umbilicus control points at the same z ({height:g})")
    keep = np.r_[True, ~same_height]
    return z[keep], x[keep], y[keep]


def outward_fraction(pts: np.ndarray, nrm: np.ndarray, umb: tuple[np.ndarray, np.ndarray, np.ndarray],
                     every: int = 4) -> tuple[float, int]:
    """Outward share and count among samples with a nonzero radial normal component."""
    if pts.shape != nrm.shape:
        raise ValueError("points and normals must have the same grid shape")
    return _block_outward_fraction([(pts[::every, ::every], nrm[::every, ::every])], umb)


def _block_outward_fraction(blocks: Iterable[tuple[np.ndarray, np.ndarray]],
                            umb: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[float, int]:
    outward = count = 0
    for points, normals in blocks:
        votes, samples = _radial_votes(points, normals, umb)
        outward += votes
        count += samples
    return (outward / count, count) if count else (float("nan"), 0)


def _radial_votes(points: np.ndarray, normals: np.ndarray,
                  umb: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[int, int]:
    zu, xu, yu = umb
    # Limit both dimensions since a single row can exceed the sample budget.
    limit = 32768
    rows = max(1, limit // max(1, points.shape[1]))
    outward = count = 0
    for top in range(0, len(points), rows):
        for left in range(0, points.shape[1], limit):
            block = np.s_[top:top + rows, left:left + limit]
            q = points[block].reshape(-1, 3)
            m = normals[block].reshape(-1, 3)
            ok = np.isfinite(q).all(1) & np.isfinite(m).all(1)
            q, m = q[ok], m[ok]
            dx = q[:, 0] - np.interp(q[:, 2], zu, xu)
            dy = q[:, 1] - np.interp(q[:, 2], zu, yu)
            length = np.sqrt(dx * dx + dy * dy) + 1e-9
            dx /= length
            dy /= length
            radial_dot = m[:, 0] * dx + m[:, 1] * dy
            finite = np.isfinite(radial_dot)
            outward += int(np.count_nonzero(finite & (radial_dot > 0)))
            count += int(np.count_nonzero(finite & (radial_dot != 0)))
    return outward, count


# ----------------------------------------------------------------------------------------------- CT chunks
def _read_marker(marker: Path, identity: bytes) -> bytes:
    # One extra byte distinguishes an exact match from a valid prefix with trailing data.
    limit = len(identity) + 1
    with marker.open("rb", buffering=limit) as stream:
        return stream.read(limit)


def _claim_marker(marker: Path, identity: bytes) -> bytes:
    """Publish a complete marker without replacing another process's claim."""
    with TemporaryDirectory(dir=marker.parent, prefix=".ct-claim-") as tmp:
        claim = Path(tmp) / marker.name
        claim.write_bytes(identity)
        try:
            os.link(claim, marker)
        except FileExistsError:
            pass
    return _read_marker(marker, identity)


def _check_export_marker(marker: Path, identity: bytes) -> None:
    folder = marker.parent
    folder.mkdir(parents=True, exist_ok=True)
    try:
        recorded = _read_marker(marker, identity)
    except FileNotFoundError:
        if any(not p.name.startswith(".ct-claim-") for p in folder.iterdir()):
            # A concurrent exporter may have claimed the directory and started writing.
            try:
                recorded = _read_marker(marker, identity)
            except FileNotFoundError:
                raise ValueError(f"{folder}: existing CT export has no source or layout marker. "
                                 "Use an empty export destination.") from None
        else:
            recorded = _claim_marker(marker, identity)
    if recorded != identity:
        raise ValueError(f"{folder}: CT export belongs to a different volume or array layout. "
                         "Use a separate export destination.")


def _chunk_file_size(path: Path) -> int:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path}: expected a regular CT chunk file")
    return info.st_size


def _open_history(path: str, flags: int) -> int:
    # Follow working links, but never create a file through a dangling one.
    existing = flags & ~os.O_CREAT
    try:
        return os.open(path, existing)
    except FileNotFoundError:
        try:
            return os.open(path, flags | os.O_EXCL)
        except FileExistsError:
            # A concurrent writer created the history, or the link is still dangling.
            return os.open(path, existing)


def _missing_chunk(root: str, path: str) -> bool:
    # ENOENT can also mean a dangling link. Find the nearest existing
    # entry without following links, then verify any linked parent resolves.
    entry = path
    while entry != root:
        try:
            mode = os.lstat(entry).st_mode
        except FileNotFoundError:
            entry = os.path.dirname(entry)
            continue
        if entry == path:
            return False
        if stat.S_ISLNK(mode):
            os.stat(entry)
        return True
    os.stat(root)
    return True


class ChunkStore:
    """Level-0 chunks of an OME-Zarr v2 uint8 volume (local folder or HTTPS URL), cached on disk.

    404 = absent (listed in ``.absent``, never written as zeros). Retry transient fetch errors.
    Sampling only reads cached boxes, so it can skip loading the fetch history in each process.
    """

    def __init__(self, volume: str, cache: str | os.PathLike, workers: int = 32, level: str = "0",
                 *, load_absent: bool = True) -> None:
        if workers < 1:
            raise ValueError("fetch workers must be positive")
        self.volume = volume.rstrip("/")
        # Keep metadata, cache identity and subsequent reads on the same local roots
        # even if a directory symlink moves or the process changes working directory.
        self._level_target: Path | None = None
        if not self._is_url():
            self.volume = str(Path(volume).resolve(strict=True))
            level_path = Path(self.volume) / str(level)
            target = level_path.resolve(strict=True)
            if target != level_path:
                self._level_target = target
        self.level = level
        self.cache = Path(cache)
        self.workers = workers
        metadata_key = f"{level}/.zarray"
        self._zarray_bytes = self._get_bytes(metadata_key)
        try:
            self.meta = json.loads(self._zarray_bytes, parse_constant=_reject_json_constant)
        except ValueError as exc:
            raise ValueError(f"{volume}: invalid CT {metadata_key} metadata: {exc}") from exc
        if not isinstance(self.meta, dict):
            raise ValueError(f"{volume}: CT .zarray metadata must be a JSON object")
        version = self.meta.get("zarr_format", 2)
        if type(version) is not int or version != 2:
            raise ValueError(f"{volume}: invalid CT zarr_format {version!r}: expected integer 2")
        if self.meta.get("dtype") not in ("|u1", "uint8"):
            raise ValueError(f"{volume}: dtype {self.meta.get('dtype')} is not uint8")
        max_index = int(np.iinfo(np.intp).max)
        self.shape = self._dimensions("shape", minimum=0, maximum=max_index)
        self.chunks = self._dimensions("chunks", minimum=1, maximum=max_index)
        self.chunk_bytes = prod(self.chunks)  # uint8, including padding in edge chunks
        if self.chunk_bytes > max_index:
            raise ValueError(f"{volume}: invalid CT chunks: chunk byte size exceeds the NumPy index range")
        self.sep = self.meta.get("dimension_separator", ".")
        if self.sep not in (".", "/"):
            raise ValueError(f"{volume}: invalid CT dimension_separator {self.sep!r}: expected '.' or '/'")
        self.order = self.meta.get("order", "C")
        if self.order not in ("C", "F"):
            raise ValueError(f"{volume}: invalid CT order {self.order!r}: expected 'C' or 'F'")
        self.fill_value = self.meta.get("fill_value")
        if self.fill_value is None:
            self.fill_value = 0
        elif (
            type(self.fill_value) not in (int, float)
            or not 0 <= self.fill_value <= 255
            or self.fill_value != int(self.fill_value)
        ):
            raise ValueError(f"{volume}: invalid CT fill_value {self.fill_value!r}: "
                             "expected null or an integer from 0 to 255")
        comp = self.meta.get("compressor")
        if comp is not None:
            if not isinstance(comp, dict) or not isinstance(comp.get("id"), str) or not comp["id"]:
                raise ValueError(f"{volume}: invalid CT compressor: expected null or a codec object with an id")
            import numcodecs

            self.codec = numcodecs.get_codec(comp)
        else:
            self.codec = None
        filters = self.meta.get("filters")
        if filters is not None and (
            not isinstance(filters, list)
            or any(not isinstance(filt, dict) or not isinstance(filt.get("id"), str) or not filt["id"]
                   for filt in filters)
        ):
            raise ValueError(f"{volume}: invalid CT filters: expected null or a list of codec objects with ids")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.cache = self.cache.resolve(strict=True)
        self.absent_file = self.cache / ".absent"
        self._check_cache_source()
        self.absent: set[str] = set()
        if load_absent and os.path.lexists(self.absent_file):
            # Carry a key across block boundaries without materializing the full history.
            partial = ""
            with self.absent_file.open() as history:
                while block := history.read(64 * 1024):
                    keys = (partial + block).split()
                    partial = "" if block[-1].isspace() else keys.pop()
                    self.absent.update(keys)
                    del keys
            if partial:
                self.absent.add(partial)
        self.lock = threading.Lock()
        self.fetched_bytes = 0

    def _dimensions(self, field: str, minimum: int, maximum: int) -> tuple[int, int, int]:
        values = self.meta.get(field)
        if not isinstance(values, list) or len(values) != 3 or any(
            type(value) is not int or not minimum <= value <= maximum for value in values
        ):
            raise ValueError(f"{self.volume}: invalid CT {field}: expected three integers from {minimum} to {maximum}")
        return values[0], values[1], values[2]

    def _check_cache_source(self) -> None:
        self.volume_identity = hashlib.sha256(json.dumps(self.volume).encode()).hexdigest().encode() + b"\n"
        source = json.dumps([self.volume, str(self.level)]).encode()
        layout = {
            "zarr_format": self.meta.get("zarr_format", 2),
            "shape": self.shape,
            "chunks": self.chunks,
            "dimension_separator": self.sep,
            "order": self.order,
            "fill_value": self.fill_value,
            "compressor": self.meta.get("compressor") or None,
            "filters": self.meta.get("filters") or [],
        }
        # A linked level can move independently of the volume. Preserve existing
        # cache markers for ordinary directories and remote volumes.
        if self._level_target is not None:
            layout["level_target"] = str(self._level_target)
        # Both accepted dtype spellings denote the same one-byte unsigned values.
        legacy_identity = hashlib.sha256(source).hexdigest().encode() + b"\n"
        layout_digest = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest().encode()
        identity = b"v2 " + legacy_identity.rstrip() + b" " + layout_digest + b"\n"
        self.cache_identity = identity
        marker = self.cache / ".ct-source"
        try:
            cached = _read_marker(marker, identity)
        except FileNotFoundError:
            # A dangling .absent link may bring back another volume's history.
            if os.path.lexists(self.absent_file) or any(p.name.isdigit() for p in self.cache.iterdir()):
                # A concurrent opener may have claimed the cache and started writing chunks.
                try:
                    cached = _read_marker(marker, identity)
                except FileNotFoundError:
                    raise ValueError(f"{self.cache}: existing cache has no CT source marker. "
                                     "Use an empty cache directory.") from None
            else:
                cached = _claim_marker(marker, identity)
        if cached == legacy_identity:
            raise ValueError(f"{self.cache}: cache marker has no array layout. Use an empty cache directory.")
        if cached != identity:
            raise ValueError(f"{self.cache}: cache belongs to a different CT volume or level, or array layout. "
                             "Use a separate cache directory.")

    def _is_url(self) -> bool:
        return self.volume.startswith(("http://", "https://"))

    def _get_bytes(self, key: str) -> bytes:
        if self._is_url():
            req = urllib.request.Request(f"{self.volume}/{key}", headers={"User-Agent": f"inksweep/{__version__}"})
            source = urllib.request.urlopen(req, timeout=120)
        else:
            prefix = f"{self.level}/"
            if self._level_target is not None and key.startswith(prefix):
                path = self._level_target / key.removeprefix(prefix)
            else:
                path = Path(self.volume) / key
            source = path.open("rb", buffering=0)
        with source:
            # Zarr metadata (including .zarray during construction) and compressed
            # chunks have no fixed wire size.
            if key.rsplit("/", 1)[-1].startswith(".") or self.codec is not None:
                return source.read()

            # One extra byte proves a size mismatch. Don't allocate a whole
            # chunk from metadata alone when the source may be much shorter.
            limit = self.chunk_bytes + 1
            block_size = 1024 * 1024
            if limit > block_size and not self._is_url():
                # Keep a single read for large local files of the expected size.
                if os.fstat(source.fileno()).st_size == self.chunk_bytes:
                    return source.read(limit)
            data = BytesIO(source.read(min(limit, block_size)))
            data.seek(0, os.SEEK_END)
            while data.tell() < limit:
                block = source.read(min(limit - data.tell(), block_size))
                if not block:
                    # Unlike read(), HTTPResponse.read(n) can silently return
                    # EOF with part of Content-Length still outstanding.
                    if getattr(source, "length", None):
                        raise IncompleteRead(data.getvalue(), source.length)
                    break
                data.write(block)
            return data.getvalue()

    def key(self, c: tuple[int, int, int]) -> str:
        return self.sep.join(str(v) for v in c)

    def path(self, c: tuple[int, int, int]) -> Path:
        return self.cache / f"{c[0]}/{c[1]}/{c[2]}"

    def _is_sparse_chunk(self, key: str) -> bool:
        level = str(self._level_target) if self._level_target else os.path.join(self.volume, str(self.level))
        return _missing_chunk(level, os.path.join(level, key))

    def _fetch(self, c: tuple[int, int, int]) -> None:
        k = self.key(c)
        if k in self.absent or self.path(c).exists():
            return
        data = None
        for attempt in range(6):
            if attempt:
                time.sleep(2 * attempt)
            try:
                data = self._get_bytes(f"{self.level}/{k}")
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    with self.lock:
                        with open(self.absent_file, "a+b", opener=_open_history) as f:
                            # Keep the last key intact if the file lacks a final newline.
                            prefix = b""
                            if f.tell():
                                f.seek(-1, os.SEEK_END)
                                if not f.read(1).isspace():
                                    prefix = b"\n"
                            f.write(prefix + k.encode() + b"\n")
                        self.absent.add(k)
                    return
                if 400 <= exc.code < 500 and exc.code not in (408, 429):
                    raise
            except FileNotFoundError:
                # Only HTTP 404 establishes absence for a remote chunk.
                if self._is_url() or not self._is_sparse_chunk(k):
                    raise
                with self.lock:
                    self.absent.add(k)
                return
            except (IsADirectoryError, NotADirectoryError, PermissionError):
                raise
            except Exception:
                pass  # Retry the fetch on the next attempt.
        if data is None:
            raise RuntimeError(f"fetch failed: {self.volume}/{self.level}/{k}")
        raw = self.codec.decode(data) if self.codec is not None else data
        if len(raw) != self.chunk_bytes:
            prefix = "at least " if self.codec is None and len(raw) > self.chunk_bytes else ""
            raise RuntimeError(f"chunk {k}: {prefix}{len(raw)} bytes, expected {self.chunk_bytes}")
        iox.write_bytes(self.path(c), bytes(raw))
        with self.lock:
            self.fetched_bytes += len(raw)

    def needs_fetch(self, c: tuple[int, int, int]) -> bool:
        # Skip filesystem probes for known misses and key formatting for an empty history.
        if self.absent and self.key(c) in self.absent:
            return False
        return not self.path(c).exists()

    def ensure(self, keys: Sequence[tuple[int, int, int]]) -> int:
        todo = [c for c in keys if self.needs_fetch(c)]
        if todo:
            with ThreadPoolExecutor(self.workers) as pool:
                # Keep the pool fed without allocating a future for every missing chunk.
                remaining = iter(todo)
                window = min(len(todo), 2 * int(self.workers))
                pending = {pool.submit(self._fetch, c) for c in islice(remaining, window)}
                while pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        future.result()
                    pending.update(pool.submit(self._fetch, c) for c in islice(remaining, len(completed)))
        return len(todo)

    def render_filters(self) -> list[dict]:
        """Return the filters that this renderer can decode."""
        filters = self.meta.get("filters") or []
        for filt in filters:
            if (
                not isinstance(filt, dict)
                or filt.get("id") != "delta"
                or filt.get("dtype") not in ("|u1", "uint8", "u1")
                or filt.get("astype") not in (None, "|u1", "uint8", "u1", "|i1", "int8", "i1")
            ):
                raise ValueError(f"{self.volume}: unsupported CT render filter {filt!r}")
        return filters

    def _check_size(self, p: Path, size: int) -> None:
        if size != self.chunk_bytes:
            raise ValueError(f"{p}: cached CT chunk has {size} bytes, expected {self.chunk_bytes}")

    def still_absent(self, c: tuple[int, int, int]) -> bool:
        # A chunk may have been restored since the 404. Keep the history for
        # future fetches, but report what the sampler will find on disk.
        if self.key(c) not in self.absent:
            return False
        p = self.path(c)
        try:
            size = _chunk_file_size(p)
        except FileNotFoundError:
            if not _missing_chunk(str(self.cache), str(p)):
                raise
            return True
        self._check_size(p, size)
        return False

    def chunk(self, c: tuple[int, int, int]) -> Optional[np.ndarray]:
        p = self.path(c)
        try:
            f = p.open("rb", buffering=0)
        except FileNotFoundError:
            if not _missing_chunk(str(self.cache), str(p)):
                raise
            return None
        with f:
            self._check_size(p, os.fstat(f.fileno()).st_size)
            filters = self.render_filters()
            raw = np.fromfile(f, np.uint8, count=self.chunk_bytes)
            if raw.size != self.chunk_bytes or f.read(1):
                raise ValueError(f"{p}: cached CT chunk size changed while reading")
        # Cache files retain the filtered bytes so export can reproduce the source Zarr.
        for _ in reversed(filters):
            # Signed and unsigned one-byte deltas agree modulo 256.
            np.cumsum(raw, dtype=np.uint8, out=raw)
        return raw.reshape(self.chunks, order=self.order)

    def read_box(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Read a box from cached chunks, using the Zarr fill in bounds and zero padding outside."""
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
        zlo, ylo, xlo = max(0, z0), max(0, y0), max(0, x0)
        zhi, yhi, xhi = min(self.shape[0], z1), min(self.shape[1], y1), min(self.shape[2], x1)
        if zlo >= zhi or ylo >= yhi or xlo >= xhi:
            return out
        if self.fill_value:
            out[zlo - z0:zhi - z0, ylo - y0:yhi - y0, xlo - x0:xhi - x0] = self.fill_value
        cz, cy, cx = self.chunks
        for a in range(zlo // cz, (zhi - 1) // cz + 1):
            for b in range(ylo // cy, (yhi - 1) // cy + 1):
                for c in range(xlo // cx, (xhi - 1) // cx + 1):
                    ch = self.chunk((a, b, c))
                    if ch is None:
                        continue
                    za, ya, xa = a * cz, b * cy, c * cx
                    sz0, sz1 = max(zlo, za), min(zhi, za + cz)
                    sy0, sy1 = max(ylo, ya), min(yhi, ya + cy)
                    sx0, sx1 = max(xlo, xa), min(xhi, xa + cx)
                    out[sz0 - z0:sz1 - z0, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = ch[
                        sz0 - za:sz1 - za, sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa
                    ]
                    del ch  # Release this buffer before loading the next full chunk.
        return out


class _CoarseStore(ChunkStore):
    """Reuse the last decoded chunk across adjacent boxes in one serial absence check."""

    _last: Optional[tuple[tuple[int, int, int], np.ndarray]] = None

    def chunk(self, c: tuple[int, int, int]) -> Optional[np.ndarray]:
        if self._last is not None and self._last[0] == c:
            return self._last[1]
        self._last = None  # Release the previous buffer before decoding its replacement.
        data = super().chunk(c)
        if data is not None:
            self._last = (c, data)
        return data


def check_absent_against_coarse(store: ChunkStore, keys: Iterable[tuple[int, int, int]], level: int = 5) -> list:
    """Absent level-0 chunks under which the coarse level shows data (fetch failures, not empty space)."""
    return _check_absences(store, keys, level)[1]


def _check_absences(store: ChunkStore, keys: Iterable[tuple[int, int, int]], level: int | None) -> tuple[int, list]:
    """Count current misses and optionally check them against a coarse level in the same pass."""
    if not store.absent:
        return 0, []
    absent = filter(store.still_absent, keys)
    if level is None:
        return sum(1 for _ in absent), []
    count = 0
    coarse = None
    bad = []
    # Bound temporary boxes and fetch sets even when most of the plan is absent.
    while batch := list(islice(absent, 1024)):
        count += len(batch)
        if coarse is None:
            coarse = _CoarseStore(store.volume, store.cache / f"level{level}", workers=store.workers, level=str(level))
        bad.extend(_check_coarse_batch(store, coarse, batch, level))
    return count, bad


def _check_coarse_batch(store: ChunkStore, coarse: _CoarseStore, batch: list[tuple[int, int, int]], level: int) -> list:
    f = 2 ** level
    boxes = []
    need = set()
    for c in batch:
        start = [index * chunk for index, chunk in zip(c, store.chunks)]
        stop = [min(origin + chunk, size) for origin, chunk, size in zip(start, store.chunks, store.shape)]
        lo = [origin // f for origin in start]
        hi = [min((end + f - 1) // f, size) for end, size in zip(stop, coarse.shape)]
        if any(begin >= end for begin, end in zip(lo, hi)):
            continue
        boxes.append((c, lo, hi))
        ranges = [range(begin // chunk, (end - 1) // chunk + 1)
                  for begin, end, chunk in zip(lo, hi, coarse.chunks)]
        need.update(product(*ranges))
    coarse.ensure(sorted(need))
    bad = []
    for c, lo, hi in boxes:
        box = coarse.read_box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        if np.any(box != coarse.fill_value):
            bad.append(store.key(c))
    return bad


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _single_level_attrs(attrs: dict, level: str) -> bytes:
    """Limit OME multiscale dataset lists to the level being exported."""
    for ms in attrs["multiscales"]:
        if isinstance(ms, dict) and isinstance(ms.get("datasets"), list):
            ms["datasets"] = [d for d in ms["datasets"] if isinstance(d, dict) and str(d.get("path")) == str(level)]
    return (json.dumps(attrs, indent=1, allow_nan=False) + "\n").encode()


def _chunk_paths(folder: Path, depth: int) -> Iterable[Path]:
    # Both roots already exist. A missing entry after enumeration (including
    # a dangling link) is a failed scan, not a sparse region of the volume.
    with os.scandir(folder) as entries:
        for entry in entries:
            if depth == 1:
                yield folder / entry.name
            elif entry.name.isdigit():
                yield from _chunk_paths(folder / entry.name, depth - 1)


def export_level(volume: str, cache: str | os.PathLike, dest: str | os.PathLike, level: str = "0",
                 copy: bool = False, keep_attrs: bool = False) -> dict:
    """A local OME-Zarr v2 copy of ``volume`` that holds the chunks of one level found in an ``inksweep render`` cache.

    For programs that read a local volume (``vc_render_tifxyz --volume``): the copy has the source's metadata
    (``.zgroup``, ``.zattrs`` listing only this level unless ``keep_attrs``, ``<level>/.zarray``) and every cached
    chunk under its Zarr key. Repeat exports retain previously exported chunks. Chunks missing from the export read as
    the Zarr fill value. Uncompressed volumes (the open-data volumes are) get hard links to the cache files
    (``copy``: copies), and compressed chunks are re-encoded with the volume's codec.
    """
    store = ChunkStore(volume, cache, level=level)
    size = store.chunk_bytes
    root = store.cache
    cached_chunks = []
    for p in sorted(_chunk_paths(root, 3)):
        if not p.name.isdigit():  # Skip temporary files.
            continue
        actual_size = _chunk_file_size(p)
        parts = p.relative_to(root).parts
        if any(not part.isascii() or (len(part) > 1 and part.startswith("0")) for part in parts):
            raise ValueError(f"{p}: noncanonical CT cache chunk path")
        if actual_size != size:
            raise ValueError(f"{p}: {actual_size} bytes, a chunk of {volume} has {size}: another volume's cache?")
        key = tuple(int(s) for s in parts)
        if any(index * chunk >= axis for index, chunk, axis in zip(key, store.chunks, store.shape)):
            raise ValueError(f"{p}: chunk {key} is outside the array shape {store.shape}: another volume's cache?")
        cached_chunks.append((p, key))

    optional_metadata: dict[str, bytes | None] = {
        ".zgroup": b'{"zarr_format": 2}\n',
        ".zattrs": None,
        f"{level}/.zattrs": None,
    }
    for key in optional_metadata:
        try:
            data = store._get_bytes(key)
        except FileNotFoundError as exc:
            # Only a missing entry permits deleting or resetting exported metadata.
            # Check the path actually opened, including any resolved level link.
            if store._is_url() or exc.filename is None:
                raise
            path = Path(exc.filename)
            try:
                path.lstat()
            except FileNotFoundError:
                path.parent.stat()
                continue
            raise  # A dangling link also reports ENOENT on open.
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            continue
        try:
            metadata = json.loads(data, parse_constant=_reject_json_constant)
            if key == ".zgroup":
                version = metadata.get("zarr_format") if isinstance(metadata, dict) else None
                if type(version) is not int or version != 2:
                    raise ValueError("expected integer zarr_format 2")
            elif not isinstance(metadata, dict):
                raise ValueError("expected a JSON object")
            elif key == ".zattrs" and not keep_attrs and isinstance(metadata.get("multiscales"), list):
                data = _single_level_attrs(metadata, level)
        except ValueError as exc:
            raise ValueError(f"{volume}: invalid CT {key} metadata: {exc}") from exc
        optional_metadata[key] = data

    dest = Path(dest)
    level = str(level)
    dest.mkdir(parents=True, exist_ok=True)
    out_fd = os.open(dest, os.O_RDONLY)
    try:
        # Serialize ownership checks and publication, including group metadata shared by levels.
        fcntl.flock(out_fd, fcntl.LOCK_EX)
        _check_export_marker(dest / ".ct-export-source", store.volume_identity)
        _check_export_marker(dest / level / ".ct-export-layout", store.cache_identity)
        return _write_ct_export(dest, volume, level, store, cached_chunks, optional_metadata, copy, keep_attrs)
    finally:
        os.close(out_fd)


def _count_retained_chunks(level_dir: Path, store: ChunkStore, cached_keys: set[str]) -> int:
    index = r"(0|[1-9][0-9]{0,18})"  # Array dimensions fit in a signed platform index.
    key_pattern = re.compile(re.escape(store.sep).join([index] * 3))
    paths = _chunk_paths(level_dir, 3 if store.sep == "/" else 1)
    retained = 0
    for path in paths:
        key = path.relative_to(level_dir).as_posix()
        if key in cached_keys:
            continue
        match = key_pattern.fullmatch(key)
        if match and all(int(i) * chunk < size for i, chunk, size in zip(match.groups(), store.chunks, store.shape)):
            size = _chunk_file_size(path)
            # Only raw Zarr chunks have a fixed size on disk.
            if store.codec is None and size != store.chunk_bytes:
                raise ValueError(f"{path}: retained CT chunk has {size} bytes, expected {store.chunk_bytes}")
            retained += 1
    return retained


def _write_ct_export(dest: Path, volume: str, level: str, store: ChunkStore,
                     cached_chunks: list[tuple[Path, tuple[int, int, int]]],
                     optional_metadata: dict[str, bytes | None], copy: bool, keep_attrs: bool) -> dict:
    staging = Path(mkdtemp(prefix=".ct-export-stage-", dir=dest))
    new = staging / "new"
    previous = staging / "previous"
    preserve_staging = False
    try:
        for key, data in optional_metadata.items():
            if data is not None:
                iox.write_bytes(new / key, data)
        array_path = Path(level) / ".zarray"
        iox.write_bytes(new / array_path, store._zarray_bytes)
        paths = [*map(Path, optional_metadata), array_path]
        # Only missing optional metadata is a deletion. Every other staged file must be published.
        removals = {Path(key) for key, data in optional_metadata.items() if data is None}
        linked = copied = encoded = 0
        cached_keys = set()
        for p, key in cached_chunks:
            zarr_key = store.key(key)
            cached_keys.add(zarr_key)
            path = Path(level) / zarr_key
            target = new / path
            if store.codec is not None:
                iox.write_bytes(target, bytes(store.codec.encode(np.fromfile(p, np.uint8))))
                encoded += 1
            else:
                if not copy:
                    try:
                        existing = (dest / path).lstat()
                    except FileNotFoundError:
                        pass
                    else:
                        if os.path.samestat(p.stat(), existing):
                            linked += 1
                            continue
                target.parent.mkdir(parents=True, exist_ok=True)
                if not copy:
                    try:
                        # link() may hard-link the symlink itself. A relative link
                        # would then resolve against the export instead of the cache.
                        source = p.resolve(strict=True) if p.is_symlink() else p
                        os.link(source, target)
                    except OSError:                        # another file system: copy instead
                        pass
                    else:
                        paths.append(path)
                        linked += 1
                        continue
                shutil.copyfile(p, target)
                copied += 1
            paths.append(path)
        retained = _count_retained_chunks(dest / level, store, cached_keys)
        summary = dict(volume=volume, level=level, out=str(dest), chunks=len(cached_keys),
                       total_chunks=len(cached_keys) + retained, linked=linked,
                       copied=copied, encoded=encoded, absent_listed=len(store.absent), shape=list(store.shape),
                       chunk_shape=list(store.chunks), attrs="kept" if keep_attrs else "this level only")
        manifest = Path("inksweep_export.json")
        iox.write_json(new / manifest, summary)
        paths.append(manifest)
        backed_up = []
        published = []
        try:
            for path in paths:
                target = dest / path
                source = new / path
                try:
                    mode = os.lstat(target).st_mode
                except FileNotFoundError:
                    pass
                else:
                    if stat.S_ISDIR(mode) or (stat.S_ISLNK(mode) and target.is_dir()):
                        raise IsADirectoryError(str(target))
                    backup = previous / path
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.rename(target, backup)
                    backed_up.append(path)
                if path not in removals:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(source, target)
                    published.append(path)
        except BaseException as error:
            for path in reversed(published):
                try:
                    (dest / path).unlink()
                except OSError as exc:
                    error.add_note(f"Could not remove {dest / path}: {exc}")
            for path in reversed(backed_up):
                try:
                    os.rename(previous / path, dest / path)
                except OSError as exc:
                    preserve_staging = True
                    error.add_note(f"Could not restore {dest / path}: {exc}")
            if preserve_staging:
                error.add_note(f"CT export recovery files retained in {staging}")
            raise
        return summary
    finally:
        if not preserve_staging:
            shutil.rmtree(staging, ignore_errors=True)


# ----------------------------------------------------------------------------------------------- rendering
def _tile_box(p: np.ndarray, n: np.ndarray, v: np.ndarray, offs: np.ndarray,
              max_span: int, shape_xyz: tuple[int, int, int]) -> Optional[tuple[np.ndarray, np.ndarray]]:
    q = p[v]
    m = n[v]
    if not len(q):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        ends = np.concatenate([q + offs[0] * m, q + offs[-1] * m])
    if not np.isfinite(ends).all():
        return None

    # Pad and measure spans with Python integers so neither operation can wrap.
    lo = [math.floor(x) - 1 for x in ends.min(axis=0)]
    hi = [math.ceil(x) + 2 for x in ends.max(axis=0)]
    limits = np.iinfo(np.intp)
    for lower, upper, size in zip(lo, hi, shape_xyz):
        if lower < limits.min or upper > limits.max or upper - lower > min(max_span, limits.max):
            return None
        # Skip zero-only boxes, but keep the padding for interpolation at the CT edges.
        if max(lower, 0) >= min(upper, size):
            return None
    return np.array(lo, dtype=np.intp), np.array(hi, dtype=np.intp)


def _valid_tiles(pts: np.ndarray, nrm: np.ndarray, tile: int):
    """Yield only nonempty tiles, with a validity mask local to the tile."""
    if pts.shape[:2] != nrm.shape[:2]:
        raise ValueError("points and normals must have the same grid shape")
    if pts.shape[2:] != (3,) or nrm.shape[2:] != (3,):
        raise ValueError("points and normals must have XYZ components")
    h, w = pts.shape[:2]
    for i in range(0, h, tile):
        for j in range(0, w, tile):
            p = pts[i:i + tile, j:j + tile]
            n = nrm[i:i + tile, j:j + tile]
            valid = np.isfinite(p).all(-1) & np.isfinite(n).all(-1)
            if valid.any():
                yield i, j, p, n, valid


def plan_chunks(pts: np.ndarray, nrm: np.ndarray, offs: np.ndarray, store: ChunkStore,
                tile: int = 64, max_span: int = 1500) -> list[tuple[int, int, int]]:
    """Level-0 chunks a render reads (the same read boxes as :func:`render_layers`)."""
    if tile < 1:
        raise ValueError("tile size must be positive")
    keys = set()
    cz, cy, cx = store.chunks
    shape_xyz = store.shape[::-1]
    for _, _, p, n, valid in _valid_tiles(pts, nrm, tile):
        box = _tile_box(p, n, valid, offs, max_span, shape_xyz)
        if box is None:
            continue
        lo, hi = box
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, shape_xyz)
        for a in range(lo[2] // cz, (hi[2] - 1) // cz + 1):
            for b in range(lo[1] // cy, (hi[1] - 1) // cy + 1):
                for c in range(lo[0] // cx, (hi[0] - 1) // cx + 1):
                    keys.add((a, b, c))
    return sorted(keys)


_worker_store: ChunkStore | None = None


def _reset_worker_store() -> None:
    global _worker_store
    _worker_store = None


def _render_worker_tile(store_args: tuple, args: tuple) -> tuple[int, int, Optional[np.ndarray]]:
    global _worker_store
    # Open lazily so metadata errors are reported as task failures.
    if _worker_store is None:
        _worker_store = ChunkStore(*store_args, load_absent=False)
    return _render_tile(_worker_store, args)


def _render_tile(store: ChunkStore, args: tuple) -> tuple[int, int, Optional[np.ndarray]]:
    from scipy import ndimage

    i0, j0, p, n, v, offs, max_span = args
    shape_xyz = store.shape[::-1]
    box = _tile_box(p, n, v, offs, max_span, shape_xyz)
    if box is None:
        return i0, j0, None
    lo, hi = box
    # Linear interpolation needs just one zero voxel beyond each CT face.
    read_lo = np.maximum(lo, -1)
    read_hi = np.minimum(hi - 1, shape_xyz) + 1
    trim = read_lo - lo
    vol = store.read_box(read_lo[2], read_hi[2], read_lo[1], read_hi[1], read_lo[0], read_hi[0])
    points, normals = p[v], n[v]
    blk = np.zeros((len(offs),) + v.shape, np.uint8)
    # Reuse up to 768 KiB of ZYX coordinates, or one layer for larger custom tiles.
    batch = max(1, 32768 // len(points))
    coords = np.empty((3, min(batch, len(offs)), len(points)), np.float64)
    for start in range(0, len(offs), batch):
        offsets = offs[start:start + batch]
        sample = coords[:, :len(offsets)]
        for axis, xyz in zip(sample, (2, 1, 0)):
            np.multiply(offsets[:, None], normals[:, xyz], out=axis)
            axis += points[:, xyz]
            # Round relative to the original box before shifting into the cropped one.
            axis -= lo[xyz]
            if trim[xyz]:
                axis -= trim[xyz]

        # map_coordinates returns the CT's uint8 dtype, including for fractional offsets.
        blk[start:start + batch, v] = ndimage.map_coordinates(
            vol, sample, order=1, mode="constant", cval=0, prefilter=False)
    return i0, j0, blk


def _validate_layer_geometry(n_layers: int, step: float) -> None:
    if not 1 <= n_layers <= np.iinfo(np.intp).max:
        raise ValueError("--layers must be at least 1 and fit the NumPy index range")
    if not math.isfinite(step):
        raise ValueError("--step must be finite")
    if not math.isfinite(0.5 * (n_layers - 1) * step):
        raise ValueError("--step and --layers produce nonfinite layer offsets")


def _validate_render_allocations(n_layers: int, height: int, width: int) -> None:
    max_index = int(np.iinfo(np.intp).max)
    if int(n_layers) * height * width > max_index:
        raise ValueError("layer stack exceeds the NumPy index range")
    if n_layers > max_index // np.dtype(np.float64).itemsize:
        raise ValueError("layer offsets exceed the NumPy index range")


def render_layers(pts: np.ndarray, nrm: np.ndarray, n_layers: int, store_args: tuple, step: float = 1.0,
                  flip: bool = False, tile: int = 64, procs: int = 8, max_span: int = 1500) -> np.ndarray:
    """``(n_layers, H, W)`` uint8 for precomputed surface points and normals (render pixels)."""
    import multiprocessing as mp

    _validate_layer_geometry(n_layers, step)
    if tile < 1:
        raise ValueError("tile size must be positive")
    h, w = pts.shape[:2]
    _validate_render_allocations(n_layers, h, w)
    offs = (np.arange(n_layers) - 0.5 * (n_layers - 1)) * step
    out = np.zeros((n_layers, h, w), np.uint8)
    jobs = ((i, j, p, -n if flip else n, valid, offs, max_span)
            for i, j, p, n, valid in _valid_tiles(pts, nrm, tile))
    # Preserve the empty and single-tile fast paths without collecting every job.
    first = list(islice(jobs, 2))
    if not first:
        return out
    remaining = chain(first, jobs)
    if procs > 1 and len(first) > 1:
        render_tile = partial(_render_worker_tile, store_args)
        # A lost worker breaks the executor and fails its pending futures.
        with ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("fork"),
                                 initializer=_reset_worker_store) as pool:
            pending = {pool.submit(render_tile, job) for job in islice(remaining, procs)}
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    i0, j0, blk = future.result()
                    if blk is not None:
                        out[:, i0:i0 + blk.shape[1], j0:j0 + blk.shape[2]] = blk
                pending.update(pool.submit(render_tile, job) for job in islice(remaining, len(completed)))
    else:
        store = ChunkStore(*store_args, load_absent=False)
        for job in remaining:
            i0, j0, blk = _render_tile(store, job)
            if blk is not None:
                out[:, i0:i0 + blk.shape[1], j0:j0 + blk.shape[2]] = blk
    return out


def tree_sha256(folder: Path) -> str:
    lines = []
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            lines.append(f"{p.relative_to(folder)}\t{iox.sha256_file(p)}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------- command
def add_render_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("tifxyz", help="mesh folder (x.tif, y.tif, z.tif, meta.json)")
    p.add_argument("--volume", required=True, help="OME-Zarr volume (local folder or https URL), level 0 is read")
    p.add_argument("--cache", required=True, help="chunk cache folder")
    p.add_argument("--out", required=True, help="surface-volume folder to write (layers.zarr, surface.json, mesh)")
    p.add_argument("--layers", type=int, default=66)
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--render-scale", type=float, default=1.0)
    p.add_argument("--normal-sign", choices=("auto", "keep", "flip"), default="auto")
    p.add_argument("--umbilicus", help="scroll axis JSON (control_points); needed for --normal-sign auto")
    p.add_argument("--force", action="store_true", help="render even if the normal sign is ambiguous")
    p.add_argument("--voxel-um", type=float, required=True, help="voxel size of the volume (from its metadata.json)")
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--fetch-workers", type=int, default=32)
    p.add_argument("--plan-only", action="store_true", help="list the chunks to fetch and stop")
    p.add_argument("--no-coarse-check", action="store_true")
    p.add_argument("--sample", default="", help="sample name for surface.json")
    p.add_argument("--volume-id", default="", help="volume id for surface.json")


def _path_contains(parent: Path, child: Path) -> bool:
    if child.is_relative_to(parent):
        return True
    # Resolved paths can retain different spellings on case-insensitive filesystems.
    return parent.exists() and any(
        path.exists() and path.samefile(parent) for path in (child, *child.parents)
    )


def _check_ct_output_paths(out: Path, volume: str, cache: str) -> None:
    inputs = {"--cache": Path(cache).resolve()}
    if not volume.startswith(("http://", "https://")):
        inputs["--volume"] = Path(volume).resolve()
    for name in ("mesh.tifxyz", "layers.zarr"):
        destination = (out / name).resolve()
        for option, source in inputs.items():
            if _path_contains(destination, source):
                raise SystemExit(f"{option} and render output paths overlap at {destination}; "
                                 "choose a separate --out directory")


_MESH_FILES = ("x.tif", "y.tif", "z.tif", "meta.json")
_RENDER_OUTPUTS = ("mesh.tifxyz", "layers.zarr", "surface.json")


def _validate_render_outputs(out: Path) -> None:
    if not out.is_dir() and (out.exists() or out.is_symlink()):
        raise ValueError(f"expected a render output directory at {out}")
    for name in _RENDER_OUTPUTS:
        dest = out / name
        expected_type = dest.is_file() if name == "surface.json" else dest.is_dir()
        if dest.is_symlink() or (dest.exists() and not expected_type):
            raise ValueError(f"unexpected render output type at {dest}")


def _finite_z_range(z: np.ndarray) -> list[float] | None:
    """Reduce the strided height plane without copying all finite nodes."""
    lo, hi = np.inf, -np.inf
    for block in np.nditer(z, flags=["external_loop", "buffered", "zerosize_ok"], order="C", buffersize=65536):
        finite = np.isfinite(block)
        lo = block.min(where=finite, initial=lo)
        hi = block.max(where=finite, initial=hi)
    return [float(lo), float(hi)] if lo <= hi else None


def _publish_render_snapshot(out: Path, mesh_snapshot: Path, layers: np.ndarray, surface: dict) -> None:
    """Consume the private mesh snapshot and publish all three outputs with rollback on failure."""
    out.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".render.", dir=out))
    new = staging / "new"
    previous = staging / "previous"
    preserve_staging = False
    try:
        new.mkdir()
        previous.mkdir()
        mesh_copy = new / "mesh.tifxyz"
        mesh_snapshot.rename(mesh_copy)
        mesh_hashes = {
            name: iox.sha256_file(mesh_copy / name) for name in _MESH_FILES
        }
        try:
            mesh_hashes["mask.tif"] = iox.sha256_file(mesh_copy / "mask.tif")
        except FileNotFoundError:
            pass  # Only the mask is optional.
        surface["mesh_sha256"] = mesh_hashes
        iox.write_zarr_layers(new / "layers.zarr", layers, attrs=dict(inksweep_render=surface))
        surface["layers_tree_sha256"] = tree_sha256(new / "layers.zarr")
        iox.write_json(new / "surface.json", surface)

        out_fd = os.open(out, os.O_RDONLY)
        try:
            fcntl.flock(out_fd, fcntl.LOCK_EX)
            _validate_render_outputs(out)
            backed_up = []
            published = []
            try:
                for name in _RENDER_OUTPUTS:
                    if (out / name).exists():
                        os.rename(out / name, previous / name)
                        backed_up.append(name)
                    os.rename(new / name, out / name)
                    published.append(name)
            except BaseException as error:
                moves = [(out / name, new / name) for name in reversed(published)]
                moves.extend((previous / name, out / name) for name in reversed(backed_up))
                for source, target in moves:
                    try:
                        os.rename(source, target)
                    except OSError as restore_error:
                        preserve_staging = True
                        error.add_note(f"Could not restore {source} to {target}: {restore_error}")
                if preserve_staging:
                    error.add_note(f"Render recovery files retained in {staging}")
                raise
        finally:
            os.close(out_fd)
    finally:
        if not preserve_staging:
            shutil.rmtree(staging, ignore_errors=True)


def _plan_blocks(p: np.ndarray, n: np.ndarray, height: int, width: int, grid_scale: _GridScale,
                 render_scale: float, every: int = 1) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Sample global pixel coordinates in blocks aligned with plan_chunks' 64-pixel tiles."""
    span = 128 * every
    for i in range(0, height, span):
        rows = np.arange(i, min(i + span, height), every)
        for j in range(0, width, span):
            cols = np.arange(j, min(j + span, width), every)
            yield surface_at_pixels(p, n, rows, cols, grid_scale, render_scale)


def cmd_render(a: argparse.Namespace) -> int:
    if a.fetch_workers < 1:
        raise SystemExit("--fetch-workers must be positive")
    try:
        _validate_layer_geometry(a.layers, a.step)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    for option, value in (("--render-scale", a.render_scale), ("--voxel-um", a.voxel_um)):
        if not math.isfinite(value) or value <= 0:
            raise SystemExit(f"{option} must be finite and positive")

    out = Path(a.out)
    if not a.plan_only:
        source_mesh = Path(a.tifxyz).resolve()
        for output_name in ("mesh.tifxyz", "layers.zarr"):
            destination = (out / output_name).resolve()
            if _path_contains(source_mesh, destination) or _path_contains(destination, source_mesh):
                raise SystemExit(f"input and output mesh paths overlap at {destination}; "
                                 "choose a separate --out directory")

        _check_ct_output_paths(out, a.volume, a.cache)
        _validate_render_outputs(out)

    t0 = time.time()
    if a.plan_only:
        return _render_from_mesh(a, out, Path(a.tifxyz), t0)

    # Avoid recursively copying an unrelated directory passed by mistake.
    for name in _MESH_FILES:
        path = Path(a.tifxyz) / name
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError(f"{path}: expected a regular mesh file")

    # Render and publish the same bytes even if the input changes during a long fetch.
    # Stay on the output filesystem without creating the output before validation.
    parent = next(path for path in (out, *out.parents) if path.is_dir())
    with TemporaryDirectory(dir=parent, prefix=".render-mesh.") as tmp:
        snapshot = shutil.copytree(a.tifxyz, Path(tmp) / "mesh.tifxyz")
        return _render_from_mesh(a, out, snapshot, t0)


def _render_from_mesh(a: argparse.Namespace, out: Path, mesh: Path, t0: float) -> int:
    p, valid, meta = load_tifxyz(mesh)
    del valid
    scale = meta.get("scale") if isinstance(meta, dict) else None
    error = "tifxyz meta.json scale must contain one or two finite positive grid scales"
    if not isinstance(scale, list) or len(scale) not in (1, 2) or any(isinstance(v, bool) for v in scale):
        raise SystemExit(error)
    try:
        # Older single-value metadata describes a square grid.
        gs = float(scale[0]), float(scale[-1])
    except (TypeError, ValueError, OverflowError):
        raise SystemExit(error) from None
    if not all(math.isfinite(v) and v > 0 for v in gs):
        raise SystemExit(error)
    try:
        H, W = render_shape(p, gs, a.render_scale)
    except ValueError as exc:
        raise SystemExit(f"--render-scale produces a raster too large: {exc}") from None
    if H < 1 or W < 1:
        raise SystemExit(f"--render-scale produces an empty raster ({H} × {W}); increase --render-scale")
    if not a.plan_only:
        try:
            _validate_render_allocations(a.layers, H, W)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    n = vertex_normals(p)
    if a.plan_only:
        blocks = partial(_plan_blocks, p, n, H, W, gs, a.render_scale)
    else:
        pts, nrm = surface_at_pixels(p, n, np.arange(H), np.arange(W), gs, a.render_scale)
        # Only the height range is needed from the mesh once the render grid exists.
        z_range = _finite_z_range(p[..., 2])
        del p, n
    fout, npx = (float("nan"), 0)
    if a.umbilicus:
        axis = load_umbilicus(a.umbilicus)
        # Only fall back to dense sampling if the entire coarse grid missed.
        for every in (4, 1):
            if a.plan_only:
                fout, npx = _block_outward_fraction(blocks(every), axis)
            else:
                fout, npx = outward_fraction(pts, nrm, axis, every)
            if npx:
                break
    if a.normal_sign == "auto":
        if not a.umbilicus:
            raise SystemExit("--normal-sign auto needs --umbilicus")
        if not npx and not a.force:
            raise SystemExit("normal sign ambiguous: no valid normal samples; give --normal-sign or --force")
        if 0.2 < fout < 0.8 and not a.force:
            raise SystemExit(f"normal sign ambiguous: outward share {fout:.3f}; give --normal-sign or --force")
        # Increasing layer index follows -N for a negative step before any flip.
        # Ties and missing measurements keep the original sign under --force.
        flip = fout > 0.5 if a.step < 0 else fout < 0.5
    else:
        flip = a.normal_sign == "flip"
    store = ChunkStore(a.volume, a.cache, workers=a.fetch_workers)
    if not a.plan_only:
        store.render_filters()
        # Creating the cache can expose a case alias of an output that did not exist.
        _check_ct_output_paths(out, store.volume, str(store.cache))
    # The chunk bounds only depend on the outermost layers.
    endpoints = (np.array([0, a.layers - 1]) - 0.5 * (a.layers - 1)) * a.step
    offsets = -endpoints if flip else endpoints
    if a.plan_only:
        keys = sorted({key for points, normals in blocks()
                       for key in plan_chunks(points, normals, offsets, store)})
    else:
        keys = plan_chunks(pts, nrm, offsets, store)
    chunk_count = len(keys)
    to_fetch = sum(1 for k in keys if store.needs_fetch(k))
    decoded_bytes = to_fetch * store.chunk_bytes
    outward_share = fout if npx else None
    print(json.dumps(dict(render_hw=[H, W], layers=a.layers, flip_normals=flip, outward_share=outward_share,
                          chunks=chunk_count, to_fetch=to_fetch, to_fetch_gb=round(decoded_bytes / 1e9, 2),
                          to_fetch_decoded_bytes=decoded_bytes)))
    if a.plan_only:
        return 0
    t_fetch = time.time()
    store.ensure(keys)
    fetch_s = time.time() - t_fetch
    absent_count, bad = _check_absences(store, keys, level=None if a.no_coarse_check else 5)
    if bad:
        raise SystemExit(f"{len(bad)} level-0 chunks are missing where the coarse level has data (fetch failure), "
                         f"e.g. {bad[:5]}")
    store_args = (store.volume, str(store.cache), store.workers)
    # Sampling opens its own store. Release the plan before allocating the layer stack.
    del keys, store
    t_r = time.time()
    layers = render_layers(pts, nrm, a.layers, store_args, a.step, flip, procs=a.procs)
    del pts, nrm
    render_s = time.time() - t_r
    if a.step == 0:
        plus_d = None
        positive_d = "undefined (zero layer step)"
    elif outward_share is None:
        plus_d = None
        positive_d = "unknown (no radial normal samples)" if a.umbilicus else "unknown (no umbilicus given)"
    else:
        reversed_depth = flip != (a.step < 0)
        plus_d = 1 - outward_share if reversed_depth else outward_share
        if plus_d == 0.5:
            positive_d = "mixed (equal inward and outward shares)"
        else:
            positive_d = "away from the scroll axis" if plus_d > 0.5 else "towards the scroll axis"
    surface = dict(
        sample=a.sample, volume_id=a.volume_id, volume=a.volume, voxel_size_um=float(a.voxel_um),
        n_layers=a.layers, layer_rule="layer i at (i - (n-1)/2) * step voxels along the normal; d = i - n//2",
        positive_d=positive_d, flip_normals=bool(flip), normal_sign_rule=a.normal_sign,
        outward_share_mesh_normals=outward_share, outward_share_plus_d=plus_d, measured_px=npx,
        render_scale=a.render_scale, step=a.step, mesh=Path(a.tifxyz).name,
        renderer="inksweep.render (port of the EconLearn clean-room vc_render_tifxyz renderer, MIT)",
        command=" ".join(sys.argv), chunks=chunk_count, absent_chunks=absent_count,
        seconds=dict(fetch=round(fetch_s, 1), render=round(render_s, 1), total=round(time.time() - t0, 1)),
        z_range=z_range)
    _publish_render_snapshot(out, mesh, layers, surface)
    print(json.dumps(dict(out=str(out), shape=list(layers.shape), flip_normals=flip, seconds=surface["seconds"])))
    return 0
