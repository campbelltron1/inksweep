"""Reading surface volumes and writing results.

Accepted inputs (:func:`open_surface`):

* a **surface-volume directory** (the surface-volume contract): ``layers.zarr`` (uint8 ``(L, H, W)``; an array, or a group
  holding array ``"0"``), ``surface.json`` (its ``voxel_size_um`` is used) and ``mesh.tifxyz/``;
* a **zarr** render: an array, or a group with array ``"0"`` (OME-Zarr level 0, as VC3D and the PHerc. 343 scripts
  write it);
* a **TIFF-stack directory**: ``00.tif, 01.tif, ...`` (numerically sorted, as ``vc_render_tifxyz`` writes them), or a
  directory with such a ``layers/`` folder; uint16 layers are reduced to 8 bit with ``>> 8`` (as v8-in reads them);
* a **multi-page TIFF** ``(L, H, W)``.

Layer ``i`` is taken to sit at depth ``d = i - L // 2`` (the contract); nothing is reordered on reading.

File writers publish by atomic rename. Zarr writers stage the full stack before publishing it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Iterator, Optional, Sequence
from uuid import uuid4

import numpy as np

LAYER_FILE = re.compile(r"^(\d+)\.(tif|tiff)$", re.IGNORECASE)
VOXEL_KEYS = ("voxel_size_um", "voxel_um", "pixel_size_um", "voxel_size")


# ----------------------------------------------------------------------------------------------- inputs
@dataclass
class SurfaceVolume:
    """A uint8 ``(L, H, W)`` surface volume, read lazily."""

    path: Path
    name: str
    layers: Any
    kind: str
    voxel_size_um: Optional[float] = None
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.layers.shape)  # type: ignore[return-value]

    @property
    def n_layers(self) -> int:
        return self.shape[0]

    @property
    def height(self) -> int:
        return self.shape[1]

    @property
    def width(self) -> int:
        return self.shape[2]

    def read(self, rows: Optional[tuple[int, int]] = None, cols: Optional[tuple[int, int]] = None) -> np.ndarray:
        """The whole volume (or a row / column crop) as a C-contiguous uint8 numpy array."""
        r0, r1 = rows or (0, self.height)
        c0, c1 = cols or (0, self.width)
        if isinstance(self.layers, np.ndarray):
            out = self.layers[:, r0:r1, c0:c1]
        else:
            out = np.asarray(self.layers[:, r0:r1, c0:c1])
        return np.ascontiguousarray(to_uint8(out))

    def iter_row_blocks(self, block: int = 256) -> Iterator[tuple[int, np.ndarray]]:
        """``(row0, uint8 block (L, rows, W))`` over the whole volume."""
        for r0 in range(0, self.height, block):
            yield r0, self.read(rows=(r0, min(self.height, r0 + block)))

    def valid_mask(self, block: int = 256) -> np.ndarray:
        """Pixels with CT data in every layer (``all layers > 0``), the PHerc. 343 recipe's valid rule."""
        valid = np.zeros((self.height, self.width), bool)
        for r0, blk in self.iter_row_blocks(block):
            valid[r0:r0 + blk.shape[1]] = (blk > 0).all(0)
        return valid


def to_uint8(a: np.ndarray) -> np.ndarray:
    """uint8 as is; uint16 reduced with ``>> 8``; anything else refused."""
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a
    if a.dtype == np.uint16:
        return (a >> 8).astype(np.uint8)
    raise TypeError(f"surface volumes must be uint8 (or uint16), got {a.dtype}")


def _open_zarr(path: Path) -> Any:
    import zarr

    node = zarr.open(str(path), mode="r")
    if hasattr(node, "shape"):
        return node
    try:
        return node["0"]
    except KeyError as exc:
        raise ValueError(f"{path}: zarr group without array '0'") from exc


def _layer_files(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and LAYER_FILE.match(p.name)]
    return sorted(files, key=lambda p: int(LAYER_FILE.match(p.name).group(1)))  # type: ignore[union-attr]


class TiffStack:
    """Lazy ``(L, H, W)`` view of numbered layer TIFFs (each read whole on first use and cached)."""

    def __init__(self, files: Sequence[Path]) -> None:
        import tifffile

        self.files = list(files)
        first = tifffile.imread(self.files[0])
        if first.ndim == 3:
            first = first[..., 0]
        self.shape = (len(self.files),) + tuple(int(v) for v in first.shape)
        self.dtype = first.dtype
        self._cache: dict[int, np.ndarray] = {0: to_uint8(first)}

    def _layer(self, i: int) -> np.ndarray:
        import tifffile

        if i not in self._cache:
            a = tifffile.imread(self.files[i])
            if a.ndim == 3:
                a = a[..., 0]
            if a.shape != self.shape[1:]:
                raise ValueError(f"{self.files[i]}: shape {a.shape} differs from {self.shape[1:]}")
            self._cache[i] = to_uint8(a)
        return self._cache[i]

    def __getitem__(self, key: Any) -> np.ndarray:
        if not isinstance(key, tuple):
            key = (key,)
        zsel = key[0]
        rest = key[1:]
        idx = range(self.shape[0])[zsel] if isinstance(zsel, slice) else zsel
        if isinstance(idx, (int, np.integer)):
            return self._layer(int(idx))[rest] if rest else self._layer(int(idx))
        return np.stack([self._layer(int(i))[rest] if rest else self._layer(int(i)) for i in idx])


def read_surface_json(folder: Path) -> dict:
    p = folder / "surface.json"
    return json.loads(p.read_text()) if p.is_file() else {}


def voxel_size_from_meta(meta: dict) -> Optional[float]:
    for key in VOXEL_KEYS:
        if key in meta:
            try:
                return float(meta[key])
            except (TypeError, ValueError):
                pass
    return None


def open_surface(path: str | os.PathLike, voxel_size_um: Optional[float] = None,
                 name: Optional[str] = None) -> SurfaceVolume:
    """Open any supported surface volume (see module docstring). ``voxel_size_um`` overrides the metadata."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    meta: dict = {}
    if p.is_dir() and (p / "layers.zarr").exists():
        meta = read_surface_json(p)
        layers, kind = _open_zarr(p / "layers.zarr"), "contract"
    elif p.is_dir() and (p.suffix == ".zarr" or (p / ".zgroup").exists() or (p / ".zarray").exists()
                         or (p / "zarr.json").exists()):
        layers, kind = _open_zarr(p), "zarr"
    elif p.is_dir() and _layer_files(p):
        layers, kind = TiffStack(_layer_files(p)), "tiffdir"
    elif p.is_dir() and (p / "layers").is_dir() and _layer_files(p / "layers"):
        layers, kind = TiffStack(_layer_files(p / "layers")), "tiffdir"
        meta = read_surface_json(p)
    elif p.is_file() and p.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        layers, kind = tifffile.imread(p), "tiff"
        if layers.ndim != 3:
            raise ValueError(f"{p}: expected a multi-page (L, H, W) TIFF, got shape {layers.shape}")
        layers = to_uint8(layers)
    else:
        raise ValueError(f"{p}: not a surface volume (layers.zarr dir, zarr, TIFF-stack dir or multi-page TIFF)")
    if len(layers.shape) != 3:
        raise ValueError(f"{p}: expected (L, H, W), got {tuple(layers.shape)}")
    vox = voxel_size_um if voxel_size_um is not None else voxel_size_from_meta(meta)
    stem = name or (p.name[:-5] if p.name.endswith(".zarr") else p.name)
    return SurfaceVolume(path=p, name=stem, layers=layers, kind=kind, voxel_size_um=vox, meta=meta)


# ----------------------------------------------------------------------------------------------- tile-phase masks
def load_phase_mask(spec: str, shape: tuple[int, int]) -> np.ndarray:
    """Boolean render-grid mask for a two-phase ``select`` merge (True = take the second phase).

    * ``npz:PATH[:VALUES[:NODE_PX]]``: a node-source file as written by ``build_concat.py`` (array ``source`` per
      mesh node); pixels of nodes whose source is in ``VALUES`` (default ``1,4``: the w047 half and its transition
      strip in the PHerc. 343 segment) are True; one node covers ``NODE_PX`` x ``NODE_PX`` pixels (default 20);
    * ``npy:PATH``: a boolean (or 0/1) array of the render shape;
    * ``tif:PATH``: non-zero pixels of an image of the render shape.
    """
    kind, _, rest = spec.partition(":")
    h, w = (int(v) for v in shape)
    if kind == "npz":
        parts = rest.split(":")
        path = parts[0]
        values = tuple(int(v) for v in parts[1].split(",")) if len(parts) > 1 and parts[1] else (1, 4)
        node_px = int(parts[2]) if len(parts) > 2 else 20
        source = np.load(path)["source"]
        px = np.repeat(np.repeat(source, node_px, 0), node_px, 1)
        mask = np.isin(px, values)
        out = np.zeros((h, w), bool)
        hh, ww = min(h, mask.shape[0]), min(w, mask.shape[1])
        out[:hh, :ww] = mask[:hh, :ww]
        return out
    if kind == "npy":
        mask = np.load(rest).astype(bool)
    elif kind == "tif":
        import tifffile

        mask = tifffile.imread(rest) != 0
    else:
        raise ValueError(f"unknown phase-mask spec {spec!r} (npz:, npy: or tif:)")
    if mask.shape != (h, w):
        raise ValueError(f"phase mask {mask.shape} != render {(h, w)}")
    return mask


# ----------------------------------------------------------------------------------------------- outputs
@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Publish a neighboring temporary file on successful exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.part{path.suffix}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        # Replacing a hard link with another link to the same inode can be a no-op.
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def write_bytes(path: Path, data: bytes) -> None:
    """Write bytes and publish them atomically."""
    with atomic_path(path) as tmp:
        tmp.write_bytes(data)


def write_tif(path: str | os.PathLike, array: np.ndarray, compression: Optional[str] = "zlib") -> Path:
    """Atomic TIFF write (float32 maps: zlib-compressed)."""
    import tifffile

    path = Path(path)
    with atomic_path(path) as tmp:
        tifffile.imwrite(tmp, np.ascontiguousarray(array), compression=compression)
    return path


def read_tif(path: str | os.PathLike) -> np.ndarray:
    import tifffile

    return tifffile.imread(str(path))


def write_png(path: str | os.PathLike, image: np.ndarray, level: int = 3) -> Path:
    """Atomic PNG write with OpenCV (grey or BGR uint8)."""
    import cv2

    path = Path(path)
    with atomic_path(path) as tmp:
        if not cv2.imwrite(str(tmp), np.ascontiguousarray(image), [cv2.IMWRITE_PNG_COMPRESSION, int(level)]):
            raise OSError(f"could not write {path}")
    return path


def receipt_path(out: Path, reader: str, side: str, depth: int) -> Path:
    from .tiling import depth_tag

    return out / "ink" / reader / ".done" / f"{side}_{depth_tag(depth)}.json"


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate field {key!r}")
        fields[key] = value
    return fields


def read_receipt(path: Path, reader: str, side: str, depth: int) -> Optional[dict]:
    """Missing markers are allowed for imported maps. A broken marker is not an import."""
    try:
        try:
            info = path.stat()
        except FileNotFoundError:
            if path.is_symlink():
                raise
            return None
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("expected a regular file")
        rec = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
        if not isinstance(rec, dict):
            raise ValueError("expected a JSON object")
        if rec.get("device") is not None and not isinstance(rec["device"], str):
            raise ValueError("device must be a string")
        for flag in ("pending", "write_pending"):
            if flag in rec and not isinstance(rec[flag], bool):
                raise ValueError(f"{flag} must be a boolean")
        for key, value in (("reader", reader), ("side", side), ("depth", int(depth))):
            if key in rec and (type(rec[key]) is not type(value) or rec[key] != value):
                raise ValueError(f"expected {key} {value!r}, got {rec[key]!r}")
    except (OSError, ValueError, RecursionError) as exc:
        raise RuntimeError(f"{path}: invalid completion receipt ({exc}). "
                           "Restore a valid receipt or use a new output folder") from exc
    return rec


def matches_receipt(out: Path, tiff: Path, rec: dict, *, verify_hash: bool) -> bool:
    """Check only the selected TIFF, without decoding the image on resume."""
    try:
        info = tiff.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        return False
    key = str(tiff.relative_to(out))
    if "file_sizes" in rec:
        sizes = rec["file_sizes"]
        size = sizes.get(key) if isinstance(sizes, dict) else None
        if type(size) is not int or size != info.st_size:
            return False
    if verify_hash or "output_sha256" in rec:
        hashes = rec.get("output_sha256")
        expected = hashes.get(key) if isinstance(hashes, dict) else None
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            return False
        if verify_hash and sha256_file(tiff) != expected:
            return False
    return True


def require_published_map(out: Path, reader: str, side: str, depth: int, tiff: Path, *,
                          raw: bool = False) -> Optional[dict]:
    """Check a published map and return its receipt, if recorded."""
    path = receipt_path(out, reader, side, depth)
    rec = read_receipt(path, reader, side, depth)
    if rec is None:
        return None
    if rec.get("write_pending") or rec.get("pending"):
        raise RuntimeError(f"{path}: map write is pending. Resume the original sweep before using this map")
    files = rec.get("files")
    key = "raw" if raw else "map"
    if "files" in rec and (not isinstance(files, dict) or files.get(key) != str(tiff.relative_to(out))):
        raise RuntimeError(f"{path}: no recorded {key} at {tiff}. Resume the original sweep")
    for field in ("surface_digest", "surface_layers_digest"):
        if field in rec and (not isinstance(rec[field], str) or not re.fullmatch(r"[0-9a-f]{64}", rec[field])):
            raise RuntimeError(f"{path}: invalid {field}. Restore the receipt or use a new output folder")
    if "surface_layers_digest" in rec and "surface_digest" not in rec:
        raise RuntimeError(f"{path}: missing surface_digest. Restore the receipt or use a new output folder")
    hashed = "output_sha256" in rec
    if not matches_receipt(out, tiff, rec, verify_hash=hashed):
        hint = " with --verify-output-hashes" if hashed else ""
        raise RuntimeError(f"{path}: missing or damaged output {tiff}. Resume the original sweep{hint}")
    return rec


def _volume_header(shape: tuple[int, int, int], voxel_um: float) -> bytes:
    return json.dumps([shape, float(voxel_um)]).encode()


def surface_digest(volume: np.ndarray | TiffStack, voxel_um: float) -> str:
    """Hash loaded voxels in sweep order without making a contiguous copy of the entire volume."""
    digest = hashlib.sha256(_volume_header(volume.shape, voxel_um))
    if isinstance(volume, np.ndarray) and volume.dtype == np.uint8 and volume.flags.c_contiguous:
        digest.update(volume)
    else:
        for i in range(volume.shape[0]):
            digest.update(np.ascontiguousarray(to_uint8(volume[i])))
    return digest.hexdigest()


class SurfaceLayersDigest:
    """Hash normalized voxels in row blocks, independent of block size and storage layout."""

    def __init__(self, shape: tuple[int, int, int], voxel_um: float) -> None:
        self._header = json.dumps(["layers-v1", shape, float(voxel_um)]).encode()
        self._layers = [hashlib.sha256() for _ in range(shape[0])]

    def update(self, block: np.ndarray) -> None:
        for digest, rows in zip(self._layers, block, strict=True):
            digest.update(rows)

    def hexdigest(self) -> str:
        result = hashlib.sha256(self._header)
        for layer in self._layers:
            result.update(layer.digest())
        return result.hexdigest()

    def checked_volume_digest(self, volume: np.ndarray | TiffStack, voxel_um: float, block: int) -> str:
        """Reconstruct a legacy sweep hash from the same bytes used for CT statistics."""
        digest = hashlib.sha256(_volume_header(volume.shape, voxel_um))
        for i, expected in enumerate(self._layers):
            layer = volume[i]
            actual = hashlib.sha256()
            for row in range(0, layer.shape[0], block):
                # Both hashes must see the same bytes even if the layer is memory mapped.
                pixels = to_uint8(layer[row:row + block]).tobytes()
                actual.update(pixels)
                digest.update(pixels)
            if actual.digest() != expected.digest():
                raise RuntimeError("redraw CT changed during verification. Retry after writes finish")
        return digest.hexdigest()


class _CheckedSurface(SurfaceVolume):
    """Check the blocks used for statistics and retain the original loaded-volume check."""

    def __init__(self, source: SurfaceVolume, volume: tuple[str, Path], layers: Optional[tuple[str, Path]]) -> None:
        super().__init__(source.path, source.name, source.layers, source.kind, source.voxel_size_um, source.meta)
        self._source = source
        self._volume = volume
        self._layer_hash = layers

    @staticmethod
    def _verify(actual: str, expected: tuple[str, Path]) -> None:
        digest, path = expected
        if actual != digest:
            raise RuntimeError(f"{path}: redraw CT does not match the sweep. "
                               "Use the original surface and --voxel-um")

    def iter_row_blocks(self, block: int = 256) -> Iterator[tuple[int, np.ndarray]]:
        if self.voxel_size_um is None:
            raise RuntimeError(f"{self._volume[1]}: pass the original --voxel-um to verify the redraw surface")
        # A mutable array can be restored after statistics consume a changed block.
        digest = SurfaceLayersDigest(self.shape, self.voxel_size_um)
        for row, data in self._source.iter_row_blocks(block):
            if isinstance(self.layers, np.ndarray) and np.may_share_memory(data, self.layers):
                data = data.copy()
            digest.update(data)
            yield row, data
            del data
        if self._layer_hash is None:
            # Legacy receipts have only a volume hash. The CT pass has cached all numbered TIFFs.
            self._verify(digest.checked_volume_digest(self.layers, self.voxel_size_um, block), self._volume)
            return
        self._verify(digest.hexdigest(), self._layer_hash)
        if isinstance(self.layers, (np.ndarray, TiffStack)):
            self._verify(surface_digest(self.layers, self.voxel_size_um), self._volume)


def file_identity(path: Path) -> Optional[tuple[int, int, int, int, int]]:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class MapSelection:
    """Check published maps from one surface, allowing imports without a recorded fingerprint."""

    def __init__(self, out: Path) -> None:
        self._before: dict[Path, Optional[tuple[int, int, int, int, int]]] = {}
        self._missing: set[Path] = set()
        self.out = out
        self._first: Optional[tuple[str, Path]] = None
        self._layers: Optional[tuple[str, Path]] = None

    def record_missing(self, path: Path) -> None:
        """Remember skipped raw maps so a late arrival cannot leave a partial export."""
        self._missing.add(path)

    def check_unchanged(self) -> None:
        """Recheck all selected inputs, including the ones verified before the last hash."""
        for path in self._missing:
            if path.is_file():
                raise RuntimeError(f"{path}: changed during verification. Retry after writes finish")
        for path, before in self._before.items():
            if file_identity(path) != before:
                raise RuntimeError(f"{path}: changed during verification. Retry after writes finish")

    def for_redraw(self, surface: SurfaceVolume) -> SurfaceVolume:
        if self._first is None or (self._layers is None and not isinstance(surface.layers, (np.ndarray, TiffStack))):
            return surface
        return _CheckedSurface(surface, self._first, self._layers)

    def check(self, reader: str, side: str, depth: int, path: Path, *, raw: bool = False) -> None:
        for source in (receipt_path(self.out, reader, side, depth), path):
            self._before.setdefault(source, file_identity(source))
        rec = require_published_map(self.out, reader, side, depth, path, raw=raw)
        if rec is None:
            return
        self._first = self._match(self._first, rec.get("surface_digest"), path)
        self._layers = self._match(self._layers, rec.get("surface_layers_digest"), path)

    @staticmethod
    def _match(first: Optional[tuple[str, Path]], digest: Optional[str], path: Path) -> Optional[tuple[str, Path]]:
        if digest is None:
            return first
        if first is None:
            return digest, path
        if digest != first[0]:
            raise RuntimeError(f"{path} and {first[1]} come from different surfaces. "
                               "Use a separate output folder for each surface")
        return first


def write_json(path: str | os.PathLike, obj: Any) -> Path:
    path = Path(path)
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=1, sort_keys=False, default=_json_default) + "\n")
    return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def sha256_file(path: str | os.PathLike, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def write_zarr_layers(path: str | os.PathLike, layers: np.ndarray, attrs: Optional[dict] = None,
                      chunks: tuple[int, int] = (128, 128)) -> Path:
    """Write a uint8 ``(L, H, W)`` stack as a zarr v2 group with array ``"0"`` (level 0 only), Blosc lz4.

    This layout is read by inksweep, by villa's ``infer`` and by the PHerc. 343 scripts (which open group ``"0"``).
    """
    import fcntl
    import numcodecs
    import shutil
    import zarr

    path = Path(path)
    layers = np.ascontiguousarray(layers, dtype=np.uint8)
    n, h, w = layers.shape
    chunk = (n, min(chunks[0], h), min(chunks[1], w))
    comp = numcodecs.Blosc(cname="lz4", clevel=3, shuffle=1)
    major = int(zarr.__version__.split(".")[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=f".{path.name}.", dir=path.parent))
    tmp = staging / "new"
    backup = staging / "previous"
    preserve_staging = False
    try:
        if major >= 3:
            g = zarr.open_group(str(tmp), mode="w", zarr_format=2)
            arr = g.create_array("0", shape=layers.shape, chunks=chunk, dtype="uint8", fill_value=0,
                                 compressors=comp, chunk_key_encoding={"name": "v2", "separator": "/"})
        else:
            g = zarr.open_group(str(tmp), mode="w")
            arr = g.create_dataset("0", shape=layers.shape, chunks=chunk, dtype="uint8", fill_value=0,
                                   compressor=comp, dimension_separator="/")
        arr[:] = layers
        if attrs:
            g.attrs.update(json.loads(json.dumps(attrs, default=_json_default)))

        # Lock the parent only during publication, so writers cannot interleave rename and rollback.
        parent_fd = os.open(path.parent, os.O_RDONLY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                raise ValueError(f"expected a Zarr directory at {path}")
            if path.exists():
                os.rename(path, backup)
            try:
                os.rename(tmp, path)
            except BaseException as error:
                if backup.exists():
                    try:
                        os.rename(backup, path)
                    except OSError as restore_error:
                        preserve_staging = True
                        error.add_note(f"Could not restore the previous Zarr stack at {backup}: {restore_error}")
                raise
        finally:
            os.close(parent_fd)
    finally:
        if not preserve_staging:
            shutil.rmtree(staging, ignore_errors=True)
    return path
