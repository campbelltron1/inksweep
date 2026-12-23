"""Equivalence of inksweep maps with the reference pipeline's maps, export under the reference's file names, and the
layer-by-layer comparison of two renders.

The PHerc. 343 recipe stores villa maps as ``<name>__<model>__L66s<s>[_reverse].tif`` (uint8 ``trunc(255 p)``,
``s = L//2 + d - 8``) and Hecate maps as ``<name>__hecate__L66zc<zc>[_reverse].png`` (uint8 ``round(255 p)`` on the
9.6 µm grid, ``zc = (L-1)/2 + d``); ``_reverse`` marks the reverse orientation (its reading side).

:func:`compare` quantises inksweep's raw maps with the reference's own rule and compares them with the reference files
in those 8-bit units: Pearson r, the largest absolute difference (in units of 1/255), the share of equal pixels.
Both thresholds must be finite. A map passes when ``r >= r_min`` and ``max_abs_diff <= max_diff``
(exact mode: 0.9999 and 1/255; fast mode: 0.999).
:func:`export_reference` writes inksweep maps under the reference names, so the recipe's own ``ensemble_maps.py`` and
``make_submission_image.py`` can be run on them unchanged.

:func:`compare_renders` compares two surface volumes of one mesh (e.g. VC3D's render and ``inksweep render``'s) layer
by layer; ``inksweep compare-render`` prints its table.
"""
from __future__ import annotations

import json
import math
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import chain, combinations
from operator import index
from os.path import samestat
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Sequence
from unicodedata import normalize

import numpy as np

from . import ensemble
from . import io as iox
from ._paths import check_publication
from .tiling import depth_tag

#: inksweep reader name -> the recipe's model key in file names
REFERENCE_KEYS = {"dnative": "dnative", "ink9_s42": "hybrid_3d2d-seed42", "ink9_s43": "hybrid_3d2d-seed43",
                  "hecate": "hecate", "readerv2": "readerv2", "readerv3": "readerv3", "d9v4c": "d9v4c"}


def _check_storage(storage: str) -> None:
    if not isinstance(storage, str) or storage not in ("u8_floor", "u8_round"):
        raise ValueError(f"reference storage must be 'u8_floor' or 'u8_round', got {storage!r}")


def _validate_reference_selection(readers: Sequence[str], depths: Sequence[int],
                                  orientations: Sequence[str], reading: str,
                                  storages: Optional[dict]) -> list[int]:
    """Validate the selection and return plain integer offsets for recipe arithmetic."""
    sides = ("forward", "reverse")
    if reading not in sides:
        raise ValueError("reading must be forward or reverse")
    if (isinstance(orientations, str) or any(o not in sides for o in orientations)
            or len(set(orientations)) != len(orientations)):
        raise ValueError("orientations must be a sequence of distinct forward or reverse entries")
    # depth_tag truncates floats, whereas reference_name uses the original
    # offset. Use one integer for both and avoid narrow NumPy arithmetic.
    offsets = []
    try:
        if isinstance(depths, str):
            raise TypeError
        for d in depths:
            if isinstance(d, (bool, np.bool_)):
                raise TypeError
            offsets.append(index(d))
    except TypeError:
        raise ValueError("depths must be a sequence of integer offsets") from None
    if len(set(offsets)) != len(offsets):
        raise ValueError("depths must be a sequence of distinct offsets")
    if isinstance(readers, str):
        raise ValueError("readers must be a sequence of names, not a single string")

    if storages is not None and not isinstance(storages, Mapping):
        raise ValueError("storages must map reader names to reference storage rules")

    # A plugin can use a recipe key directly, so distinct names may target the same files.
    seen: dict[str, str] = {}
    for reader in readers:
        key = REFERENCE_KEYS.get(reader, reader)
        if key in seen:
            raise ValueError(f"readers {seen[key]!r} and {reader!r} share reference key {key!r}")
        seen[key] = reader
        if storages is not None and reader in storages:
            _check_storage(storages[reader])
    return offsets


def _layer_count(value: int) -> int:
    # NumPy integers can wrap when applying the recipe offset.
    try:
        if not isinstance(value, (bool, np.bool_)):
            count = index(value)
            if count > 0:
                return count
    except TypeError:
        pass
    raise ValueError("n_layers must be a positive integer")


def reference_name(name: str, reader: str, orientation: str, d: int, n_layers: int = 66) -> str:
    n_layers = _layer_count(n_layers)
    d = index(d)
    rev = "_reverse" if orientation == "reverse" else ""
    key = REFERENCE_KEYS.get(reader, reader)
    if reader.startswith("hecate"):
        return f"{name}__{key}__L{n_layers}zc{(n_layers - 1) / 2 + d:.2f}{rev}.png"
    return f"{name}__{key}__L{n_layers}s{n_layers // 2 + d - 8}{rev}.tif"


def _check_reference_aliases(out: Path, directory: Path, name: str, readers: Sequence[str],
                             depths: Sequence[int], orientations: Sequence[str], reading: str,
                             n_layers: int, *, exporting: bool) -> None:
    """Check similar recipe keys against the filesystem that holds the references."""
    groups: dict[str, list[str]] = {}
    for reader in readers:
        key = normalize("NFD", REFERENCE_KEYS.get(reader, reader)).casefold()
        groups.setdefault(key, []).append(reader)

    for group in groups.values():
        if len(group) < 2:
            continue
        for orientation in orientations:
            side = "reading" if orientation == reading else "blind"
            for d in depths:
                paths = [directory / reference_name(name, reader, orientation, d, n_layers)
                         for reader in group
                         if (out / "ink" / reader / "raw" / side / f"{depth_tag(d)}.tif").is_file()]
                if len(paths) > 1:
                    _check_reference_paths(paths, exporting=exporting)


def _check_reference_paths(paths: list[Path], *, exporting: bool) -> None:
    if exporting:
        # Even absent files can collide. Probe inside a private directory on the same volume.
        directory = paths[0].parent
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as probe:
            for path in paths:
                try:
                    (Path(probe) / path.name).touch(exist_ok=False)
                except FileExistsError:
                    raise ValueError(f"readers use the same reference file: {path}") from None
        return

    # Comparison can run on a read-only volume. Distinct hard links and
    # symlinks are valid even when they share the same pixels.
    for a, b in combinations(paths, 2):
        if a.is_file() and b.is_file() and samestat(a.lstat(), b.lstat()):
            entries = {p.name for p in a.parent.iterdir()}
            if not {a.name, b.name} <= entries:
                raise ValueError(f"readers use the same reference file: {a} and {b}")


_PIXEL_BLOCK = 128 * 1024


def quantise(m: np.ndarray, storage: str) -> np.ndarray:
    """The reference's 8-bit storage of a float map in [0, 1]."""
    _check_storage(storage)
    m = np.asarray(m)
    if m.dtype.kind not in "buif":
        raise ValueError(f"expected real numeric probabilities, got {m.dtype}")
    levels = np.empty(m.shape, dtype=np.uint8)
    scratch = np.empty(min(m.size, _PIXEL_BLOCK), dtype=np.float32)
    # Match float32 recipe arithmetic without a full-size cast of the input.
    blocks = np.nditer([m, levels], flags=["external_loop", "buffered", "zerosize_ok"],
                       op_dtypes=[np.float32, np.uint8], casting="same_kind",
                       op_flags=[["readonly"], ["writeonly"]], buffersize=_PIXEL_BLOCK)
    for raw, out in blocks:
        # Check before clipping so a broken prediction cannot match black or white.
        if not np.isfinite(raw).all():
            raise ValueError("cannot quantise a raw map with non-finite probabilities")
        scaled = scratch[:raw.size]
        np.clip(raw, 0, 1, out=scaled)
        scaled *= np.float32(255)
        if storage == "u8_round":
            np.rint(scaled, out=scaled)
        out[:] = scaled
    return levels


def _read_reference_tif(path: Path) -> np.ndarray:
    import tifffile

    try:
        with tifffile.TiffFile(path) as tif:
            # asarray defaults to the first series and returns palette indices unchanged.
            if len(tif.pages) != 1 or len(tif.series) != 1 or len(tif.series[0].shape) != 2:
                raise ValueError("expected a single 2D TIFF map")
            page = tif.pages[0]
            if page.photometric == tifffile.PHOTOMETRIC.PALETTE:
                raise ValueError("TIFF palette indices cannot be used as grey levels")
            # Some codecs pad a short strip with zeros instead of failing.
            size = tif.filehandle.size
            if any(offset + count > size for offset, count in zip(page.dataoffsets, page.databytecounts)):
                raise ValueError("truncated TIFF data")
            return tif.asarray()
    except (OSError, ValueError, RuntimeError, tifffile.TiffFileError) as exc:
        raise OSError(f"cannot read {path}: {exc}") from exc


def read_reference(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".png":
        import cv2

        try:
            a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        except cv2.error as exc:
            raise OSError(f"cannot read {path}: {exc}") from exc
        if a is None:
            raise OSError(f"cannot read {path}")
        if a.ndim == 3:
            # A grey PNG may have replicated BGR channels. Ignore alpha as before.
            if not np.array_equal(a[..., 0], a[..., 1]) or not np.array_equal(a[..., 0], a[..., 2]):
                raise ValueError(f"{path}: expected an 8-bit grey map, got different colour channels")
            a = a[..., 0]
    else:
        a = _read_reference_tif(path)
    return _grey_levels(a, path)


def _grey_levels(a: np.ndarray, source: str | Path) -> np.ndarray:
    if a.dtype != np.uint8:
        # Accept other containers only when conversion neither truncates nor wraps levels.
        if a.dtype.kind in "buif":
            with np.errstate(invalid="ignore"):
                levels = a.astype(np.uint8)
            if np.array_equal(a, levels):
                return levels
        raise ValueError(f"{source}: expected 8-bit grey levels, got incompatible {a.dtype} values")
    return a


@dataclass
class MapComparison:
    reader: str
    side: str
    orientation: str
    depth: int
    reference: str
    shape: tuple
    pearson_r: float
    max_abs_diff: float          # in [0, 1] units (1/255 = one grey level)
    mean_abs_diff: float
    frac_equal: float
    frac_off_by_more_than_one: float
    passed: bool
    note: str = ""


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return float("nan")
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    x -= x.mean()
    y -= y.mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    # Centering erases the levels of constant maps. Compare the original pixels.
    return float((x * y).sum() / den) if den > 0 else (1.0 if np.array_equal(a, b) else 0.0)


_PIXEL_KEYS = ("n", "sa", "sb", "saa", "sbb", "sab", "max", "sum_abs", "equal", "within1")


def _accumulate_pixels(s: dict, x: np.ndarray, y: np.ndarray) -> None:
    """Add a pair of 8- or 16-bit integer blocks to the comparison statistics."""
    if not x.size:
        return
    # Mixed int16/uint16 samples can differ by 98303. Cross-products can
    # be negative, while the unsigned square can exceed int32.
    if x.dtype.kind == "i" or y.dtype.kind == "i":
        difference, product = np.int32, np.int64
    elif x.dtype.itemsize == 2 or y.dtype.itemsize == 2:
        difference, product = np.int32, np.uint32
    else:
        difference, product = np.int16, np.uint16
    diff = np.subtract(x, y, dtype=difference)
    np.abs(diff, out=diff)
    s["n"] += int(x.size)
    s["sa"] += int(x.sum())
    s["sb"] += int(y.sum())
    s["saa"] += int(np.multiply(x, x, dtype=product).sum(dtype=np.int64))
    s["sbb"] += int(np.multiply(y, y, dtype=product).sum(dtype=np.int64))
    s["sab"] += int(np.multiply(x, y, dtype=product).sum(dtype=np.int64))
    s["max"] = max(s["max"], int(diff.max()))
    s["sum_abs"] += int(diff.sum())
    s["equal"] += int((diff == 0).sum())
    s["within1"] += int((diff <= 1).sum())


def _pixel_pearson(s: dict) -> float:
    return pearson_from_sums(s["n"], s["sa"], s["sb"], s["saa"], s["sbb"], s["sab"], s["equal"])


def _pixel_sums(ours: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None,
                *, require_u8: bool = True) -> dict:
    # Iterate the views together, including zeros. Even a strided map or dense
    # integer mask only needs temporary arrays for one block at a time.
    s = dict.fromkeys(_PIXEL_KEYS, 0)
    arrays = [ours, ref] if mask is None else [ours, ref, mask]
    for block in np.nditer(arrays, flags=["external_loop", "buffered", "zerosize_ok"], buffersize=_PIXEL_BLOCK):
        x, y = block[:2]
        if mask is not None:
            selected = block[2].astype(bool, copy=False)
            x, y = x[selected], y[selected]
        if require_u8:
            x, y = _grey_levels(x, "ours"), _grey_levels(y, "reference")
        _accumulate_pixels(s, x, y)
    return s


def _validate_map_thresholds(r_min: float, max_diff: float) -> None:
    if not math.isfinite(r_min):
        raise ValueError("r_min must be finite")
    if not math.isfinite(max_diff):
        raise ValueError("max_diff must be finite")


def compare_map(ours: np.ndarray, ref: np.ndarray, r_min: float, max_diff: float,
                mask: Optional[np.ndarray] = None) -> dict:
    """Compare quantised maps. Selected samples must represent 8-bit grey levels exactly."""
    _validate_map_thresholds(r_min, max_diff)
    if ours.shape != ref.shape:
        return dict(pearson_r=float("nan"), max_abs_diff=float("nan"), mean_abs_diff=float("nan"), frac_equal=0.0,
                    frac_off_by_more_than_one=1.0, passed=False, note=f"shape {ours.shape} != {ref.shape}")
    if mask is not None:
        if mask.shape != ours.shape:
            raise ValueError(f"mask shape {mask.shape} != map shape {ours.shape}")
        if mask.dtype.kind not in "bui":
            raise ValueError("expected a boolean or integer pixel mask")
    s = _pixel_sums(ours, ref, mask)
    n = s["n"]
    if not n:
        return dict(pearson_r=float("nan"), max_abs_diff=float("nan"), mean_abs_diff=float("nan"), frac_equal=0.0,
                    frac_off_by_more_than_one=1.0, passed=False, note="no pixels to compare")
    res = dict(pearson_r=_pixel_pearson(s),
               max_abs_diff=s["max"] / 255.0, mean_abs_diff=s["sum_abs"] / n / 255.0,
               frac_equal=s["equal"] / n, frac_off_by_more_than_one=(n - s["within1"]) / n)
    res["passed"] = bool(res["pearson_r"] >= r_min and res["max_abs_diff"] <= max_diff + 1e-12)
    return res


def check_report_inputs(path: Path, *inputs: Path) -> None:
    """Neither report rename may replace an input or make a missing map appear."""
    outputs = (path, path.with_suffix(".md"))
    for source in inputs:
        check_publication(outputs, source, "a comparison input", operation="comparison report", include_missing=True)


def _reference_stamp(path: Path) -> Optional[tuple[int, int, int, int, int]]:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def compare(out_dir: str | Path, reference_dir: str | Path, name: str, readers: Sequence[str],
            depths: Sequence[int], orientations: Sequence[str] = ("reverse", "forward"), reading: str = "reverse",
            r_min: float = 0.9999, max_diff: float = 1 / 255, n_layers: int = 66,
            storages: Optional[dict] = None, *, report_path: Optional[Path] = None) -> dict:
    """Compare every (reader, orientation, depth) raw map with the reference file; returns the report dict."""
    _validate_map_thresholds(r_min, max_diff)
    n_layers = _layer_count(n_layers)
    depths = _validate_reference_selection(readers, depths, orientations, reading, storages)
    _check_reference_aliases(Path(out_dir), Path(reference_dir), name, readers, depths, orientations, reading,
                             n_layers, exporting=False)
    out, ref_dir = Path(out_dir), Path(reference_dir)
    if report_path is not None:
        names = {normalize("NFD", p.name).casefold() for p in (report_path, report_path.with_suffix(".md"))}
        checked: set[Path] = set()
        reused: set[Path] = set()

        def check_maps(*paths: Path) -> None:
            for path in paths:
                parent = path.parent
                # The first map checks the route to its directory. Later links and
                # matching names (including missing completion markers) still need a full check.
                if (parent in checked and normalize("NFD", path.name).casefold() not in names
                        and not path.is_symlink()):
                    reused.add(parent)
                    continue
                check_report_inputs(report_path, path)
                if parent not in checked and parent.is_dir():
                    checked.add(parent)

        # Ensemble products are shared across readers, even for a single-orientation comparison.
        for d in depths:
            check_maps(ensemble.map_file(out, "ensemble", "reading", d),
                       ensemble.map_file(out, "ensemble", "blind", d),
                       out / "ink" / f"preview_{depth_tag(d)}.png")
    # A reference export replaces maps one at a time. Check the whole selection
    # across the read loop, including files that were missing at the start.
    references = {(reader, orientation, d): ref_dir / reference_name(name, reader, orientation, d, n_layers)
                  for reader in readers for orientation in orientations for d in depths}
    before = {path: _reference_stamp(path) for path in references.values()}
    storages = storages or {}
    rows: list[MapComparison] = []
    for reader in readers:
        storage = storages.get(reader, "u8_round" if reader.startswith("hecate") else "u8_floor")
        for orientation in orientations:
            side = "reading" if orientation == reading else "blind"
            for d in depths:
                raw = out / "ink" / reader / "raw" / side / f"{depth_tag(d)}.tif"
                refp = references[reader, orientation, d]
                if report_path is not None:
                    marker = out / "ink" / reader / ".done" / f"{side}_{depth_tag(d)}.json"
                    check_maps(raw, refp, marker, ensemble.map_file(out, reader, side, d))
                if not raw.is_file() or not refp.is_file():
                    rows.append(MapComparison(reader, side, orientation, d, refp.name, (), float("nan"), float("nan"),
                                              float("nan"), 0.0, 1.0, False,
                                              "missing: " + ("ours" if not raw.is_file() else "reference")))
                    continue
                ours = quantise(iox.read_tif(raw), storage)
                try:
                    ref = read_reference(refp)
                except OSError as exc:
                    rows.append(MapComparison(reader, side, orientation, d, refp.name, tuple(ours.shape),
                                              float("nan"), float("nan"), float("nan"), 0.0, 1.0, False, str(exc)))
                    del ours
                    continue
                res = compare_map(ours, ref, r_min, max_diff)
                rows.append(MapComparison(reader, side, orientation, d, refp.name, tuple(ours.shape), **res))
                del ours, ref  # Release both maps before decoding the next float TIFF.
    for path, stamp in before.items():
        if _reference_stamp(path) != stamp:
            raise RuntimeError(f"{path}: reference changed during comparison. Retry after writes finish")
    if report_path is not None and reused:
        # A directory link can be redirected while the maps are being read.
        check_report_inputs(report_path, *sorted(reused))
    compared = [r for r in rows if not r.note.startswith("missing")]
    measured = [r for r in compared if math.isfinite(r.max_abs_diff)]
    summary = dict(maps=len(rows), compared=len(compared), passed=sum(r.passed for r in rows),
                   missing=len(rows) - len(compared),
                   worst_r=min((r.pearson_r for r in measured), default=float("nan")),
                   worst_max_abs_diff=max((r.max_abs_diff for r in measured), default=float("nan")),
                   mean_frac_equal=float(np.mean([r.frac_equal for r in measured])) if measured else float("nan"),
                   criteria=dict(r_min=r_min, max_abs_diff=max_diff))
    summary["all_passed"] = bool(compared) and summary["passed"] == len(rows)
    return dict(summary=summary, maps=[asdict(r) for r in rows])


def compare_images(ours_dir: str | Path, reference_dir: str | Path, pattern: str = "*.png",
                   *, report_path: Optional[Path] = None) -> dict:
    """Compare 8- or 16-bit integer images at matching relative paths under the two directories."""
    ours, reference = Path(ours_dir), Path(reference_dir)
    if ".." in Path(pattern).parts:
        raise ValueError("image pattern must not contain '..'")
    if not reference.is_dir():
        return dict(images=[], note=f"Reference grey image directory unavailable: {reference}")

    def pairs() -> list[tuple[Path, Path]]:
        selected = [(ours / ref.relative_to(reference), ref) for ref in sorted(reference.glob(pattern))]
        if report_path is not None:
            # Recheck each directory after the reads, in case a redraw changed a link.
            # Within one selection only a linked PNG can lead to a JSON or Markdown output
            # once we have checked the route to its directory.
            checked: set[Path] = set()
            json_report = report_path.suffix.casefold() == ".json"
            for image in chain.from_iterable(selected):
                parent = image.parent
                if (json_report and image.suffix.casefold() == ".png" and parent in checked
                        and not image.is_symlink()):
                    continue
                check_report_inputs(report_path, image)
                if parent not in checked and parent.is_dir():
                    checked.add(parent)
        return selected

    selected = pairs()
    if not selected:
        return dict(images=[], note=f"No reference grey images matching {pattern!r} in {reference}")

    # A redraw replaces one preview at a time. Check the whole set on both
    # sides so individually correct rows cannot describe different redraws.
    try:
        before = {p: _reference_stamp(p) for pair in selected for p in pair}
    except OSError as exc:
        return dict(images=[], note=f"Could not check grey images: {exc}")
    images = [dict(image=ref.relative_to(reference).as_posix(), **_compare_image(mine, ref))
              for mine, ref in selected]
    current = pairs()
    try:
        if current != selected or any(_reference_stamp(p) != stamp for p, stamp in before.items()):
            return dict(images=[], note="Grey images changed during comparison. Retry after writes finish")
    except OSError as exc:
        return dict(images=[], note=f"Could not check grey images: {exc}")
    return dict(images=images)


def _compare_image(mine: Path, ref: Path) -> dict:
    """Keep decoded arrays and any wide differences local to this pair."""
    import cv2

    if not mine.is_file():
        return dict(note="missing in ours")
    if not ref.is_file():
        return dict(note="missing in reference")
    # OpenCV can raise instead of returning None, for example at its pixel limit.
    try:
        a = cv2.imread(str(mine), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        return dict(note=f"cannot decode ours: {exc}")
    try:
        b = cv2.imread(str(ref), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        return dict(note=f"cannot decode reference: {exc}")
    if a is None or b is None or a.shape != b.shape:
        return dict(note="unreadable or shape differs")
    # Casting floats to int32 can hide sub-unit differences. Wider integers
    # can overflow the signed subtraction even when both samples fit.
    for side, image in (("ours", a), ("reference", b)):
        if image.dtype.kind not in "iu" or image.dtype.itemsize > 2:
            return dict(note=f"expected 8- or 16-bit integer samples in {side}, got {image.dtype}")
    # Count each channel as a sample, including alpha.
    s = _pixel_sums(a, b, require_u8=False)
    return dict(frac_equal=s["equal"] / s["n"], max_abs_diff=s["max"],
                pearson_r=_pixel_pearson(s))


class _StatsObject(dict):
    """Keep duplicate keys until we know which fields the comparison uses."""

    def __init__(self, pairs=()):
        super().__init__()
        self.duplicates = set()
        for key, value in pairs:
            if key in self:
                self.duplicates.add(key)
            self[key] = value

    def require_unique(self, name, fields=None):
        for key in self.duplicates:
            if fields is None or key in fields:
                raise ValueError(f"duplicate key {key!r} in {name}")


def load_stats(path: Path) -> dict:
    """Validate only the fields used by compare_stats. Incomplete models can omit statistics."""
    if not path.is_file():
        raise ValueError("expected a regular file")
    stats = json.loads(path.read_text(), object_pairs_hook=_StatsObject)
    if not isinstance(stats, _StatsObject) or not isinstance(stats.get("models", {}), dict):
        raise ValueError("expected a statistics object with optional model entries")

    stats.require_unique("statistics", ("models", "ensemble", "ct"))
    models = stats.get("models", _StatsObject())
    models.require_unique("models")

    def check(section, name, fields):
        if not isinstance(section, _StatsObject):
            raise ValueError(f"{name} must be an object")
        section.require_unique(name, fields)
        for key in fields:
            value = section.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"{name}.{key} must be a finite number or null")

    for model, section in models.items():
        check(section, f"models.{model}", ("p1", "p99_5", "mean", "sd"))
    for name in ("ensemble", "ct"):
        if name in stats:
            check(stats[name], name, ("p1", "p99_5"))
    return stats


def compare_stats_files(ours: Path, reference: Path) -> dict:
    """Compare a pair of statistics files only if both stay unchanged across the two reads."""
    sources = ours, reference
    before = {path: _reference_stamp(path) for path in sources}
    stats = []
    for path in sources:
        try:
            stats.append(load_stats(path))
        except (OSError, ValueError, OverflowError, RecursionError) as exc:
            raise ValueError(f"Could not read statistics file {path}: {exc}") from exc
    for path, stamp in before.items():
        if _reference_stamp(path) != stamp:
            raise ValueError(f"{path}: statistics changed during comparison. Retry after writes finish")
    return compare_stats(*stats)


def compare_stats(ours: dict, ref: dict) -> dict:
    """Compare recipe statistics, nesting a model under 'model' if its name matches an aggregate."""
    from .ensemble import RECIPE_NAMES

    local = ours.get("models", {})
    reference = ref.get("models", {})
    aliases = {recipe: reader for reader, recipe in RECIPE_NAMES.items()}
    aliases.update(RECIPE_NAMES)
    out: dict = {}
    for m, s in reference.items():
        # Reserve exact matches before using an alias, regardless of reference order.
        alias = aliases.get(m)
        key = alias if m not in local and alias is not None and alias not in reference else m
        o = local.get(key, {})
        out[m] = {k: _rel(o.get(k), s.get(k)) for k in ("p1", "p99_5", "mean", "sd")}
    for section in ("ensemble", "ct"):
        model = out.pop(section, None)
        out[section] = {k: _rel(ours.get(section, {}).get(k), ref.get(section, {}).get(k))
                        for k in ("p1", "p99_5")}
        if model is not None:
            out[section]["model"] = model
    return out


def _rel(a, b):
    if a is None or b is None:
        return None
    absolute = abs(a - b)
    scale = max(abs(b), 1e-12)
    # An exact integer difference may be larger than the largest float.
    if absolute == math.inf:
        # Scale before subtracting to recover a finite ratio for opposite signs.
        return dict(ours=a, reference=b, abs_diff=None, rel_diff=abs(a / scale - b / scale),
                    note="Absolute difference exceeds the finite float range")
    relative = absolute / scale
    if relative == math.inf:
        return dict(ours=a, reference=b, abs_diff=absolute, rel_diff=None,
                    note="Relative difference exceeds the finite float range")
    return dict(ours=a, reference=b, abs_diff=absolute, rel_diff=relative)


def export_reference(out_dir: str | Path, dest: str | Path, name: str, readers: Sequence[str],
                     depths: Sequence[int], orientations: Sequence[str] = ("reverse", "forward"),
                     reading: str = "reverse", n_layers: int = 66, storages: Optional[dict] = None) -> int:
    """Write inksweep raw maps as the recipe's files (names and 8-bit encodings). Returns the number written."""
    import cv2

    n_layers = _layer_count(n_layers)
    depths = _validate_reference_selection(readers, depths, orientations, reading, storages)
    _check_reference_aliases(Path(out_dir), Path(dest), name, readers, depths, orientations, reading,
                             n_layers, exporting=True)
    out, dest = Path(out_dir), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    storages = storages or {}
    n = 0
    for reader in readers:
        storage = storages.get(reader, "u8_round" if reader.startswith("hecate") else "u8_floor")
        for orientation in orientations:
            side = "reading" if orientation == reading else "blind"
            for d in depths:
                raw = out / "ink" / reader / "raw" / side / f"{depth_tag(d)}.tif"
                if not raw.is_file():
                    continue
                q = quantise(iox.read_tif(raw), storage)
                target = dest / reference_name(name, reader, orientation, d, n_layers)
                if target.suffix == ".png":
                    if not cv2.imwrite(str(target), q):
                        raise OSError(target)
                else:
                    iox.write_tif(target, q, compression="lzw")
                n += 1
    return n


def format_diff_limit(limit: float) -> str:
    """Show the actual threshold, even when it falls between two grey levels."""
    levels = float(limit) * 255
    if not math.isfinite(levels):
        return str(limit)
    return f"{levels:.15g}/255"


def _stats_notes(stats):
    for group, fields in stats.items():
        for field, delta in fields.items():
            if field == "model":
                # A model named ct or ensemble shares the aggregate's section.
                yield from _stats_notes({f"{group}.model": delta})
            elif delta and "note" in delta:
                yield f"{group}.{field}: {delta['note']}"


def markdown_table(report: dict, limit: int = 40, *, include_file_notes: bool = True) -> str:
    # Saved reports use JSON null for an unavailable measurement.
    def metric(value):
        return math.nan if value is None else value

    def order(row):
        r = metric(row["pearson_r"])
        return row["passed"], -1 if math.isnan(r) else r

    s = report["summary"]
    criteria = s["criteria"]
    limit_text = format_diff_limit(metric(criteria["max_abs_diff"]))
    lines = [f"maps {s['maps']}, compared {s['compared']}, passed {s['passed']}, missing {s['missing']}; "
             f"worst r {metric(s['worst_r']):.6f}, worst max |diff| {metric(s['worst_max_abs_diff']) * 255:.0f}/255; "
             f"criteria r >= {metric(criteria['r_min'])}, max |diff| <= {limit_text}",
             "", "| reader | side | d | r | max abs diff | equal px | pass | note |",
             "|---|---|---|---|---|---|---|---|"]
    rows = sorted(report["maps"], key=order)
    for r in rows[:limit]:
        note = " ".join(r.get("note", "").splitlines()).replace("|", "&#124;")
        lines.append(f"| {r['reader']} | {r['side']} | {r['depth']:+d} | {metric(r['pearson_r']):.6f} | "
                     f"{metric(r['max_abs_diff']) * 255:.0f}/255 | {r['frac_equal']:.4f} | "
                     f"{'yes' if r['passed'] else 'NO'} | {note} |")

    def single_line(text):
        # Paths and model names can contain newlines or escaped non-UTF-8 bytes.
        return " ".join(text.splitlines()).encode("utf-8", "backslashreplace").decode("utf-8")

    def diagnostics(title, details):
        cap = max(0, limit)
        count = 0
        for detail in details:
            if count == 0:
                lines.extend(("", title, ""))
            if count < cap:
                lines.append("- " + single_line(detail))
            count += 1
        if count > cap:
            lines.append(f"- {count - cap} more in the JSON report")

    grey = report.get("grey_images", {})
    if include_file_notes:
        for note in (report.get("stats_note"), grey.get("note")):
            if note:
                lines.extend(("", single_line(note)))
    diagnostics("Statistics diagnostics", _stats_notes(report.get("stats", {})))
    diagnostics("Grey image diagnostics", (
        f"{row['image']}: {row['note']}" for row in grey.get("images", ()) if row.get("note")
    ))
    return "\n".join(lines)


def _json_metrics(value):
    """Keep NaN in the numerical results, but never emit it as a JSON token."""
    if isinstance(value, dict):
        return {k: _json_metrics(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_metrics(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def _save_report(report: dict, path: Path, table: str) -> None:
    from tempfile import mkdtemp

    if path.suffix.lower() == ".md":
        raise ValueError("Choose a JSON report path such as report.json; .md is reserved for its table")
    md = path.with_suffix(".md")
    for dest in (path, md):
        if not dest.is_symlink() and dest.is_dir():
            raise IsADirectoryError(dest)

    # Prepare both files before replacing either directory entry. Writing the
    # table in place can truncate another file, including the JSON via a link.
    path.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(dir=path.parent))
    retain = False
    try:
        data = iox.write_json(folder / "report.json", _json_metrics(report))
        text = folder / "report.md"
        text.write_text(table + "\n", encoding="utf-8")

        # Only JSON needs a backup. Once the table rename succeeds the pair is complete.
        previous = folder / "previous"
        if path.is_symlink():
            previous.symlink_to(path.readlink())
        elif path.is_file():
            try:
                previous.hardlink_to(path)
            except OSError:
                shutil.copy2(path, previous)
        elif path.exists():
            raise OSError(f"Cannot replace non-file report: {path}")
        else:
            previous = None

        staged = data.stat()
        try:
            data.replace(path)
            text.replace(md)
        except (OSError, KeyboardInterrupt) as error:
            # An interrupt may arrive on either side of a successful rename.
            if not data.exists() and text.exists():
                try:
                    # A second writer may have edited the published file in place.
                    current = path.lstat()
                    if (not samestat(current, staged) or current.st_size != staged.st_size
                            or current.st_mtime_ns != staged.st_mtime_ns):
                        raise OSError("JSON destination changed after publication")
                    if previous is None:
                        path.unlink()
                    else:
                        previous.replace(path)
                except (OSError, KeyboardInterrupt) as failure:
                    retain = previous is not None
                    if retain:
                        error.add_note(f"Could not restore {path} from {previous}: {failure}")
                    else:
                        error.add_note(f"Could not remove {path}: {failure}")
            raise
    finally:
        if not retain:
            shutil.rmtree(folder)


def save_report(report: dict, path: str | Path) -> None:
    _save_report(report, Path(path), markdown_table(report))


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------------------------------------- renders
def pearson_from_sums(n: int, sa: int, sb: int, saa: int, sbb: int, sab: int, n_equal: int) -> float:
    """Pearson r from exact integer sums (Python integers: no cancellation however many voxels)."""
    if n == 0:
        return float("nan")
    num = n * sab - sa * sb
    va = n * saa - sa * sa
    vb = n * sbb - sb * sb
    if va <= 0 or vb <= 0:                       # a constant layer: r is undefined; 1 if the two are identical
        return 1.0 if n_equal == n else 0.0
    return num / math.sqrt(va * vb)


def _chunk_rows(layers: object) -> int:
    chunks = getattr(layers, "chunks", None)
    try:
        return int(chunks[1]) if chunks is not None and len(chunks) == 3 else 0
    except (TypeError, ValueError):
        return 0


def _block_rows(arrays: Sequence[object], want: int = 256) -> int:
    """Row-block height: a multiple of every input's chunk height (each chunk is then decoded once)."""
    heights = [h for h in (_chunk_rows(a) for a in arrays) if h > 0]
    step = math.lcm(*heights) if heights else 1
    if step > 2048:
        step = max(heights)
    return step * max(1, -(-want // step))


def _shift_score(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    if a.dtype not in (np.uint8, np.uint16) or b.dtype not in (np.uint8, np.uint16):
        mask = (a > 0) & (b > 0)
        return pearson(a[mask], b[mask]), int(mask.sum())

    # Bound each offset's work even for very wide layers. A 16-bit square fits in uint32.
    product = np.uint32 if a.dtype == np.uint16 or b.dtype == np.uint16 else np.uint16
    n = sa = sb = saa = sbb = sab = equal = 0
    for x, y in np.nditer([a, b], flags=["external_loop", "buffered", "zerosize_ok"],
                          op_flags=["readonly", "no_broadcast"], buffersize=_PIXEL_BLOCK):
        mask = (x > 0) & (y > 0)
        if not mask.all():
            x, y = x[mask], y[mask]
        n += x.size
        sa += int(x.sum())
        sb += int(y.sum())
        saa += int(np.multiply(x, x, dtype=product).sum(dtype=np.int64))
        sbb += int(np.multiply(y, y, dtype=product).sum(dtype=np.int64))
        sab += int(np.multiply(x, y, dtype=product).sum(dtype=np.int64))
        equal += int(np.count_nonzero(x == y))
    return pearson_from_sums(n, sa, sb, saa, sbb, sab, equal), n


def _render_integer(value: int, name: str) -> int:
    # Avoid truncating fractions or overflowing when doubling a narrow NumPy radius.
    try:
        if not isinstance(value, (bool, np.bool_)):
            return index(value)
    except TypeError:
        pass
    raise ValueError(f"{name} must be an integer")


def _check_shift_radius(s: int, h: int, w: int) -> None:
    if s <= 0 or h <= 2 * s or w <= 2 * s:
        raise ValueError(f"max_shift {s} does not fit a {h} x {w} layer")


def shift_search(a: np.ndarray, b: np.ndarray, max_shift: int) -> dict:
    """Pearson r of ``a[y, x]`` against ``b[y + dy, x + dx]`` for every ``|dy|, |dx| <= max_shift``, over the interior
    pixels where both are non-zero. Break correlation ties by more shared pixels, then smaller displacement."""
    s = _render_integer(max_shift, "max_shift")
    h, w = a.shape
    _check_shift_radius(s, h, w)
    core_a = a[s:h - s, s:w - s]
    grid = []
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            core_b = b[s + dy:h - s + dy, s + dx:w - s + dx]
            r, n = _shift_score(core_a, core_b)
            grid.append(dict(dy=dy, dx=dx, pearson_r=r, n_px=n))
    finite = [g for g in grid if g["pearson_r"] == g["pearson_r"]]
    best = max(finite, key=lambda g: (g["pearson_r"], g["n_px"], -(g["dy"] ** 2 + g["dx"] ** 2)), default=None)
    zero = next(g for g in grid if g["dy"] == 0 and g["dx"] == 0)
    return dict(max_shift=s, best=best, at_zero=zero, grid=grid)


def _check_render_report(report: Path, surface: iox.SurfaceVolume) -> None:
    root = surface.path
    check_report_inputs(report, root)
    if surface.kind == "tiff":
        return

    if surface.kind == "tiffdir":
        files = surface.layers.files
        # These markers take precedence over TIFFs when opening the surface.
        check_report_inputs(report, root / "layers.zarr", root / ".zgroup", root / ".zarray",
                            root / "zarr.json", files[0])
        # The first layer covers the shared directory, including a layers/ symlink.
        # Only a link can lead from another numbered TIFF to a .json or .md file.
        json_report = report.suffix.casefold() == ".json"
        for layer in files[1:]:
            if not json_report or layer.is_symlink():
                check_report_inputs(report, layer)
        # A new numbered TIFF also changes the stack. At the top level it can
        # even hide an entire nested layers/ directory on the next open.
        if iox.LAYER_FILE.match(report.name) and report.parent.is_dir():
            if report.parent.samefile(root) or report.parent.samefile(files[0].parent):
                raise ValueError(f"comparison report would add a TIFF layer: {report}")
        if files[0].parent != root:
            check_report_inputs(report, root / "surface.json")
        return

    # A Zarr store may contain missing (fill) chunks. Do not publish into it
    # or walk every chunk to decide which names are in use.
    store = root
    parents = (report.parent.resolve() / report.name).parents
    if surface.kind == "contract":
        store = root / "layers.zarr"
        mesh = root / "mesh.tifxyz"
        check_report_inputs(report, root / "surface.json", store, mesh)
        if mesh.is_dir():
            if any(parent.is_dir() and parent.samefile(mesh) for parent in parents):
                raise ValueError(f"comparison report would write inside the input mesh: {report}")
            # A coordinate or metadata file may link to a report destination outside the mesh.
            for name in ("x.tif", "y.tif", "z.tif", "meta.json", "mask.tif"):
                if (mesh / name).is_symlink():
                    check_report_inputs(report, mesh / name)
    if any(parent.is_dir() and parent.samefile(store) for parent in parents):
        raise ValueError(f"comparison report would write inside a Zarr input: {report}")


def _accumulate_render_block(a: np.ndarray, b: np.ndarray, pairs: list, valid: dict) -> None:
    # SurfaceVolume.read returns contiguous blocks. Slice views across each layer
    # so masks and products stay bounded even when one row exceeds _PIXEL_BLOCK.
    flat_a = a.reshape(a.shape[0], -1)
    flat_b = b.reshape(b.shape[0], -1)
    for start in range(0, flat_a.shape[1], _PIXEL_BLOCK):
        left = flat_a[:, start:start + _PIXEL_BLOCK]
        right = flat_b[:, start:start + _PIXEL_BLOCK]
        any_a, any_b = left.any(0), right.any(0)
        for key, x, y in (("any", any_a, any_b), ("all", left.all(0), right.all(0))):
            v = valid[key]
            v["both"] += int((x & y).sum())
            v["only_a"] += int((x & ~y).sum())
            v["only_b"] += int((~x & y).sum())
            v["neither"] += int((~x & ~y).sum())
        both = any_a & any_b                                    # pixels on the mesh in both renders
        dense = both.all()
        for ia, ib, s in pairs:
            ma, mb = left[ia] > 0, right[ib] > 0
            s["agree"] += int((ma == mb).sum())
            s["inter"] += int((ma & mb).sum())
            s["union"] += int((ma | mb).sum())
            if dense:
                _accumulate_pixels(s, left[ia], right[ib])
            else:
                _accumulate_pixels(s, left[ia][both], right[ib][both])


def compare_renders(path_a: str | Path, path_b: str | Path, names: Sequence[str] = ("a", "b"),
                    block_rows: Optional[int] = None, max_shift: int = 0, shift_depth: int = 1,
                    *, report_path: Optional[Path] = None) -> dict:
    """Layer-by-layer comparison of two uint8 surface volumes of one mesh (any input ``inksweep run`` accepts).

    Layers are matched by depth label ``d = i - L // 2`` (a 66-layer and a 28-layer render of one mesh line up) over the
    common top-left ``H x W``. For each depth, over the pixels where both renders have CT data in some layer: Pearson r
    (from exact integer sums), the largest and the mean absolute difference in grey levels, the share of equal values
    and of values at most one grey level apart; over every pixel, the agreement of the two layers' valid masks
    (value > 0) and their intersection over union. The renders' valid masks (data in any layer; data in every layer,
    the recipe's valid rule) are compared too. With ``max_shift`` the layer at ``shift_depth`` is also correlated at
    every row and column offset up to ``max_shift`` pixels, which exposes a pixel-centre convention difference.
    """
    rows = _render_integer(block_rows, "block_rows") if block_rows is not None else 0
    max_shift = _render_integer(max_shift, "max_shift")
    if max_shift > 0:
        shift_depth = _render_integer(shift_depth, "shift_depth")
    if rows < 0:
        raise ValueError("block_rows must be nonnegative (0 selects the default)")
    if max_shift < 0:
        raise ValueError("max_shift must be nonnegative (0 disables shift search)")
    name_a, name_b = (list(names) + ["a", "b"])[:2]
    sa, sb = iox.open_surface(path_a), iox.open_surface(path_b)
    if report_path is not None:
        _check_render_report(report_path, sa)
        _check_render_report(report_path, sb)
    la, lb = sa.n_layers, sb.n_layers
    index_a = {i - la // 2: i for i in range(la)}
    index_b = {j - lb // 2: j for j in range(lb)}
    depths = sorted(set(index_a) & set(index_b))
    if not depths:
        raise ValueError("the two renders share no depth label")
    h, w = min(sa.height, sb.height), min(sa.width, sb.width)
    keep = max_shift > 0
    if keep:
        if shift_depth not in depths:
            raise ValueError(f"shift_depth {shift_depth} outside shared depth range {depths[0]}..{depths[-1]}")
        _check_shift_radius(max_shift, h, w)
    rows = rows or _block_rows([sa.layers, sb.layers])
    keys = _PIXEL_KEYS + ("agree", "inter", "union")
    acc = {d: dict.fromkeys(keys, 0) for d in depths}
    pairs = [(index_a[d], index_b[d], acc[d]) for d in depths]
    valid = {k: dict(both=0, only_a=0, only_b=0, neither=0) for k in ("any", "all")}
    keep_a = np.zeros((h, w), np.uint8) if keep else None
    keep_b = np.zeros((h, w), np.uint8) if keep else None
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        A = sa.read(rows=(r0, r1), cols=(0, w))                 # (La, rows, w) uint8
        B = sb.read(rows=(r0, r1), cols=(0, w))
        _accumulate_render_block(A, B, pairs, valid)
        if keep:
            keep_a[r0:r1] = A[index_a[shift_depth]]
            keep_b[r0:r1] = B[index_b[shift_depth]]
        del A, B  # Drop both blocks before decoding the next pair.
    total = h * w
    layers = []
    for d in depths:
        s = acc[d]
        n = s["n"]
        layers.append(dict(
            depth=d, layer_a=index_a[d], layer_b=index_b[d], n_px=n,
            pearson_r=_pixel_pearson(s),
            max_abs_diff=s["max"] if n else None, mean_abs_diff=s["sum_abs"] / n if n else None,
            frac_equal=s["equal"] / n if n else None, frac_within_1=s["within1"] / n if n else None,
            valid_agreement=s["agree"] / total if total else None,
            valid_iou=s["inter"] / s["union"] if s["union"] else None))
    for v in valid.values():
        v["agreement"] = (v["both"] + v["neither"]) / total if total else None
    measured = [L for L in layers if L["n_px"] and L["pearson_r"] == L["pearson_r"]]
    voxels = sum(acc[d]["n"] for d in depths)
    worst = min(measured, key=lambda L: L["pearson_r"]) if measured else None
    summary = dict(
        depths=[depths[0], depths[-1]], voxels=voxels,
        min_r=worst["pearson_r"] if worst else None, min_r_depth=worst["depth"] if worst else None,
        max_abs_diff=max((L["max_abs_diff"] for L in measured), default=None),
        mean_abs_diff=sum(acc[d]["sum_abs"] for d in depths) / voxels if voxels else None,
        frac_equal=sum(acc[d]["equal"] for d in depths) / voxels if voxels else None,
        frac_within_1=sum(acc[d]["within1"] for d in depths) / voxels if voxels else None,
        min_valid_agreement=min((L["valid_agreement"] for L in layers if L["valid_agreement"] is not None),
                                default=None))
    summary["d+1"] = next((L for L in layers if L["depth"] == 1), None)
    report = dict(
        a=dict(name=name_a, path=str(path_a), kind=sa.kind, shape=list(sa.shape), chunk_rows=_chunk_rows(sa.layers)),
        b=dict(name=name_b, path=str(path_b), kind=sb.kind, shape=list(sb.shape), chunk_rows=_chunk_rows(sb.layers)),
        compared_hw=[h, w], block_rows=rows, depth_rule="layer i is depth d = i - L // 2",
        note=None if la % 2 == lb % 2 else "layer counts of different parity: matched layers sit half a voxel apart",
        valid=valid, layers=layers, summary=summary)
    if keep:
        report["shift_search"] = dict(depth=shift_depth, **shift_search(keep_a, keep_b, max_shift))
    return report


def _fmt(v: object, spec: str) -> str:
    return "-" if v is None or (isinstance(v, float) and v != v) else format(v, spec)


def render_table(report: dict) -> str:
    """The printed form of :func:`compare_renders`: header, valid masks, one row per depth, summary."""
    a, b, s = report["a"], report["b"], report["summary"]
    lines = [f"A = {a['name']}: {a['path']} {a['shape']}; B = {b['name']}: {b['path']} {b['shape']}; compared "
             f"{report['compared_hw'][0]} x {report['compared_hw'][1]} px at depths {s['depths'][0]:+d}..{s['depths'][1]:+d}"]
    if report.get("note"):
        lines.append(f"note: {report['note']}")
    for key, what in (("any", "data in any layer"), ("all", "data in every layer (the recipe's valid rule)")):
        v = report["valid"][key]
        lines.append(f"valid pixels ({what}): both {v['both']}, only {a['name']} {v['only_a']}, only {b['name']} "
                     f"{v['only_b']}; agreement {_fmt(v['agreement'], '.6f')}")
    lines += ["", f"| d | layer {a['name']} | layer {b['name']} | r | max abs diff | mean abs diff | equal | within 1 | "
                  "valid agreement |", "|---|---|---|---|---|---|---|---|---|"]
    for L in report["layers"]:
        mark = " *" if L["depth"] == 1 else ""
        lines.append(f"| {L['depth']:+d}{mark} | {L['layer_a']} | {L['layer_b']} | {_fmt(L['pearson_r'], '.6f')} | "
                     f"{_fmt(L['max_abs_diff'], 'd')} | {_fmt(L['mean_abs_diff'], '.4f')} | "
                     f"{_fmt(L['frac_equal'], '.4f')} | {_fmt(L['frac_within_1'], '.4f')} | "
                     f"{_fmt(L['valid_agreement'], '.6f')} |")
    lines.append("")
    pct = (lambda v: "-" if v is None else f"{100 * v:.2f} %")
    lines.append(f"summary: min r {_fmt(s['min_r'], '.6f')} (d {_fmt(s['min_r_depth'], '+d')}), max |diff| "
                 f"{_fmt(s['max_abs_diff'], 'd')} grey levels, mean |diff| {_fmt(s['mean_abs_diff'], '.4f')}, "
                 f"{pct(s['frac_equal'])} of {s['voxels']} voxels equal, {pct(s['frac_within_1'])} within one grey "
                 f"level, min valid agreement {_fmt(s['min_valid_agreement'], '.6f')}")
    d1 = s.get("d+1")
    if d1 and d1["n_px"]:
        lines.append(f"d = +1 (* above, the image's layer): r {_fmt(d1['pearson_r'], '.6f')}, max |diff| "
                     f"{_fmt(d1['max_abs_diff'], 'd')}, {pct(d1['frac_equal'])} equal, {pct(d1['frac_within_1'])} "
                     f"within one grey level, valid agreement {_fmt(d1['valid_agreement'], '.6f')}")
    sh = report.get("shift_search")
    if sh and sh.get("best"):
        best, zero = sh["best"], sh["at_zero"]
        lines.append(f"shift search at d = {sh['depth']:+d} (offsets up to {sh['max_shift']} px): B matches A best at "
                     f"(dy, dx) = ({best['dy']:+d}, {best['dx']:+d}), r {_fmt(best['pearson_r'], '.6f')}; at (0, 0) r "
                     f"{_fmt(zero['pearson_r'], '.6f')}")
    return "\n".join(lines)


def save_render_report(report: dict, path: str | Path) -> None:
    _save_report(report, Path(path), render_table(report))
