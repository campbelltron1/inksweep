import json
import math
import os

import numpy as np
import pytest
import tifffile

from inksweep import cli, compare
from inksweep.tiling import depth_tag


@pytest.mark.parametrize("depths", [(0, 1, 2), (2, 1, 0), (0,)])
def test_shape_mismatch_fails_without_skewing_measured_statistics(tmp_path, depths):
    raw = tmp_path / "ink" / "studio" / "raw" / "reading"
    raw.mkdir(parents=True)
    ref = tmp_path / "reference"
    ref.mkdir()
    image = np.array([[0, 64], [128, 255]], dtype=np.uint8)
    for d in (0, 1):
        tifffile.imwrite(raw / f"{depth_tag(d)}.tif", image.astype(np.float32) / 255)
        name = compare.reference_name("sample", "studio", "reverse", d)
        tifffile.imwrite(ref / name, image[:1] if d == 0 else image)

    report = compare.compare(tmp_path, ref, "sample", ["studio"], depths, orientations=["reverse"])
    summary = report["summary"]
    assert not summary["all_passed"]
    assert "shape" in next(row for row in report["maps"] if row["depth"] == 0)["note"]
    if depths == (0,):
        assert summary["compared"] == 1
        for key in ("worst_r", "worst_max_abs_diff", "mean_frac_equal"):
            assert math.isnan(summary[key])
    else:
        assert (summary["maps"], summary["compared"], summary["missing"], summary["passed"]) == (3, 2, 1, 1)
        assert summary["worst_r"] == pytest.approx(1)
        assert summary["worst_max_abs_diff"] == 0
        assert summary["mean_frac_equal"] == 1


@pytest.mark.parametrize("reader", ["studio", "hecate"])
def test_corrupt_map_keeps_other_results(tmp_path, capsys, reader):
    raw = tmp_path / "ink" / reader / "raw" / "reading"
    raw.mkdir(parents=True)
    ref = tmp_path / "reference"
    for d in (0, 1):
        tifffile.imwrite(raw / f"{depth_tag(d)}.tif", np.eye(5, dtype=np.float32))
    compare.export_reference(tmp_path, ref, "sample", [reader], [0, 1], ["reverse"])
    bad = ref / compare.reference_name("sample", reader, "reverse", 0)
    bad.write_bytes(b"incomplete download")

    assert cli.main(["compare", str(tmp_path), str(ref), "--name", "sample", "--readers", reader,
                     "--depths=0,1", "--orientations", "reverse"]) == 1
    report = json.loads((tmp_path / "compare.json").read_text())
    failed, passed = report["maps"]
    assert not failed["passed"] and failed["max_abs_diff"] is None and passed["passed"]
    summary = report["summary"]
    assert not summary["all_passed"] and summary["missing"] == 0 and summary["passed"] == 1
    assert summary["worst_r"] == summary["mean_frac_equal"] == 1
    assert summary["worst_max_abs_diff"] == 0
    for text in (failed["note"], capsys.readouterr().out, (tmp_path / "compare.md").read_text()):
        assert bad.name in text


def test_corrupt_map_truncated_strip_is_not_measured(tmp_path):
    raw = tmp_path / "ink/studio/raw/reading/d+00.tif"
    raw.parent.mkdir(parents=True)
    ref = tmp_path / compare.reference_name("sample", "studio", "reverse", 0)
    # Padding a short strip with zeros could make these two maps look identical.
    tifffile.imwrite(raw, np.zeros((32, 32), np.float32))
    tifffile.imwrite(ref, np.zeros((32, 32), np.uint8), compression="lzw")
    ref.write_bytes(ref.read_bytes()[:-8])
    args = tmp_path, tmp_path, "sample", ["studio"], [0], ["reverse"]
    report = compare.compare(*args)
    assert not report["summary"]["all_passed"]
    assert math.isnan(report["summary"]["worst_r"])
    assert ref.name in report["maps"][0]["note"]


def test_negative_block_rows_rejected_before_open_or_report(tmp_path):
    report = tmp_path / "report.json"
    with pytest.raises(ValueError, match="block_rows must be nonnegative"):
        cli.main(["compare-render", "a.tif", "b.tif", "--block-rows", "-1", "--report", str(report)])
    assert not report.exists()
    assert not report.with_suffix(".md").exists()


@pytest.mark.parametrize("rows", [0, 19, 256])
def test_render_differences_are_signed_and_products_have_wide_sums(tmp_path, rows):
    # The first layer keeps all pixels valid. The second has both signs of
    # difference and a sum of products larger than 2**32 in a single block.
    a = np.full((2, 256, 1024), 255, dtype=np.uint8)
    b = a.copy()
    a[1, ::4] = 0
    b[1, 1::4] = 0
    pa, pb = tmp_path / "a.tif", tmp_path / "b.tif"
    tifffile.imwrite(pa, a, photometric="minisblack")
    tifffile.imwrite(pb, b, photometric="minisblack")
    report = compare.compare_renders(pa, pb, block_rows=rows)
    assert report["summary"]["voxels"] == a.size
    layer = report["layers"][1]
    assert layer["pearson_r"] == pytest.approx(-1 / 3)
    assert layer["max_abs_diff"] == 255
    assert layer["mean_abs_diff"] == 127.5
    assert layer["frac_equal"] == 0.5


@pytest.mark.parametrize("a, b, expected", [(0, 255, 0), (42, 43, 0), (42, 42, 1)])
def test_constant_map_comparison(a, b, expected):
    ours = np.full((4, 5), a, dtype=np.uint8)
    ref = np.full_like(ours, b)
    # Fast mode relies on correlation alone. Exact mode allows a one-level difference.
    for r_min, limit in [(0.999, 1.0), (0.9999, 1 / 255)]:
        row = compare.compare_map(ours, ref, r_min, limit)
        assert row["pearson_r"] == expected
        assert row["passed"] == (a == b)


def test_empty_mask_has_no_comparable_pixels():
    a = np.arange(6, dtype=np.uint8).reshape(2, 3)
    row = compare.compare_map(a, a, 0.999, 1.0, mask=np.zeros_like(a, dtype=bool))
    assert not row["passed"]
    assert math.isnan(row["pearson_r"]) and math.isnan(row["max_abs_diff"])


@pytest.mark.parametrize("pattern", ["flat", "stripes", "ramp"])
def test_shift_ties_prefer_zero_for_identical_layers(pattern):
    col = np.arange(1, 43, dtype=np.uint8)
    row = {"flat": np.full_like(col, 42), "stripes": 1 + col % 2, "ramp": col}[pattern]
    layer = np.tile(row, (40, 1))
    report = compare.shift_search(layer, layer, 2)
    assert sum(p["pearson_r"] == 1 for p in report["grid"]) > 1
    assert report["best"] == report["at_zero"]


@pytest.mark.parametrize("kind", ["dense", "sparse", "empty", "float"])
def test_shift_grid_uses_only_common_pixels(kind):
    a = np.random.default_rng(5).integers(1, 256, (519, 277), dtype=np.uint8)
    if kind == "sparse":
        a[::3] = 0
        a[128:399] = 0
    elif kind == "empty":
        a.fill(0)
    elif kind == "float":
        a = a.astype(np.float32) / 255
    b = np.roll(a, (1, -1), axis=(0, 1))
    report = compare.shift_search(a, b, 1)
    if kind == "empty":
        assert report["best"] is None
    else:
        assert (report["best"]["dy"], report["best"]["dx"]) == (1, -1)
    for item in report["grid"]:
        y, x = 1 + item["dy"], 1 + item["dx"]
        left = a[1:-1, 1:-1]
        right = b[y:y + left.shape[0], x:x + left.shape[1]]
        both = (left > 0) & (right > 0)
        assert item["n_px"] == both.sum()
        expected = compare.pearson(left[both], right[both])
        assert item["pearson_r"] == pytest.approx(expected, rel=0, abs=1e-12, nan_ok=True)


@pytest.mark.parametrize("left,right", [(np.uint16, np.uint16), (np.uint8, np.uint16), (np.uint16, np.uint8),
                                         (np.uint8, np.uint8)])
def test_shift_score_bounds_unsigned_blocks(monkeypatch, left, right):
    rng = np.random.default_rng(42)
    a = rng.integers(0, np.iinfo(left).max, (25, 37), dtype=left)[:, ::-1]
    b = rng.integers(0, np.iinfo(right).max, a.shape, dtype=right)
    a[::4] = 0
    b[:, ::3] = 0
    a[1, 1], b[1, 1] = np.iinfo(left).max, np.iinfo(right).max
    mask = (a > 0) & (b > 0)
    expected = compare.pearson(a[mask], b[mask])
    sizes = []
    multiply = np.multiply

    def record(x, y, **kwargs):
        sizes.append(x.size)
        return multiply(x, y, **kwargs)

    monkeypatch.setattr(compare, "_PIXEL_BLOCK", 31)
    monkeypatch.setattr(np, "multiply", record)
    score, count = compare._shift_score(a, b)
    assert sizes and max(sizes) <= 31
    assert count == mask.sum()
    assert score == pytest.approx(expected, abs=1e-12, rel=0)


def test_shift_ties_prefer_more_shared_pixels_before_distance():
    a = np.zeros((7, 8), np.uint8)
    a[3, 2:5] = 120
    report = compare.shift_search(a, np.roll(a, 1, axis=1), 1)
    assert report["at_zero"]["pearson_r"] == report["best"]["pearson_r"] == 1
    assert report["at_zero"]["n_px"] == 2
    assert report["best"] == dict(dy=0, dx=1, n_px=3, pearson_r=1)


@pytest.mark.parametrize("radius, depth, error", [
    (-1, 0, "max_shift must be nonnegative"),
    (1, 2, "shift_depth 2"),
    (1, -3, "shift_depth -3"),
    (3, 0, "max_shift 3 does not fit a 9 x 6 layer"),
])
def test_invalid_shift_fails_before_layer_reads_or_report(tmp_path, monkeypatch, radius, depth, error):
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    if radius >= 0:  # A negative radius can be rejected before even opening the files.
        tifffile.imwrite(a, np.ones((7, 9, 12), np.uint8), photometric="minisblack")
        tifffile.imwrite(b, np.ones((4, 10, 6), np.uint8), photometric="minisblack")
    monkeypatch.setattr(compare.iox.SurfaceVolume, "read", lambda *args, **kw: pytest.fail("read a layer"))
    report = tmp_path / "report.json"
    with pytest.raises(ValueError, match=error):
        cli.main(["compare-render", str(a), str(b), "--max-shift", str(radius),
                  "--shift-depth", str(depth), "--report", str(report)])
    assert not report.exists()
    assert not report.with_suffix(".md").exists()


@pytest.mark.parametrize("options", [
    {"block_rows": -0.5}, {"block_rows": 7.99}, {"block_rows": True},
    {"max_shift": 2.75}, {"max_shift": np.nan}, {"max_shift": np.bool_(True)},
    {"shift_depth": 1.0, "max_shift": 1}, {"shift_depth": False, "max_shift": 1},
])
def test_render_integer_options_checked_before_open(monkeypatch, options):
    monkeypatch.setattr(compare.iox, "open_surface", lambda *args: pytest.fail("opened a surface"))
    with pytest.raises(ValueError, match=next(iter(options)) + " must be an integer"):
        compare.compare_renders("a", "b", **options)


def test_shift_search_rejects_fractional_radius():
    layer = np.ones((9, 9), np.uint8)
    with pytest.raises(ValueError, match="max_shift must be an integer"):
        compare.shift_search(layer, layer, 1.75)


def test_render_integer_options_accept_numpy_and_check_radius_before_reads(tmp_path, monkeypatch):
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, np.ones((4, 9, 9), np.uint8), photometric="minisblack")
    report = compare.compare_renders(path, path, block_rows=np.uint8(2), max_shift=np.int8(1),
                                     shift_depth=np.int8(-2))
    assert report == compare.compare_renders(path, path, block_rows=2, max_shift=1, shift_depth=-2)
    json.dumps(report)
    # Doubling this radius in uint8 would wrap to 2.
    monkeypatch.setattr(compare.iox.SurfaceVolume, "read", lambda *args, **kw: pytest.fail("read a layer"))
    with pytest.raises(ValueError, match="max_shift 129 does not fit"):
        compare.compare_renders(path, path, max_shift=np.uint8(129))


def test_shift_disabled_or_at_shared_boundary(tmp_path):
    path = tmp_path / "a.tif"
    tifffile.imwrite(path, np.ones((4, 5, 6), np.uint8), photometric="minisblack")
    assert "shift_search" not in compare.compare_renders(path, path, max_shift=0, shift_depth=2)
    report = compare.compare_renders(path, path, max_shift=2, shift_depth=-2)
    assert report["shift_search"]["depth"] == -2
    assert len(report["shift_search"]["grid"]) == 25


@pytest.mark.parametrize("reader", ["dnative", "hecate"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1j, complex(0, np.nan)])
def test_invalid_raw_values_cannot_match_or_replace_reference(tmp_path, reader, bad):
    # Clipping and casting can turn an invalid prediction into the expected 0 or 255.
    raw = tmp_path / "ink" / reader / "raw" / "reading" / "d+00.tif"
    raw.parent.mkdir(parents=True)
    ref = tmp_path / "reference"
    m = np.linspace(0, 1, 20, dtype=np.float32).reshape(4, 5)
    args = (tmp_path, ref, "sample", [reader], [0], ["reverse"])
    tifffile.imwrite(raw, m)
    assert compare.export_reference(*args) == 1
    assert compare.compare(*args)["summary"]["all_passed"]
    error = "non-finite"
    if isinstance(bad, complex):
        # Discarding the imaginary part would leave a perfect match.
        m = m.astype(np.complex64)
        error = "real"
    m.flat[-1 if bad == np.inf else 0] = bad
    tifffile.imwrite(raw, m)
    with pytest.raises(ValueError, match=error):
        compare.compare(*args)
    target = ref / compare.reference_name("sample", reader, "reverse", 0)
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match=error):
        compare.export_reference(*args)
    assert target.read_bytes() == b"existing"


@pytest.mark.parametrize("reading", ["reverse", "forward"])
@pytest.mark.parametrize("selection", ["both", "reading", "forward,reverse"])
def test_reference_cli_uses_the_requested_sides(tmp_path, reading, selection):
    ref = tmp_path / "ref"
    for side, value in [("reading", 1), ("blind", 0)]:
        raw = tmp_path / "ink" / "dnative" / "raw" / side
        raw.mkdir(parents=True)
        tifffile.imwrite(raw / "d+00.tif", np.full((3, 4), value, np.float32))
    args = [str(tmp_path), str(ref), "--name", "sample", "--readers", "dnative", "--depths", "0",
            "--reading", reading, "--orientations", selection]
    assert cli.main(["export-reference", *args]) == 0
    expected = [reading] if selection == "reading" else ["forward", "reverse"]
    assert len(list(ref.iterdir())) == len(expected)
    for orientation in expected:
        path = ref / compare.reference_name("sample", "dnative", orientation, 0)
        assert np.all(tifffile.imread(path) == (255 if orientation == reading else 0))
    assert cli.main(["compare", *args]) == 0
    report = compare.load_json(tmp_path / "compare.json")
    assert sorted(row["orientation"] for row in report["maps"]) == expected


@pytest.mark.parametrize("readers, depths, orientations", [
    ("dnative,hecate", "0", "reading"),
    ("dnative", "0..1,0", "reverse"),
    ("dnative", "0", "both"),
])
def test_export_cli_reports_partial_selection(tmp_path, capsys, readers, depths, orientations):
    raw = tmp_path / "ink/dnative/raw/reading"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / "d+00.tif", np.ones((3, 4), np.float32))
    ref = tmp_path / "ref"
    args = ["export-reference", str(tmp_path), str(ref), "--name", "sample", "--readers", readers,
            "--depths", depths, "--orientations", orientations]
    assert cli.main(args) == 1
    assert "1 of 2 requested maps" in capsys.readouterr().err
    assert list(ref.iterdir()) == [ref / compare.reference_name("sample", "dnative", "reverse", 0)]


def test_export_cli_counts_unique_depths(tmp_path, capsys):
    raw = tmp_path / "ink/dnative/raw/reading"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / "d+00.tif", np.ones((3, 4), np.float32))
    ref = tmp_path / "ref"
    args = ["export-reference", str(tmp_path), str(ref), "--name", "sample", "--readers", "dnative",
            "--orientations", "reading", "--depths"]
    assert cli.main([*args, "0,0"]) == 0
    assert capsys.readouterr().out == f"1 maps written to {ref}\n"
    assert cli.main([*args, ""]) == 1


@pytest.mark.parametrize("command", ["compare", "export-reference"])
@pytest.mark.parametrize("option, value", [
    ("--reading", "foward"), ("--orientations", "forward,foward"), ("--orientations", "reverse,reverse"),
])
def test_invalid_reference_sides_fail_at_parse_time(command, option, value):
    with pytest.raises(SystemExit) as ex:
        cli.build_parser().parse_args([command, "run", "ref", "--name", "sample", option, value])
    assert ex.value.code == 2


@pytest.mark.parametrize("readers", [
    ["dnative", "dnative"], ["ink9_s42", "hybrid_3d2d-seed42"], ["hybrid_3d2d-seed43", "ink9_s43"],
])
@pytest.mark.parametrize("command", ["compare", "export-reference"])
def test_reference_reader_collisions_fail_before_writes(tmp_path, readers, command):
    ref = tmp_path / "ref"
    ref.mkdir()
    target = ref / compare.reference_name("sample", readers[0], "reverse", 0)
    tifffile.imwrite(target, np.ones((3, 4), np.uint8))
    original = target.read_bytes()
    for reader in readers:
        raw = tmp_path / "ink" / reader / "raw" / "reading"
        raw.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(raw / "d+00.tif", np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match="reference key"):
        cli.main([command, str(tmp_path), str(ref), "--name", "sample", "--readers", ",".join(readers),
                  "--depths", "0", "--orientations", "reading"])
    assert target.read_bytes() == original
    assert not (tmp_path / "compare.json").exists()
    assert not (tmp_path / "compare.md").exists()


def test_distinct_reference_keys_keep_plugin_names_and_order(tmp_path):
    readers = ["studio-v2", "ink9_s43", "hybrid_3d2d-seed42"]
    for i, reader in enumerate(readers):
        raw = tmp_path / "ink" / reader / "raw" / "reading"
        raw.mkdir(parents=True)
        tifffile.imwrite(raw / "d+00.tif", np.full((3, 4), i / 2, np.float32))
    args = (tmp_path, tmp_path / "ref", "sample", readers, [0], ["reverse"])
    assert compare.export_reference(*args) == 3
    report = compare.compare(*args)
    assert report["summary"]["all_passed"]
    assert [row["reader"] for row in report["maps"]] == readers
    assert len({row["reference"] for row in report["maps"]}) == 3


@pytest.mark.parametrize("kind", ["fractional", "wrapped", "nonfinite", "colour"])
def test_reference_must_represent_grey_levels_losslessly(tmp_path, kind):
    import cv2

    reader = "hecate" if kind == "colour" else "dnative"
    raw = tmp_path / "ink" / reader / "raw" / "reading"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / "d+00.tif", np.zeros((3, 4), np.float32))
    ref = tmp_path / compare.reference_name("sample", reader, "reverse", 0)
    if kind == "colour":
        image = np.zeros((3, 4, 3), np.uint8)
        image[..., 2] = 255  # Reading only OpenCV's blue channel gives an exact match.
        assert cv2.imwrite(str(ref), image)
    else:
        value = {"fractional": 0.75, "wrapped": 2**32, "nonfinite": np.nan}[kind]
        tifffile.imwrite(ref, np.full((3, 4), value))
    with pytest.raises(ValueError, match="8-bit grey"):
        compare.compare(tmp_path, tmp_path, "sample", [reader], [0], ["reverse"])


def test_equivalent_reference_encodings(tmp_path):
    import cv2

    grey = np.arange(256, dtype=np.uint8).reshape(16, 16)
    for dtype in (np.uint8, np.uint16, np.float32):
        tifffile.imwrite(tmp_path / "ref.tif", grey.astype(dtype))
        np.testing.assert_array_equal(compare.read_reference(tmp_path / "ref.tif"), grey)
    assert cv2.imwrite(str(tmp_path / "ref.png"), np.repeat(grey[..., None], 3, axis=2))
    np.testing.assert_array_equal(compare.read_reference(tmp_path / "ref.png"), grey)


@pytest.mark.parametrize("level", [1, 255])
def test_integer_map_mask_selects_pixels_instead_of_rows(level):
    ours = np.arange(30, dtype=np.uint8).reshape(5, 6)
    ref = ours.copy()
    ref[3, 1:4] = 255 - ref[3, 1:4]
    mask = np.zeros_like(ours)
    mask[3, 1:4] = level
    row = compare.compare_map(ours, ref, 0.999, 1.0, mask)
    assert row == compare.compare_map(ours, ref, 0.999, 1.0, mask.astype(bool))
    assert not row["passed"]
    assert row["frac_equal"] == 0
    assert not compare.compare_map(ours, ref, 0.999, 1.0, np.zeros_like(mask))["passed"]


def test_map_mask_must_cover_the_same_pixels():
    a = np.ones((3, 4), np.uint8)
    with pytest.raises(ValueError, match="mask shape"):
        compare.compare_map(a, a, 0.999, 1.0, mask=np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="boolean or integer"):
        compare.compare_map(a, a, 0.999, 1.0, mask=np.full(a.shape, np.nan))


@pytest.mark.parametrize("value", [0.5, 2**32, -(2**31), np.nan, np.inf])
@pytest.mark.parametrize("reverse", [False, True])
def test_compare_map_rejects_lossy_levels(value, reverse):
    # Integer truncation or wraparound can make different maps pass at zero tolerance.
    black = np.zeros((2, 3), dtype=np.uint8)
    invalid = np.full(black.shape, value)
    pair = (invalid, black) if reverse else (black, invalid)
    with pytest.raises(ValueError, match="8-bit grey"):
        compare.compare_map(*pair, 0.9999, 0)


def test_compare_map_validates_only_selected_levels():
    a = np.array([0, 32, 255, 8], dtype=np.uint16)
    b = np.array([0, 32, 255, np.nan])
    mask = np.array([255, 255, 255, 0], dtype=np.uint8)
    assert compare.compare_map(a, b, 0.9999, 0, mask)["passed"]
    mask[-1] = 255
    with pytest.raises(ValueError, match="8-bit grey"):
        compare.compare_map(a, b, 0.9999, 0, mask)


@pytest.mark.parametrize("selection", ["all", "sparse", "dense"])
def test_map_blocks_match_wide_reference(selection):
    # More than one block, a sum of squares above 2**32, and zero-valued pixels
    # with both signs of difference. The two views have different strides.
    a = np.full((257, 1025), 255, dtype=np.uint8)[:, ::-1]
    b = np.full(a.shape[::-1], 255, dtype=np.uint8).T
    a[::7, ::3] = 0
    b[1::5, ::4] = 0
    b[-1, -1] = 254
    mask = None
    if selection != "all":
        mask = np.full(a.shape, 255 if selection == "dense" else 0, dtype=np.uint8)
        mask[0, 0] = mask[1, 0] = mask[-1, -1] = 255
    x, y = (a, b) if mask is None else (a[mask != 0], b[mask != 0])
    diff = np.abs(x.astype(np.int32) - y.astype(np.int32))
    expected = compare.pearson(x, y)
    for dtype in (np.uint8, np.int32):
        left, right = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
        row = compare.compare_map(left, right, 0.9999, 1 / 255, mask)
        assert row["pearson_r"] == pytest.approx(expected, abs=1e-14)
        assert row["max_abs_diff"] == diff.max() / 255
        assert row["mean_abs_diff"] == diff.mean() / 255
        assert row["frac_equal"] == (diff == 0).mean()
        assert row["frac_off_by_more_than_one"] == (diff > 1).mean()
        assert row["passed"] == (expected >= 0.9999 and diff.max() <= 1)


def test_quantised_map_comparison_avoids_full_float_layers(monkeypatch):
    def unexpected(*args):
        pytest.fail("uint8 maps should use integer sums")

    monkeypatch.setattr(compare, "pearson", unexpected)
    a = np.arange(262145, dtype=np.int64).astype(np.uint8)
    b = a.copy()
    b[131071] -= 1
    b[-1] += 1
    row = compare.compare_map(a, b, 0.9999, 1 / 255)
    assert row["passed"] and row["max_abs_diff"] == 1 / 255
    assert row["mean_abs_diff"] == 2 / a.size / 255
    b[-1] += 1
    assert not compare.compare_map(a, b, 0.9999, 1 / 255)["passed"]
    assert compare.compare_map(a, b, 0.999, 1.0)["passed"]


@pytest.mark.parametrize("storage", ["u8_floor", "u8_round"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, ">f4"])
def test_quantise_preserves_half_levels_and_read_only_views(storage, dtype):
    half = (np.arange(255, dtype=np.float32) + 0.5) / 255
    levels = np.concatenate(([-1], np.nextafter(half, 0), half, np.nextafter(half, 1), [2])).astype(dtype)
    raw = np.tile(levels, (345, 1))[:, ::-1]
    raw.flags.writeable = False
    scaled = np.clip(raw.astype(np.float32), 0, 1) * 255
    if storage == "u8_round":
        scaled = np.rint(scaled)
    result = compare.quantise(raw, storage)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, scaled.astype(np.uint8))

    broken = raw.copy()
    broken[-1, -1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        compare.quantise(broken, storage)


@pytest.mark.parametrize("shape,dtype", [((257, 513), np.uint8), ((257, 513, 4), np.uint8), ((5, 7), np.uint16)])
def test_compare_images_preserves_channel_statistics(tmp_path, shape, dtype):
    import cv2

    ours = tmp_path / "ours"
    ref = tmp_path / "ref"
    ours.mkdir()
    ref.mkdir()
    a = np.zeros(shape, dtype=dtype)
    b = a.copy()
    a.flat[0] = b.flat[-1] = np.iinfo(dtype).max
    assert cv2.imwrite(str(ours / "map.png"), a)
    assert cv2.imwrite(str(ref / "map.png"), b)

    row, = compare.compare_images(ours, ref)["images"]
    assert row["image"] == "map.png"
    assert row["frac_equal"] == (a.size - 2) / a.size
    assert row["max_abs_diff"] == np.iinfo(dtype).max
    assert row["pearson_r"] == pytest.approx(-1 / (a.size - 1))


@pytest.mark.parametrize("left,right", [(np.uint16, np.uint16), (np.uint8, np.uint16), (np.uint16, np.uint8)])
def test_compare_images_wide_png_blocks(tmp_path, monkeypatch, left, right):
    import cv2

    ours, ref = tmp_path / "ours", tmp_path / "ref"
    ours.mkdir()
    ref.mkdir()
    a = np.full((7, 13, 4), np.iinfo(left).max, dtype=left)
    b = np.full(a.shape, np.iinfo(right).max, dtype=right)
    a[::2, :, 3] = 0
    b[1::2, :, 0] = 0
    assert cv2.imwrite(str(ours / "map.png"), a)
    assert cv2.imwrite(str(ref / "map.png"), b)

    sizes = []
    accumulate = compare._accumulate_pixels

    def record(stats, x, y):
        sizes.append(x.size)
        accumulate(stats, x, y)

    monkeypatch.setattr(compare, "_PIXEL_BLOCK", 31)
    monkeypatch.setattr(compare, "_accumulate_pixels", record)
    row, = compare.compare_images(ours, ref)["images"]
    assert sum(sizes) == a.size and max(sizes) <= 31
    assert row["frac_equal"] == (a == b).mean()
    assert row["max_abs_diff"] == 65535
    assert row["pearson_r"] == pytest.approx(np.corrcoef(a.ravel(), b.ravel())[0, 1], abs=1e-12)


@pytest.mark.parametrize("side", ["ours", "reference"])
def test_grey_images_do_not_mix_versions(tmp_path, monkeypatch, side):
    import cv2

    ours, ref = tmp_path / "ours", tmp_path / "reference"
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    for root in (ours, ref):
        (root / "run").mkdir(parents=True)
        assert cv2.imwrite(str(root / "run/a.png"), pixels)
        assert cv2.imwrite(str(root / "run/b.png"), pixels)
    changing = tmp_path / side / "run"
    assert cv2.imwrite(str(changing / "b.png"), 255 - pixels)
    original = compare._compare_image

    def redraw(mine, reference):
        result = original(mine, reference)
        if mine.name == "a.png":
            # The first pair stops matching before the second starts matching.
            for name, image in (("a.png", 255 - pixels), ("b.png", pixels)):
                staged = tmp_path / "next.png"
                assert cv2.imwrite(str(staged), image)
                staged.replace(changing / name)
        return result

    monkeypatch.setattr(compare, "_compare_image", redraw)
    report = compare.compare_images(ours, ref, "**/*.png")
    assert report["images"] == []
    assert "changed" in report["note"]


@pytest.mark.parametrize("addition", ["reference", "ours", "unselected"])
def test_grey_image_arrival_during_comparison(tmp_path, monkeypatch, addition):
    ours, ref = tmp_path / "ours", tmp_path / "ref"
    ours.mkdir()
    ref.mkdir()
    (ref / "a.png").touch()
    original = compare._compare_image

    def publish(mine, reference):
        result = original(mine, reference)
        {"reference": ref / "b.png", "ours": mine, "unselected": ref / "b.txt"}[addition].touch()
        return result

    monkeypatch.setattr(compare, "_compare_image", publish)
    report = compare.compare_images(ours, ref)
    if addition == "unselected":
        assert report == {"images": [{"image": "a.png", "note": "missing in ours"}]}
    else:
        assert report["images"] == []
        assert "changed" in report["note"]


def test_compare_checks_shared_map_directory_before_and_after_reads(tmp_path, monkeypatch):
    raw = tmp_path.resolve() / "ink/studio/raw/reading"
    storage = tmp_path / "storage"
    storage.mkdir()
    raw.parent.mkdir(parents=True)
    raw.symlink_to(storage, target_is_directory=True)
    args = tmp_path.resolve(), tmp_path / "ref", "sample", ["studio"], range(5), ["reverse"]
    report = tmp_path / "report.json"
    readlink = type(raw).readlink
    traversals = []

    def record(path):
        if path == raw:
            traversals.append(path)
        return readlink(path)

    monkeypatch.setattr(type(raw), "readlink", record)
    result = compare.compare(*args, report_path=report)
    assert result["summary"]["missing"] == 5
    assert traversals == [raw, raw]

    # A later map may be a dangling link to the table even under a known directory.
    (raw / "d+04.tif").symlink_to(report.with_suffix(".md"))
    with pytest.raises(ValueError, match=r"would replace a comparison input: .*report\.md"):
        compare.compare(*args, report_path=report)


def test_compare_rechecks_redirected_marker_directory(tmp_path, monkeypatch):
    raw = tmp_path / "ink/studio/raw/reading"
    raw.mkdir(parents=True)
    args = tmp_path, tmp_path / "ref", "sample", ["studio"], [0, 1], ["reverse"]
    tifffile.imwrite(raw / "d+00.tif", np.eye(5, dtype=np.float32))
    compare.export_reference(*args)
    marker_dir = tmp_path / "ink/studio/.done"
    marker_dir.mkdir(exist_ok=True)
    with pytest.raises(ValueError, match="would replace a comparison input"):
        compare.compare(*args, report_path=marker_dir / "reading_d+01.json")

    report = tmp_path / "report.json"
    read = compare.read_reference

    def redirect(path):
        pixels = read(path)
        marker_dir.rename(tmp_path / "original")
        marker_dir.symlink_to(report, target_is_directory=True)
        return pixels

    monkeypatch.setattr(compare, "read_reference", redirect)
    with pytest.raises(ValueError, match="would replace a comparison input"):
        compare.compare(*args, report_path=report)


def test_grey_images_check_shared_directory_once_per_selection(tmp_path, monkeypatch):
    ours, ref = tmp_path.resolve() / "ours", tmp_path / "ref"
    storage = tmp_path / "storage"
    storage.mkdir()
    ours.symlink_to(storage, target_is_directory=True)
    ref.mkdir()
    for name in ("a.png", "b.png", "c.png"):
        (ref / name).touch()

    traversals = []
    readlink = type(ours).readlink

    def record(path):
        if path == ours:
            traversals.append(path)
        return readlink(path)

    monkeypatch.setattr(type(ours), "readlink", record)
    report = tmp_path / "report.json"
    rows = compare.compare_images(ours, ref, report_path=report)["images"]
    assert [row["note"] for row in rows] == ["missing in ours"] * 3
    assert traversals == [ours, ours]

    # A missing image can become a link to the table between selections.
    original = compare._compare_image

    def publish(mine, reference):
        result = original(mine, reference)
        if mine.name == "c.png":
            mine.symlink_to(report.with_suffix(".md"))
        return result

    monkeypatch.setattr(compare, "_compare_image", publish)
    with pytest.raises(ValueError, match=r"would replace a comparison input: .*report\.md"):
        compare.compare_images(ours, ref, report_path=report)


def test_nested_images_match_relative_paths(tmp_path):
    import cv2

    ours, ref = tmp_path / "ours", tmp_path / "ref"
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    for root in (ours, ref):
        (root / "a").mkdir(parents=True)
        assert cv2.imwrite(str(root / "map.png"), pixels)
    (ref / "b").mkdir()
    assert cv2.imwrite(str(ref / "a/map.png"), pixels)
    assert cv2.imwrite(str(ref / "b/map.png"), pixels)
    assert cv2.imwrite(str(ours / "a/map.png"), 255 - pixels)

    rows = compare.compare_images(ours, ref, "**/*.png")["images"]
    assert [r["image"] for r in rows] == ["a/map.png", "b/map.png", "map.png"]
    assert rows[0]["pearson_r"] == -1
    assert rows[1]["note"] == "missing in ours"
    assert rows[2]["frac_equal"] == 1


def test_nested_images_protect_the_matched_input(tmp_path):
    ours, ref = tmp_path / "ours", tmp_path / "ref"
    for root in (ours, ref):
        (root / "a").mkdir(parents=True)
        (root / "a/map.png").touch()
    with pytest.raises(ValueError, match="would replace a comparison input"):
        compare.compare_images(ours, ref, "a/*.png", report_path=ours / "a/map.png")


def test_nested_images_reject_parent_pattern(tmp_path):
    with pytest.raises(ValueError, match="pattern"):
        compare.compare_images(tmp_path, tmp_path, "../*.png")


@pytest.mark.parametrize("side", ["ours", "reference"])
def test_grey_decode_error_keeps_map_verdict_and_other_images(tmp_path, monkeypatch, side, capsys):
    import cv2

    raw = tmp_path / "ink/studio/raw/reading/d+00.tif"
    raw.parent.mkdir(parents=True)
    ref = tmp_path / "ref"
    tifffile.imwrite(raw, np.eye(4, dtype=np.float32))
    compare.export_reference(tmp_path, ref, "sample", ["studio"], [0], ["reverse"])
    dirs = {"ours": tmp_path / "ink/grey", "reference": ref / "grey"}
    for directory in dirs.values():
        directory.mkdir()
        for name in ("a.png", "b.png"):
            assert cv2.imwrite(str(directory / name), np.eye(4, dtype=np.uint8))

    imread = cv2.imread

    def read(path, flags):
        if path == str(dirs[side] / "a.png"):
            raise cv2.error("image exceeds decoder limit")
        return imread(path, flags)

    monkeypatch.setattr(cv2, "imread", read)
    args = ["compare", str(tmp_path), str(ref), "--name", "sample", "--readers", "studio",
            "--orientations", "reverse", "--ref-grey", str(ref / "grey")]
    for depths, expected in [("0", 0), ("0,1", 1)]:
        assert cli.main([*args, "--depths", depths]) == expected
        report = compare.load_json(tmp_path / "compare.json")
        assert report["summary"]["missing"] == expected
        first, second = report["grey_images"]["images"]
        assert first["image"] == "a.png" and side in first["note"]
        assert second["image"] == "b.png" and second["frac_equal"] == 1
        for text in (capsys.readouterr().out, (tmp_path / "compare.md").read_text()):
            assert f"a.png: {first['note']}" in text
            assert "b.png" not in text


def test_compare_images_keeps_diagnostics_in_reference_order(tmp_path):
    import cv2

    ours, ref = tmp_path / "ours", tmp_path / "ref"
    ours.mkdir()
    ref.mkdir()
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    for name in ("d.png", "c.png", "b.png", "a.png"):
        assert cv2.imwrite(str(ref / name), pixels)
    assert cv2.imwrite(str(ours / "d.png"), pixels)
    assert cv2.imwrite(str(ours / "b.png"), pixels[:1])
    (ours / "a.png").touch()

    rows = compare.compare_images(ours, ref)["images"]
    assert [r["image"] for r in rows] == ["a.png", "b.png", "c.png", "d.png"]
    assert rows[0]["note"] == rows[1]["note"] == "unreadable or shape differs"
    assert rows[2]["note"] == "missing in ours"
    assert rows[3]["frac_equal"] == 1


@pytest.mark.parametrize("sparse", [False, True])
def test_render_slices_keep_reader_blocks_and_shift(tmp_path, monkeypatch, sparse):
    a = np.random.default_rng(17).integers(1, 256, (6, 9, 41), dtype=np.uint8)
    b = np.roll(a[1:5], 1, axis=2)
    if sparse:
        a[1:, :, ::3] = 0  # The unmatched first layer still covers these pixels.
        b[:, ::4] = 0
    pa = compare.iox.write_zarr_layers(tmp_path / "a.zarr", a)
    pb = compare.iox.write_zarr_layers(tmp_path / "b.zarr", b)
    expected = compare.compare_renders(pa, pb, block_rows=5, max_shift=1)
    reads, sizes = [], []
    read = compare.iox.SurfaceVolume.read
    accumulate = compare._accumulate_pixels

    def record_read(surface, rows, cols):
        reads.append((surface.path, rows))
        return read(surface, rows, cols)

    def record_pixels(stats, x, y):
        sizes.append(x.size)
        accumulate(stats, x, y)

    monkeypatch.setattr(compare.iox.SurfaceVolume, "read", record_read)
    monkeypatch.setattr(compare, "_PIXEL_BLOCK", 31)  # Smaller than one row.
    monkeypatch.setattr(compare, "_accumulate_pixels", record_pixels)
    report = compare.compare_renders(pa, pb, block_rows=5, max_shift=1)
    assert report == expected
    assert reads == [(path, rows) for rows in [(0, 5), (5, 9)] for path in (pa, pb)]
    assert sum(sizes) == b.shape[0] * np.count_nonzero(a.any(0) & b.any(0))
    assert max(sizes) <= 31


@pytest.mark.parametrize("rows", [1, 3, 10])
def test_render_validity_uses_unmatched_layers_and_counts_zero_samples(tmp_path, rows):
    # Only the outer, unmatched layer of A covers column 0. Column 1
    # alternates between shared and B-only coverage across row blocks.
    a = np.zeros((6, 5, 2), np.uint8)
    a[0, :, 0] = 255
    a[:, ::2, 1] = 42
    b = np.full((4, 5, 2), 42, np.uint8)
    pa, pb = tmp_path / "a.tif", tmp_path / "b.tif"
    tifffile.imwrite(pa, a, photometric="minisblack")
    tifffile.imwrite(pb, b, photometric="minisblack")

    report = compare.compare_renders(pa, pb, block_rows=rows)
    assert report["valid"]["any"]["both"] == 8
    assert report["valid"]["all"]["both"] == 3
    assert report["summary"]["voxels"] == 4 * 8
    for layer in report["layers"]:
        assert layer["valid_iou"] == 3 / 10
        assert layer["frac_equal"] == 3 / 8
        assert layer["mean_abs_diff"] == 5 * 42 / 8


@pytest.mark.parametrize("command", ["compare", "compare-render"])
@pytest.mark.parametrize("target", ["symlink", "hardlink", "json", "directory", "md", "MD"])
def test_comparison_report_destinations(tmp_path, command, target):
    if command == "compare":
        # Missing maps still produce both reports, with a failing acceptance status.
        args = ["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--depths=0"]
        table, status = compare.markdown_table, 1
    else:
        image = tmp_path / "stack.tif"
        tifffile.imwrite(image, np.ones((2, 3, 4), np.uint8), photometric="minisblack")
        args = ["compare-render", str(image), str(image)]
        table, status = compare.render_table, 0

    path = tmp_path / ("report." + (target if target.lower() == "md" else "json"))
    path.write_text("previous report")
    args.extend(["--report", str(path)])
    md = path.with_suffix(".md")
    if target.lower() == "md" or target == "directory":
        if target == "directory":
            md.mkdir()
        with pytest.raises(IsADirectoryError if target == "directory" else ValueError):
            cli.main(args)
        assert path.read_text() == "previous report"
        return

    other = tmp_path / "notes"
    other.write_text("keep")
    if target == "hardlink":
        md.hardlink_to(other)
    else:
        md.symlink_to(path.name if target == "json" else other.name)
    assert cli.main(args) == status
    assert other.read_text() == "keep"
    assert not md.is_symlink()
    assert md.read_text() == table(compare.load_json(path)) + "\n"


def _read_strict(path):
    return json.loads(path.read_text(), parse_constant=lambda value: pytest.fail(f"invalid JSON number: {value}"))


@pytest.mark.parametrize("depths", [[1], [0, 1, 2]])
def test_map_report_json_round_trip(tmp_path, depths):
    raw = tmp_path / "ink" / "studio" / "raw" / "reading"
    raw.mkdir(parents=True)
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    for d in (0, 2):
        tifffile.imwrite(raw / f"{depth_tag(d)}.tif", pixels.astype(np.float32) / 255)
        name = compare.reference_name("sample", "studio", "reverse", d)
        tifffile.imwrite(tmp_path / name, pixels if d == 0 else pixels + 2)

    report = compare.compare(tmp_path, tmp_path, "sample", ["studio"], depths, orientations=["reverse"])
    table = compare.markdown_table(report)
    path = tmp_path / "maps.json"
    compare.save_report(report, path)
    saved = _read_strict(path)
    assert compare.markdown_table(compare.load_json(path)) == table
    assert math.isnan(report["maps"][depths.index(1)]["pearson_r"])
    missing = saved["maps"][depths.index(1)]
    assert not missing["passed"] and missing["note"] == "missing: ours"
    for key in ("pearson_r", "max_abs_diff", "mean_abs_diff"):
        assert missing[key] is None
    if depths == [1]:
        for key in ("worst_r", "worst_max_abs_diff", "mean_frac_equal"):
            assert saved["summary"][key] is None
    else:
        assert saved["summary"] == report["summary"]
        assert saved["maps"][0]["max_abs_diff"] == 0
        assert saved["maps"][2]["max_abs_diff"] == 2 / 255


def test_render_report_json_without_overlap(tmp_path):
    path = tmp_path / "renders.json"
    empty = tmp_path / "empty.tif"
    tifffile.imwrite(empty, np.zeros((3, 5, 5), np.uint8), photometric="minisblack")
    report = compare.compare_renders(empty, empty, max_shift=1)
    table = compare.render_table(report)
    compare.save_render_report(report, path)
    saved = _read_strict(path)
    assert compare.render_table(compare.load_json(path)) == table
    assert math.isnan(report["layers"][0]["pearson_r"])
    assert saved["summary"]["d+1"]["pearson_r"] is None
    assert all(layer["pearson_r"] is None for layer in saved["layers"])
    assert saved["shift_search"]["at_zero"]["pearson_r"] is None
    assert all(row["pearson_r"] is None for row in saved["shift_search"]["grid"])


@pytest.mark.parametrize("operation", [compare.compare, compare.export_reference])
@pytest.mark.parametrize("selection", [
    {"orientations": "reverse"},
    {"orientations": ["both"]},
    {"orientations": ["reverse", "foward"]},
    {"orientations": ["forward", "forward"]},
    {"reading": "reveres"},
    {"readers": "dnative"},
    {"depths": [0, 1, 0]},
    {"depths": [0.001, 0.002]},
    {"depths": [0, "1"]},
    {"depths": [False]},
    {"depths": [np.bool_(True)]},
])
def test_reference_api_rejects_ambiguous_map_selection(tmp_path, operation, selection):
    # Distinct sides expose the case where an invalid reading side exports
    # blind pixels under the reading side's file name.
    for side, value in [("reading", 1), ("blind", 0)]:
        raw = tmp_path / "ink" / "dnative" / "raw" / side
        raw.mkdir(parents=True)
        tifffile.imwrite(raw / "d+00.tif", np.full((3, 4), value, np.float32))
    dest = tmp_path / "ref"
    args = {"readers": ["dnative"], "depths": [0], **selection}
    with pytest.raises(ValueError, match="orientations|reading|readers|depths"):
        operation(tmp_path, dest, "sample", **args)
    assert not dest.exists()


@pytest.mark.parametrize("operation", ["compare", "overwrite", "create"])
def test_reference_aliases_follow_the_filesystem(tmp_path, operation):
    readers = ["ink9_s42", "HYBRID_3D2D-SEED42"]
    for reader in readers:
        raw = tmp_path / "ink" / reader / "raw" / "reading"
        raw.mkdir(parents=True)
        tifffile.imwrite(raw / "d+00.tif", np.ones((3, 4), np.float32))
    ref = tmp_path / "ref"
    first, second = (ref / compare.reference_name("sample", r, "reverse", 0) for r in readers)
    args = (tmp_path, ref, "sample", readers, [0], ["reverse"])
    if operation != "create":
        ref.mkdir()
        tifffile.imwrite(first, np.full((3, 4), 255 if operation == "compare" else 42, np.uint8))
        original = first.read_bytes()

    if not (tmp_path / "INK").exists():
        if operation == "compare":
            second.hardlink_to(first)
            assert compare.compare(*args)["summary"]["passed"] == 2
        else:
            assert compare.export_reference(*args) == 2
            assert len(list(ref.iterdir())) == 2
        return

    with pytest.raises(ValueError, match="same reference file"):
        (compare.compare if operation == "compare" else compare.export_reference)(*args)
    if operation == "create":
        assert not ref.exists() or not list(ref.iterdir())
    else:
        assert first.read_bytes() == original
        assert len(list(ref.iterdir())) == 1


def test_reference_depths_use_integer_arithmetic(tmp_path):
    # Adding the recipe offset to a narrow NumPy scalar can wrap the file label.
    raw = tmp_path / "ink" / "dnative" / "raw" / "reading"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / "d+100.tif", np.ones((3, 4), np.float32))
    ref = tmp_path / "ref"
    args = (tmp_path, ref, "sample", ["dnative"], np.array([100], dtype=np.int8), ["reverse"])
    assert compare.export_reference(*args, n_layers=242) == 1
    assert (ref / "sample__dnative__L242s213_reverse.tif").is_file()
    report = compare.compare(*args, n_layers=242)
    assert report["summary"]["passed"] == 1
    assert report["maps"][0]["depth"] == 100


@pytest.mark.parametrize("operation", [compare.compare, compare.export_reference])
@pytest.mark.parametrize("invalid", ["u8_roudn", None, False])
def test_reference_storage_checked_before_first_map(tmp_path, operation, invalid, monkeypatch):
    raw = tmp_path / "ink" / "dnative" / "raw" / "reading"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / "d+00.tif", np.ones((3, 4), np.float32))
    dest = tmp_path / "ref"
    monkeypatch.setattr(compare.iox, "read_tif", lambda path: pytest.fail(f"decoded {path}"))
    with pytest.raises(ValueError, match="storage"):
        operation(tmp_path, dest, "sample", ["dnative", "hecate"], [0], storages={"hecate": invalid})
    assert not dest.exists()


def test_unknown_quantisation_cannot_silently_truncate():
    with pytest.raises(ValueError, match="storage"):
        compare.quantise(np.array([0.5]), "u8_roudn")


def test_reference_storage_overrides_for_plugin_and_hecate(tmp_path):
    readers = ["plugin", "hecate"]
    for reader in readers:
        raw = tmp_path / "ink" / reader / "raw" / "reading"
        raw.mkdir(parents=True)
        tifffile.imwrite(raw / "d+00.tif", np.full((3, 4), 0.5, np.float32))
    dest = tmp_path / "ref"
    args = (tmp_path, dest, "sample", readers, [0], ["reverse"])
    for rules, expected in [(None, [127, 128]), ({"plugin": "u8_round", "hecate": "u8_floor"}, [128, 127])]:
        assert compare.export_reference(*args, storages=rules) == 2
        for reader, level in zip(readers, expected):
            path = dest / compare.reference_name("sample", reader, "reverse", 0)
            assert np.all(compare.read_reference(path) == level)
        assert compare.compare(*args, storages=rules)["summary"]["passed"] == 2


@pytest.mark.parametrize("ours, reference, absolute, relative, overflow", [
    (1e308, -1e308, None, 2.0, "Absolute"),
    (-1e308, 1e308, None, 2.0, "Absolute"),
    (1e308, 0, 1e308, None, "Relative"),
    (10**308, -(10**308), 2 * 10**308, 2.0, None),
    (1e-25, 0, 1e-25, 1e-13, None),
])
def test_stats_delta_range(ours, reference, absolute, relative, overflow):
    stats = compare.compare_stats({"ct": {"p1": ours}}, {"ct": {"p1": reference}})
    expected = dict(ours=ours, reference=reference, abs_diff=absolute, rel_diff=relative)
    if overflow:
        expected["note"] = f"{overflow} difference exceeds the finite float range"
    assert stats["ct"]["p1"] == expected
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("side, content", [
    ("ours", None), ("reference", None), ("ours", b'{"models":'), ("reference", b"\xff"),
    ("ours", b"[]"), ("reference", b'{"ct": null}'), ("ours", b'{"models": []}'),
    ("reference", b'{"models": {"studio": 4}}'), ("ours", b'{"ensemble": {"p1": "1"}}'),
    ("reference", b'{"ensemble": {"p1": true}}'), ("ours", b'{"ensemble": {"p1": 1e999}}'),
    ("reference", b'{"ensemble": {"p1": ' + b"9" * 350 + b'}}'),
    ("ours", b'{"ensemble": {"p1": 9, "p1": 1}}'),
    ("reference", b'{"ct": {"p1": 1}, "ct": {"p1": 9}}'),
    ("ours", b'{"models": {"studio": {"mean": 9}, "studio": {"mean": null}}}'),
    ("reference", b'{"models": {"studio": {"sd": 1}}, "models": {}}'),
    (None, None),
])
def test_optional_stats_preserve_map_verdict(tmp_path, capsys, side, content):
    raw = tmp_path / "ink/studio/raw/reading/d+00.tif"
    raw.parent.mkdir(parents=True)
    ref = tmp_path / "ref"
    tifffile.imwrite(raw, np.eye(4, dtype=np.float32))
    compare.export_reference(tmp_path, ref, "sample", ["studio"], [0], ["reverse"])
    paths = {"ours": tmp_path / "ink/stats.json", "reference": ref / "stats.json"}
    for key, path in paths.items():
        if key != side:
            path.write_text('{"ensemble": {"p1": 1}, "models": {"studio": {"mean": null}}}')
        elif content is not None:
            path.write_bytes(content)

    # A missing second map must still fail, even when the diagnostic fails too.
    for depths, expected in [("0", 0), ("0,1", 1)]:
        args = ["compare", str(tmp_path), str(ref), "--name", "sample", "--readers", "studio",
                "--orientations", "reverse", "--depths", depths, "--ref-stats", str(paths["reference"])]
        assert cli.main(args) == expected
        report = compare.load_json(tmp_path / "compare.json")
        out, err = capsys.readouterr()
        assert report["summary"]["passed"] == 1
        assert report["summary"]["missing"] == expected
        if side is None:
            assert report["stats"]["ensemble"]["p1"]["abs_diff"] == 0
            assert report["stats"]["studio"]["mean"] is None
            assert "stats_note" not in report and not err
        else:
            assert "stats" not in report
            assert str(paths[side]) in report["stats_note"]
            note = report["stats_note"]
            assert err.count(note) == 1 and note not in out
            assert note in (tmp_path / "compare.md").read_text()


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("reverse", [False, True])
def test_stats_match_reader_and_recipe_names_once(seed, reverse):
    ours, ref = f"ink9_s{seed}", f"ink9-{seed}"
    if reverse:
        ours, ref = ref, ours

    def compare_models(local, reference):
        return compare.compare_stats({"models": local}, {"models": reference})

    local = {ours: {"mean": 3}}
    reference = {ref: {"mean": 5}}
    assert compare_models(local, reference)[ref]["mean"]["abs_diff"] == 2

    # Exact names take precedence, even for a model without measurements.
    assert compare_models({**local, ref: {}}, reference)[ref]["mean"] is None
    for both in ({**reference, ours: {"mean": 7}}, {ours: {"mean": 7}, **reference}):
        stats = compare_models(local, both)
        assert stats[ours]["mean"]["abs_diff"] == 4
        assert stats[ref]["mean"] is None


def test_stats_keep_models_named_like_aggregate_sections():
    ours = {"ct": {"p1": 1}, "models": {"ct": {"mean": 3}, "ensemble": {"mean": 1e308}}}
    ref = {"ct": {"p1": 2}, "models": {"ct": {"mean": 6}, "ensemble": {"mean": -1e308}}}
    stats = compare.compare_stats(ours, ref)
    assert stats["ct"]["p1"]["abs_diff"] == 1
    assert stats["ct"]["model"]["mean"]["abs_diff"] == 3
    assert stats["ensemble"]["p1"] is None
    assert stats["ensemble"]["model"]["mean"]["rel_diff"] == 2
    json.dumps(stats, allow_nan=False)


def test_comparison_diagnostic_limits(tmp_path):
    report = compare.compare(tmp_path, tmp_path, "sample", ["studio"], [0], orientations=["reverse"])
    report["grey_images"] = {"images": [
        {"image": "matched.png", "frac_equal": 1.0},
        {"image": "first.png", "note": "decoder\nerror"},
        {"image": "second.png", "note": "missing in ours\udcf0"},
    ]}
    report["stats"] = compare.compare_stats(
        {"models": {"studio": {"sd": 1e308}, "ct": {"mean": 1e308}}},
        {"models": {"studio": {"sd": 0}, "ct": {"mean": -1e308}}},
    )
    table = compare.markdown_table(report, limit=1)
    assert "first.png: decoder error" in table and "matched.png" not in table
    assert "studio.sd: Relative difference exceeds" in table
    assert table.count("1 more in the JSON report") == 2
    assert "second.png" not in table and "ct.model.mean" not in table
    compare.save_report(report, tmp_path / "compare.json")
    full = (tmp_path / "compare.md").read_text()
    assert "ct.model.mean: Absolute difference exceeds" in full
    assert r"second.png: missing in ours\udcf0" in full
    assert full == compare.markdown_table(_read_strict(tmp_path / "compare.json")) + "\n"


def test_stats_ignore_duplicates_outside_compared_fields(tmp_path):
    path = tmp_path / "stats.json"
    path.write_text('{"metadata": {"p1": 1, "p1": 2}, "ct": {"mean": 1, "mean": 2, "p1": 3}}')
    assert compare.load_stats(path) == compare.load_json(path)


def test_optional_stats_do_not_mix_versions(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "ink/studio/raw/reading/d+00.tif"
    raw.parent.mkdir(parents=True)
    ref = tmp_path / "ref"
    tifffile.imwrite(raw, np.eye(4, dtype=np.float32))
    compare.export_reference(tmp_path, ref, "sample", ["studio"], [0], ["reverse"])
    ours, reference = tmp_path / "ink/stats.json", ref / "stats.json"
    load = compare.load_stats

    def redraw(path):
        result = load(path)
        if path == ours:
            # (1, 2) -> (3, 2) -> (3, 1). The two values are never equal.
            for target, value in ((ours, 3), (reference, 1)):
                staged = tmp_path / "next.json"
                staged.write_text(json.dumps({"ct": {"p1": value}}))
                staged.replace(target)
        return result

    monkeypatch.setattr(compare, "load_stats", redraw)
    for depths, expected in [("0", 0), ("0,1", 1)]:
        ours.write_text('{"ct": {"p1": 1}}')
        reference.write_text('{"ct": {"p1": 2}}')
        assert cli.main(["compare", str(tmp_path), str(ref), "--name", "sample", "--readers", "studio",
                         "--orientations", "reverse", "--depths", depths, "--ref-stats", str(reference)]) == expected
        report = compare.load_json(tmp_path / "compare.json")
        assert "stats" not in report
        assert "changed" in report["stats_note"]
        assert report["stats_note"] in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["missing", "file", "empty"])
def test_optional_grey_reports_unavailable_references(tmp_path, capsys, kind):
    grey = tmp_path / "grey"
    if kind == "file":
        grey.touch()
    elif kind == "empty":
        grey.mkdir()
    assert cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
                     "--depths=0", "--orientations", "reverse", "--ref-grey", str(grey)]) == 1
    diagnostic = compare.load_json(tmp_path / "compare.json")["grey_images"]
    assert diagnostic["images"] == []
    assert str(grey) in diagnostic["note"]
    out, err = capsys.readouterr()
    note = diagnostic["note"]
    assert err.count(note) == 1 and note not in out
    assert note in (tmp_path / "compare.md").read_text()


@pytest.mark.parametrize("source",
                         ["raw", "calibrated", "marker", "reference", "stats", "ref_stats", "grey", "ref_grey"])
@pytest.mark.parametrize("target", ["direct", "table"])
def test_compare_report_preserves_inputs(tmp_path, source, target):
    import cv2

    ink, ref = tmp_path / "ink", tmp_path / "ref"
    raw = ink / "studio" / "raw" / "reading" / "d+00.tif"
    raw.parent.mkdir(parents=True)
    pixels = np.array([[0, 64], [128, 255]], dtype=np.uint8)
    tifffile.imwrite(raw, pixels.astype(np.float32) / 255)
    compare.export_reference(tmp_path, ref, "sample", ["studio"], [0], ["reverse"])
    stats, ref_stats = ink / "stats.json", ref / "stats.json"
    for path in (stats, ref_stats):
        path.write_text("{}")
    grey, ref_grey = ink / "grey" / "slice.png", ref / "grey" / "slice.png"
    for path in (grey, ref_grey):
        path.parent.mkdir()
        assert cv2.imwrite(str(path), pixels)

    calibrated = ink / "studio" / "d+00.tif"
    tifffile.imwrite(calibrated, pixels.astype(np.float32) / 255)
    marker = ink / "studio" / ".done" / "reading_d+00.json"
    marker.parent.mkdir()
    marker.write_text('{"reader": "studio", "depth": 0, "side": "reading"}')
    inputs = dict(raw=raw, calibrated=calibrated, marker=marker, reference=next(ref.glob("*.tif")),
                  stats=stats, ref_stats=ref_stats, grey=grey, ref_grey=ref_grey)
    victim = inputs[source]
    report = victim
    if target == "table":
        report = tmp_path / "report.json"
        report.write_text("old report")
        victim.rename(report.with_suffix(".md"))
        victim.symlink_to(report.with_suffix(".md"))
    before = {p: p.read_bytes() for p in (*inputs.values(), report)}
    with pytest.raises(ValueError, match="comparison report"):
        cli.main(["compare", str(tmp_path), str(ref), "--name", "sample", "--readers", "studio",
                  "--orientations", "reverse", "--depths=0", "--ref-stats", str(ref_stats),
                  "--ref-grey", str(ref_grey.parent), "--report", str(report)])
    for path, data in before.items():
        assert path.read_bytes() == data
    if target == "direct":
        assert not report.with_suffix(".md").exists()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize("filename", [
    "ink.json", "ink/stats.json", "ink/valid.tif", "ink/ensemble.tif",
    "ink/ensemble/d-02.tif", "ink/ensemble/blind/d-02.tif", "ink/preview_d-02.png",
])
def test_compare_protects_sweep_outputs_without_ref_stats(tmp_path, existing, table, filename):
    output = tmp_path / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    report = tmp_path / "compare.json" if table else output
    if table:
        output.symlink_to(report.with_suffix(".md"))
        report.write_text("old report")
    if existing:
        output.write_bytes(b"original")

    with pytest.raises(ValueError, match="comparison report"):
        cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
                  "--depths=0,-2", "--orientations", "reading", "--report", str(report)])
    if existing:
        assert output.read_bytes() == b"original"
    else:
        assert not output.exists()
    if table:
        assert report.read_text() == "old report"
    else:
        assert not report.with_suffix(".md").exists()


@pytest.mark.parametrize("reference", ["omitted", "empty", "partial"])
@pytest.mark.parametrize("table", [False, True])
def test_compare_protects_unmatched_grey_png(tmp_path, reference, table):
    grey = tmp_path / "ink" / "grey"
    grey.mkdir(parents=True)
    image = grey / "sample__ct__d+00.png"
    report = tmp_path / "report.json" if table else image
    if table:
        report.write_text("old report")
        image.symlink_to(report.with_suffix(".md"))
    image.write_bytes(b"original")
    args = ["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
            "--depths=0", "--report", str(report)]
    if reference != "omitted":
        ref = tmp_path / "reference"
        ref.mkdir()
        if reference == "partial":
            (ref / "other.png").touch()
        args.extend(["--ref-grey", str(ref)])

    with pytest.raises(ValueError, match="comparison report"):
        cli.main(args)
    assert image.read_bytes() == b"original"
    if table:
        assert report.read_text() == "old report"
    else:
        assert not report.with_suffix(".md").exists()


def test_compare_allows_report_beside_grey_png(tmp_path):
    grey = tmp_path / "ink" / "grey"
    grey.mkdir(parents=True)
    image = grey / "sample__ct__d+00.png"
    image.write_bytes(b"original")
    report = image.with_suffix(".json")
    assert cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
                     "--depths=0", "--report", str(report)]) == 1
    assert "grey_images" not in compare.load_json(report)
    assert report.with_suffix(".md").is_file()
    assert image.read_bytes() == b"original"


def test_compare_allows_report_beside_ensemble_map(tmp_path):
    folder = tmp_path / "ink" / "ensemble"
    folder.mkdir(parents=True)
    other = folder / "d+01.tif"
    other.write_bytes(b"another depth")
    report = folder / "d+00.json"
    assert cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
                     "--depths=0", "--report", str(report)]) == 1
    assert compare.load_json(report)["summary"]["missing"] > 0
    assert report.with_suffix(".md").is_file()
    assert other.read_bytes() == b"another depth"


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_compare_report_can_replace_separate_links(tmp_path, link):
    ink = tmp_path / "ink"
    ink.mkdir()
    stats = ink / "stats.json"
    stats.write_text("{}")
    report = tmp_path / "report.json"
    if link == "symlink":
        report.symlink_to(stats)
    else:
        report.hardlink_to(stats)
    assert cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--depths=0",
                     "--ref-stats", str(stats), "--report", str(report)]) == 1
    assert stats.read_text() == "{}"
    assert compare.load_json(report)["summary"]["missing"] > 0
    assert report.with_suffix(".md").is_file()


@pytest.mark.parametrize("dangling", [False, True])
@pytest.mark.parametrize("source", ["raw/reading/d+00.tif", "d+00.tif", "blind/d+00.tif", ".done/reading_d+00.json"])
def test_compare_report_cannot_create_missing_input(tmp_path, dangling, source):
    path = tmp_path / "ink" / "studio" / source
    if dangling:
        path.parent.mkdir(parents=True)
        path.symlink_to(tmp_path / "compare.md")
    args = [] if dangling else ["--report", str(path)]
    with pytest.raises(ValueError, match="comparison report"):
        cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
                  "--orientations", "both", "--depths=0", *args])
    assert not path.exists()
    assert not (tmp_path / "compare.json").exists()


@pytest.mark.parametrize("target", ["metadata", "alias", "table", "linked_mesh"])
def test_render_report_preserves_mesh(tmp_path, target):
    volume = np.arange(120, dtype=np.uint8).reshape(4, 5, 6)
    compare.iox.write_zarr_layers(tmp_path / "layers.zarr", volume)
    mesh = tmp_path / "mesh.tifxyz"
    mesh.mkdir()
    meta = mesh / "meta.json"
    meta.write_text('{"scale":[1,1]}')
    report = meta
    if target == "alias":
        alias = tmp_path / "alias"
        alias.symlink_to(mesh, target_is_directory=True)
        report = alias / "x.tif"
        tifffile.imwrite(report, volume[0])
    elif target == "table":
        report = tmp_path / "report.json"
        meta.rename(report.with_suffix(".md"))
        meta.symlink_to(report.with_suffix(".md"))
    elif target == "linked_mesh":
        mesh.rename(tmp_path / "original")
        mesh.symlink_to(tmp_path / "original", target_is_directory=True)
        report = mesh

    before = {p: p.read_bytes() for p in mesh.iterdir()}
    with pytest.raises(ValueError, match="comparison report"):
        cli.main(["compare-render", str(tmp_path), str(tmp_path), "--report", str(report)])
    assert {p: p.read_bytes() for p in mesh.iterdir()} == before
    assert cli.main(["compare-render", str(tmp_path), str(tmp_path), "--report", str(tmp_path / "ok.json")]) == 0


def test_render_report_checks_shared_layer_path_once(tmp_path, monkeypatch):
    layers = tmp_path.resolve() / "layers"
    storage = tmp_path / "storage"
    storage.mkdir()
    layers.symlink_to(storage, target_is_directory=True)
    for i in range(12):
        tifffile.imwrite(layers / f"{i:02d}.tif", np.eye(4, dtype=np.uint8))
    surface = compare.iox.open_surface(tmp_path)
    report = tmp_path / "result.json"

    traversals = []
    readlink = type(layers).readlink

    def record(path):
        if path == layers:
            traversals.append(path)
        return readlink(path)

    monkeypatch.setattr(type(layers), "readlink", record)
    compare._check_render_report(report, surface)
    assert traversals == [layers]

    # A late layer can still depend on the Markdown output through a link.
    last = layers / "11.tif"
    table = report.with_suffix(".md")
    last.rename(table)
    last.symlink_to(table)
    with pytest.raises(ValueError, match=r"would replace a comparison input: .*result\.md"):
        compare._check_render_report(report, surface)


@pytest.mark.parametrize("target", ["first", "second", "table", "layer", "new", "metadata",
                                    "layer_link", "zarr", "contract", "marker", "shadow"])
def test_render_report_preserves_inputs(tmp_path, target):
    volume = np.arange(120, dtype=np.uint8).reshape(4, 5, 6)
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    tifffile.imwrite(a, volume, photometric="minisblack")
    report = tmp_path / "report.json"
    if target in ("first", "second", "table"):
        tifffile.imwrite(b, volume, photometric="minisblack")
        if target == "table":
            b.rename(report.with_suffix(".md"))
            b.symlink_to(report.with_suffix(".md"))
        else:
            report = a if target == "first" else b
    elif target in ("zarr", "contract"):
        store = compare.iox.write_zarr_layers(tmp_path / "layers.zarr", volume)
        b = store if target == "zarr" else tmp_path
        alias = tmp_path / "store"
        alias.symlink_to(store, target_is_directory=True)
        report = alias / "0" / ".zarray"
    else:
        b = tmp_path / "stack"
        layers = b / "layers"
        layers.mkdir(parents=True)
        for i, layer in enumerate(volume):
            tifffile.imwrite(layers / f"{i:02d}.tif", layer)
        if target == "layer_link":
            layer_path = layers / "03.tif"
            layer_path.rename(report)
            layer_path.symlink_to(report)
        elif target in ("marker", "shadow"):
            report = b / ("zarr.json" if target == "marker" else "05.tif")
        elif target == "metadata":
            report = b / "surface.json"
            report.write_text("{}")
        else:
            report = layers / ("03.tif" if target == "layer" else "04.tif")

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(ValueError, match="comparison report"):
        cli.main(["compare-render", str(a), str(b), "--report", str(report)])
    assert snapshot() == before


@pytest.mark.parametrize("threshold", ["r_min", "max_diff"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_compare_rejects_nonfinite_thresholds(tmp_path, threshold, value):
    criteria = {"r_min": 0.9999, "max_diff": 1 / 255, threshold: value}
    pixels = np.array([[0, 64, 128, 192]], dtype=np.uint8)

    with pytest.raises(ValueError, match=f"{threshold} must be finite"):
        compare.compare_map(pixels, pixels + 30, **criteria)
    with pytest.raises(ValueError, match=f"{threshold} must be finite"):
        compare.compare(tmp_path / "run", tmp_path, "seg", ["dnative"], [0], **criteria)


def test_compare_map_honors_finite_tolerance():
    pixels = np.array([[0, 64, 128, 192]], dtype=np.uint8)

    assert not compare.compare_map(pixels, pixels + 30, 0.9999, 1 / 255)["passed"]
    assert compare.compare_map(pixels, pixels + 30, 0.9999, 31 / 255)["passed"]


@pytest.mark.parametrize("option", ["--max-diff=1e999", "--r-min=-1e999"])
def test_nonfinite_threshold_preserves_previous_report(tmp_path, option):
    path = tmp_path / "compare.json"
    path.write_text("previous")
    with pytest.raises(ValueError, match="must be finite"):
        cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", option])
    assert path.read_text() == "previous"
    assert not path.with_suffix(".md").exists()


@pytest.mark.parametrize("layers, depth, start", [(np.uint8(66), -15, 10), (np.uint8(12), 0, -2),
                                                   (np.int8(126), np.int8(90), 145)])
def test_reference_layer_count_preserves_recipe_index(tmp_path, layers, depth, start):
    raw = tmp_path / "ink" / "dnative" / "raw" / "reading"
    raw.mkdir(parents=True)
    tifffile.imwrite(raw / f"{depth_tag(depth)}.tif", np.ones((3, 4), np.float32))
    args = (tmp_path, tmp_path / "ref", "sample", ["dnative"], [depth], ["reverse"])
    expected = f"sample__dnative__L{layers}s{start}_reverse.tif"
    assert compare.reference_name("sample", "dnative", "reverse", depth, layers) == expected
    assert compare.export_reference(*args, n_layers=layers) == 1
    assert (tmp_path / "ref" / expected).is_file()
    assert compare.compare(*args, n_layers=int(layers))["summary"]["all_passed"]
    assert compare.compare(*args, n_layers=layers)["summary"]["all_passed"]


@pytest.mark.parametrize("layers", [0, -1, 2.5, True, np.bool_(True), None, "66"])
def test_reference_layer_count_checked_before_io(tmp_path, layers):
    ref = tmp_path / "ref"
    for operation in (compare.compare, compare.export_reference):
        with pytest.raises(ValueError, match="n_layers must be a positive integer"):
            operation(tmp_path, ref, "sample", ["hecate"], [0], n_layers=layers)
    assert not ref.exists()


@pytest.mark.parametrize("limit, expected", [(0.75 / 255, "0.75/255"), (0.999 / 255, "0.999/255"),
                                             (1 / 255, "1/255"), (1.25 / 255, "1.25/255"), (1e308, "1e+308")])
def test_fractional_limit_in_both_comparison_summaries(tmp_path, capsys, limit, expected):
    # Only the criteria are known when the map is missing.
    assert cli.main(["compare", str(tmp_path), str(tmp_path), "--name", "sample", "--readers", "studio",
                     "--depths=0", "--max-diff", str(limit)]) == 1
    text = f"max |diff| <= {expected}"
    assert capsys.readouterr().out.count(text) == 2
    assert text in (tmp_path / "compare.md").read_text()
    report = json.loads((tmp_path / "compare.json").read_text())
    assert report["summary"]["criteria"]["max_abs_diff"] == limit


@pytest.mark.parametrize("kind", ["palette", "series", "pages", "rgb"])
def test_ambiguous_tiff_reference_fails_before_decode(tmp_path, monkeypatch, kind):
    image = np.arange(35, dtype=np.uint8).reshape(5, 7)
    path = tmp_path / "reference.tif"
    if kind == "palette":
        lut = np.tile(np.arange(255, -1, -1, dtype=np.uint16) * 257, (3, 1))
        tifffile.imwrite(path, image, photometric="palette", colormap=lut)
    elif kind == "series":
        with tifffile.TiffWriter(path) as tif:
            tif.write(image)
            tif.write(255 - image)
    elif kind == "pages":
        tifffile.imwrite(path, np.stack((image, 255 - image)), photometric="minisblack")
    else:
        tifffile.imwrite(path, np.repeat(image[..., None], 3, axis=2), photometric="rgb")

    monkeypatch.setattr(tifffile.TiffFile, "asarray", lambda *a, **kw: pytest.fail("decoded ambiguous TIFF"))
    with pytest.raises(OSError, match=r"reference\.tif.*(palette|single 2D)"):
        compare.read_reference(path)


def test_reference_pyramid_uses_full_resolution(tmp_path):
    image = np.arange(48, dtype=np.uint8).reshape(6, 8)
    path = tmp_path / "reference.tif"
    with tifffile.TiffWriter(path) as tif:
        tif.write(image, subifds=1)
        tif.write(image[::2, ::2], subfiletype=1)
    np.testing.assert_array_equal(compare.read_reference(path), image)


@pytest.mark.parametrize("prior", ["absent", "file", "symlink", "dangling", "hardlink"])
@pytest.mark.parametrize("failure", ["denied", "interrupt"])
def test_report_restores_json_if_table_cannot_be_published(tmp_path, monkeypatch, prior, failure):
    path = tmp_path / "cmp.json"
    table = path.with_suffix(".md")
    original = tmp_path / "original"
    original.write_bytes(b"old data")
    if prior == "file":
        path.write_bytes(b"old data")
    elif prior in ("symlink", "dangling"):
        path.symlink_to(original.name if prior == "symlink" else "missing")
    elif prior == "hardlink":
        path.hardlink_to(original)
    if prior != "absent":
        table.write_bytes(b"old table")
    entries = set(tmp_path.iterdir())
    replace = type(path).replace

    def fail(src, dest):
        if dest == table:
            raise PermissionError("table busy")
        result = replace(src, dest)
        if dest == path and failure == "interrupt" and src.name == "report.json":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setattr(type(path), "replace", fail)
        with pytest.raises(KeyboardInterrupt if failure == "interrupt" else PermissionError):
            compare._save_report({"passed": 0}, path, "new table")
    assert set(tmp_path.iterdir()) == entries
    assert original.read_bytes() == b"old data"
    if prior != "absent":
        assert table.read_bytes() == b"old table"
        if prior in ("symlink", "dangling"):
            assert path.readlink().name == (original.name if prior == "symlink" else "missing")
        else:
            assert path.read_bytes() == b"old data"
        if prior == "hardlink":
            assert path.samefile(original)
    compare._save_report({"passed": 0}, path, "new table")
    assert json.loads(path.read_text()) == {"passed": 0}
    assert table.read_text() == "new table\n"
    assert original.read_bytes() == b"old data"


def test_report_retains_previous_json_if_restoring_it_fails(tmp_path, monkeypatch):
    path = tmp_path / "cmp.json"
    path.write_bytes(b"prior")
    replace = type(path).replace

    def fail(src, dest):
        if dest == path.with_suffix(".md"):
            raise PermissionError("table busy")
        if dest == path and src.name != "report.json":
            raise OSError("restore failed")
        return replace(src, dest)

    monkeypatch.setattr(type(path), "replace", fail)
    with pytest.raises(PermissionError, match="table busy") as exc:
        compare._save_report({}, path, "new")
    backup, = (p for p in tmp_path.rglob("*") if p.is_file() and p.read_bytes() == b"prior")
    assert any(str(backup) in note for note in exc.value.__notes__)


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("change", ["replace", "resize", "rewrite"])
def test_report_rollback_preserves_another_writers_json(tmp_path, monkeypatch, prior, change):
    path = tmp_path / "cmp.json"
    table = path.with_suffix(".md")
    if prior:
        path.write_bytes(b"prior")
    table.write_bytes(b"old table")
    replace = type(path).replace
    other = b'{"other": true}' if change == "resize" else b"42" + os.linesep.encode()

    def fail(src, dest):
        if dest != table:
            return replace(src, dest)
        staged = path.stat()
        target = tmp_path / "other" if change == "replace" else path
        target.write_bytes(other)
        # Vary one property at a time, even on filesystems with coarse timestamps.
        mtime = staged.st_mtime_ns + (2_000_000_000 if change == "rewrite" else 0)
        os.utime(target, ns=(staged.st_atime_ns, mtime))
        if target != path:
            replace(target, path)
        raise PermissionError("table busy")

    monkeypatch.setattr(type(path), "replace", fail)
    with pytest.raises(PermissionError, match="table busy") as exc:
        compare._save_report({}, path, "new")
    assert path.read_bytes() == other
    assert table.read_bytes() == b"old table"
    note, = exc.value.__notes__
    assert "JSON destination changed" in note
    if prior:
        backup, = tmp_path.rglob("previous")
        assert str(backup) in note and backup.read_bytes() == b"prior"
    else:
        assert set(tmp_path.iterdir()) == {path, table}


@pytest.mark.parametrize("committed", [False, True])
def test_report_rollback_without_hard_links(tmp_path, monkeypatch, committed):
    path = tmp_path / "cmp.json"
    table = path.with_suffix(".md")
    path.write_bytes(b"old JSON")
    table.write_bytes(b"old table")
    replace = type(path).replace

    def unavailable(*args):
        raise OSError("no hard links")

    def interrupt(src, dest):
        if dest == table:
            if committed:
                replace(src, dest)
            raise KeyboardInterrupt
        return replace(src, dest)

    monkeypatch.setattr(type(path), "hardlink_to", unavailable)
    monkeypatch.setattr(type(path), "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        compare._save_report({}, path, "new")
    if committed:
        assert json.loads(path.read_text()) == {}
        assert table.read_text() == "new\n"
    else:
        assert path.read_bytes() == b"old JSON"
        assert table.read_bytes() == b"old table"
    assert set(tmp_path.iterdir()) == {path, table}


@pytest.mark.parametrize("reader", ["studio", "hecate"])
def test_compare_rejects_mixed_reference_versions(tmp_path, monkeypatch, reader):
    raw = tmp_path / "ink" / reader / "raw" / "reading"
    raw.mkdir(parents=True)
    ref = tmp_path / "ref"
    image = np.eye(5, dtype=np.float32)
    for d in (0, 1):
        tifffile.imwrite(raw / f"{depth_tag(d)}.tif", image if d == 0 else 1 - image)
    compare.export_reference(tmp_path, ref, "sample", [reader], [0, 1], ["reverse"], n_layers=71)
    first, second = (ref / compare.reference_name("sample", reader, "reverse", d, 71) for d in (0, 1))
    good, inverse = first.read_bytes(), second.read_bytes()
    second.write_bytes(good)
    args = ["compare", str(tmp_path), str(ref), "--name", "sample", "--readers", reader,
            "--depths=0,1", "--orientations", "reverse", "--layers", "71"]
    assert cli.main(args) == 1
    report = tmp_path / "compare.json"
    prior = {p: p.read_bytes() for p in (report, report.with_suffix(".md"))}
    read = compare.read_reference
    reads = []

    def replace_after_read(path):
        data = read(path)
        reads.append(path)
        if path == first:
            # Change [pass, fail] to [fail, fail] then [fail, pass]. Both never pass together.
            for target in (first, second):
                staged = ref / "staged"
                staged.write_bytes(inverse)
                staged.replace(target)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(compare, "read_reference", replace_after_read)
        with pytest.raises(RuntimeError, match="changed during comparison") as error:
            cli.main(args)
    assert first.name in str(error.value)
    assert reads == [first, second]
    assert all(p.read_bytes() == data for p, data in prior.items())
    assert cli.main(args) == 1
    assert [row["passed"] for row in json.loads(report.read_text())["maps"]] == [False, True]


@pytest.mark.parametrize("change", ["in_place", "remove", "appear", "unselected"])
def test_compare_reference_changes(tmp_path, monkeypatch, change):
    raw = tmp_path / "ink/studio/raw/blind"
    raw.mkdir(parents=True)
    args = tmp_path, tmp_path / "ref", "sample", ["studio"], [0, 1], ["forward"]
    for d in (0, 1):
        tifffile.imwrite(raw / f"{depth_tag(d)}.tif", np.eye(5, dtype=np.float32))
    layers = np.uint8(242)
    compare.export_reference(*args, n_layers=layers)
    first, second, other = (args[1] / compare.reference_name("sample", "studio", "forward", d, 242)
                            for d in (0, 1, 2))
    if change == "appear":
        second.unlink()
    read = compare.read_reference

    def change_after_read(path):
        data = read(path)
        if path == first:
            if change == "in_place":
                first.write_bytes(b"changed")
            elif change == "remove":
                first.unlink()
            elif change == "appear":
                second.write_bytes(first.read_bytes())
            else:
                other.write_bytes(b"unselected")
        return data

    monkeypatch.setattr(compare, "read_reference", change_after_read)
    if change == "unselected":
        assert compare.compare(*args, n_layers=layers)["summary"]["all_passed"]
    else:
        with pytest.raises(RuntimeError, match="changed during comparison") as error:
            compare.compare(*args, n_layers=layers)
        assert (second if change == "appear" else first).name in str(error.value)


@pytest.mark.parametrize("side", ["ours", "reference"])
@pytest.mark.parametrize("dtype,value", [(np.float32, 0.25), (np.float32, np.nan), (np.int32, -(2**31))])
def test_grey_diagnostics_skip_unsupported_samples(tmp_path, monkeypatch, side, dtype, value):
    import cv2

    ours, ref = tmp_path / "ours", tmp_path / "reference"
    for folder in (ours, ref):
        folder.mkdir()
        for name in ("a.tif", "b.tif"):
            (folder / name).touch()

    def read(path, flags):
        if path == str(tmp_path / side / "a.tif"):
            return np.full((3, 4), value, dtype)
        return np.zeros((3, 4), dtype=np.uint16)

    monkeypatch.setattr(cv2, "imread", read)
    bad, good = compare.compare_images(ours, ref, "*.tif")["images"]
    assert bad["image"] == "a.tif" and np.dtype(dtype).name in bad["note"]
    assert not {"frac_equal", "max_abs_diff", "pearson_r"}.intersection(bad)
    assert good["image"] == "b.tif" and good["frac_equal"] == 1


@pytest.mark.parametrize("left,right,constant", [
    (np.int8, np.int8, False), (np.int16, np.int16, False),
    (np.int16, np.uint16, False), (np.uint16, np.int8, False),
    (np.int16, np.int16, True), (np.int8, np.uint8, True),
])
def test_signed_grey_diagnostics_use_blocks(tmp_path, monkeypatch, left, right, constant):
    import cv2

    ours, ref = tmp_path / "ours.tif", tmp_path / "ref.tif"
    ours.touch()
    ref.touch()
    a = np.full((5, 13, 4), np.iinfo(left).min, dtype=left)
    b = np.full(a.shape, np.iinfo(right).min if constant else np.iinfo(right).max, dtype=right)
    if not constant:
        a[::2, :, 3] = b[::2, :, 0] = 0
        b[1::2, :, 0] = np.iinfo(right).min
    a, b = a[:, ::-1], b[:, :, ::-1]
    monkeypatch.setattr(cv2, "imread", lambda path, flags: a if path == str(ours) else b)
    sizes = []
    accumulate = compare._accumulate_pixels

    def record(stats, x, y):
        sizes.append(x.size)
        accumulate(stats, x, y)

    monkeypatch.setattr(compare, "_PIXEL_BLOCK", 31)
    monkeypatch.setattr(compare, "_accumulate_pixels", record)
    row = compare._compare_image(ours, ref)
    assert sum(sizes) == a.size and max(sizes) <= 31
    assert row["frac_equal"] == (a == b).mean()
    assert row["max_abs_diff"] == np.abs(a.astype(np.int32) - b).max()
    assert row["pearson_r"] == pytest.approx(compare.pearson(a, b), abs=1e-12)
