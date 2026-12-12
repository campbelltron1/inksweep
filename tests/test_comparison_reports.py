import math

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
