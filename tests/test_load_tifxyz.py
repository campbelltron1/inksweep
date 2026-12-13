"""Coordinate planes must line up, including at missing nodes."""
import numpy as np
import pytest
import tifffile

from inksweep import render


def test_load_mixed_coordinate_planes(tmp_path):
    x = np.array([[-1, 0, 0, 7], [np.nan, np.inf, 1, 2]], np.float64)
    y = np.array([[3, 0, 65535, 4], [5, 6, 7, 8]], np.uint16)
    z = np.array([[9, 0, 0, -1], [2, 3, np.nan, np.inf]], np.float32)
    for name, plane in zip("xyz", (x, y, z)):
        tifffile.imwrite(tmp_path / f"{name}.tif", plane)
    (tmp_path / "meta.json").write_text('{"scale": [0.5, 0.5]}')

    p, valid, meta = render.load_tifxyz(tmp_path)
    expected = np.stack((x, y, z), axis=-1).astype(np.float32)
    expected[:, :2] = np.nan
    assert p.dtype == np.float32
    np.testing.assert_array_equal(p, expected)
    np.testing.assert_array_equal(valid, [[False, False, True, True]] * 2)
    assert meta == {"scale": [0.5, 0.5]}


@pytest.mark.parametrize("axis", ["y", "z"])
def test_reject_broadcastable_coordinate_plane(tmp_path, axis):
    for name in "xyz":
        shape = (1, 5) if name == axis else (3, 5)
        tifffile.imwrite(tmp_path / f"{name}.tif", np.ones(shape, np.float32))
    (tmp_path / "meta.json").write_text("{}")

    with pytest.raises(ValueError, match=f"{axis}.tif.*shape"):
        render.load_tifxyz(tmp_path)


@pytest.mark.parametrize("shape, photometric", [
    ((5, 7, 3), "rgb"),
    ((3, 5, 7), "minisblack"),
    ((1, 5, 7), "minisblack"),
])
def test_reject_matching_non_2d_planes(tmp_path, shape, photometric):
    for name in "xyz":
        tifffile.imwrite(tmp_path / f"{name}.tif", np.ones(shape, np.float32), photometric=photometric)
    (tmp_path / "meta.json").write_text("{}")

    with pytest.raises(ValueError, match=r"x\.tif.*shape") as exc:
        render.load_tifxyz(tmp_path)
    assert str(shape) in str(exc.value)


@pytest.mark.parametrize("shape", [(1, 5), (5, 1)])
def test_single_row_or_column(tmp_path, shape):
    for name in "xyz":
        tifffile.imwrite(tmp_path / f"{name}.tif", np.ones(shape, np.float32))
    (tmp_path / "meta.json").write_text("{}")

    p, valid, _ = render.load_tifxyz(tmp_path)
    assert p.shape == (*shape, 3)
    assert valid.shape == shape and valid.all()
