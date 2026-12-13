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
