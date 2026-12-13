"""Coordinate planes must line up, including at missing nodes."""
import numpy as np
import pytest
import tifffile

from inksweep import render


def test_load_mixed_coordinate_planes(tmp_path):
    x = np.array([[-1, 0, 0, 7], [np.nan, np.inf, 1, 2]], np.float64)
    y = np.array([[3, 0, 65535, 4], [5, 6, 7, 8]], np.uint16)
    z = np.array([[9, 0, 0.125, -1], [2, 3, np.nan, np.inf]], np.float32)
    for name, plane in zip("xyz", (x, y, z)):
        tifffile.imwrite(tmp_path / f"{name}.tif", plane)
    (tmp_path / "meta.json").write_text('{"scale": [0.5, 0.5]}')

    p, valid, meta = render.load_tifxyz(tmp_path)
    expected = np.stack((x, y, z), axis=-1).astype(np.float32)
    keep = np.array([[False, False, True, False], [False, False, False, False]])
    expected[~keep] = np.nan
    assert p.dtype == np.float32
    np.testing.assert_array_equal(p, expected)
    np.testing.assert_array_equal(valid, keep)
    assert meta == {"scale": [0.5, 0.5]}


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_missing_coordinate_invalidates_whole_node(tmp_path, axis):
    points = np.ones((1, 7, 3), np.float32)
    points[0, :, axis] = [-1, -0.25, np.nan, np.inf, -np.inf, 0, 2]
    for name, plane in zip("xyz", np.moveaxis(points, -1, 0)):
        tifffile.imwrite(tmp_path / f"{name}.tif", plane)
    (tmp_path / "meta.json").write_text("{}")

    p, valid, _ = render.load_tifxyz(tmp_path)
    # X and Y may lie on the boundary. QuadSurface drops extrapolations at Z = 0.
    keep = np.array([[False] * 5 + [axis != 2, True]])
    np.testing.assert_array_equal(valid, keep)
    assert np.isnan(p[~keep]).all()
    np.testing.assert_array_equal(p[keep], points[keep])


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


def test_sparse_mesh_preserves_isolated_nodes(tmp_path):
    points = np.zeros((2, 65539, 3), np.float32)
    points[0, 65534:] = [[0, 0, 2], [-1, 3, 4], [5, 6, 7], [np.inf, 1, 2], [0, 8, 1]]
    points[1, 0] = [np.nan, 8, 9]
    points[1, -1] = [3, np.inf, -1]
    for axis, plane in zip("xyz", np.moveaxis(points, -1, 0)):
        tifffile.imwrite(tmp_path / f"{axis}.tif", plane)
    (tmp_path / "meta.json").write_text("{}")

    p, valid, _ = render.load_tifxyz(tmp_path)
    expected = np.zeros(points.shape[:2], bool)
    expected[0, 65534::2] = True
    np.testing.assert_array_equal(valid, expected)
    np.testing.assert_array_equal(p[valid], points[expected])
    assert np.isnan(p[~valid]).all()


@pytest.mark.parametrize("case", ["series", "palette", "complex", "truncated"])
def test_reject_ambiguous_or_incomplete_plane(tmp_path, case):
    plane = np.arange(256, dtype=np.uint8).reshape(16, 16)
    for axis in "xz":
        tifffile.imwrite(tmp_path / f"{axis}.tif", plane)
    (tmp_path / "meta.json").write_text("{}")
    path = tmp_path / "y.tif"
    if case == "series":
        with tifffile.TiffWriter(path) as tif:
            tif.write(plane)
            tif.write(plane + 1)
    elif case == "palette":
        palette = np.tile(np.arange(255, -1, -1, dtype=np.uint16) * 257, (3, 1))
        tifffile.imwrite(path, plane, photometric="palette", colormap=palette)
    elif case == "complex":
        tifffile.imwrite(path, plane.astype(np.complex64) + 1j)
    else:
        tifffile.imwrite(path, plane, compression="lzw")
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            end = page.dataoffsets[-1] + page.databytecounts[-1]
        with path.open("r+b") as stream:
            stream.truncate(end - 16)

    with pytest.raises(ValueError, match=r"y\.tif"):
        render.load_tifxyz(tmp_path)
