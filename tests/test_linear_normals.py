"""Opt-in interpolated normals on synthetic surfaces with known directions."""
import json

import numpy as np
import pytest

from inksweep import cli, io, render


def sample(p, rows, cols):
    return render.surface_at_pixels(p, None, np.asarray(rows), np.asarray(cols), 1.0, pix_off=0.0)


def test_blend_unit_vectors_and_renormalize():
    y, x = np.mgrid[:3, :4].astype(np.float32)
    p = np.stack([x, y, x ** 2], -1)
    p.flags.writeable = False
    points, normals = sample(p, [0, 1.5], [0, 1.25, 3.5])
    # z = x^2 has centred slopes 2 and 4 at the two interior columns.
    expected = 0.75 * np.array([-2, 0, 1]) / np.sqrt(5) + 0.25 * np.array([-4, 0, 1]) / np.sqrt(17)
    np.testing.assert_allclose(normals[0, 0], np.array([-1, 0, 1]) / np.sqrt(2), atol=1e-6)
    np.testing.assert_allclose(normals[1, 1], expected / np.linalg.norm(expected), atol=1e-6)
    assert np.isnan(normals[:, 2]).all()
    assert normals.dtype == np.float32
    nearest, _ = render.surface_at_pixels(p, render.vertex_normals(p), np.array([0, 1.5]),
                                          np.array([0, 1.25, 3.5]), 1.0, pix_off=0.0)
    np.testing.assert_array_equal(points, nearest)


def test_missing_neighbors_and_folded_cells():
    y, x = np.mgrid[:4, :7].astype(np.float32)
    p = np.stack([abs(x - 3), y, np.ones_like(x)], -1)
    p[1, 0] = np.nan
    _, normals = sample(p, [1.25], [0.5, 1.5, 2.5, 3.5])
    # A missing corner invalidates the cell, but not its neighbor. At the fold
    # the centred tangent vanishes, so use the direction of each patch.
    assert np.isnan(normals[0, 0]).all()
    np.testing.assert_array_equal(normals[0, 1:], [[0, 0, -1], [0, 0, -1], [0, 0, 1]])
    p[..., 0] = 1
    assert np.isnan(sample(p, [1.25], [3.5])[1]).all()


@pytest.mark.parametrize("shape", [(259, 263), (1, 65539)])
def test_linear_normals_in_blocks(monkeypatch, shape):
    y, x = np.mgrid[:9, :11].astype(np.float32)
    p = np.stack([x, y, x ** 2 + y ** 2], -1)
    rows = np.linspace(7.5, 0, shape[0])
    cols = np.linspace(9.5, 0, shape[1])
    pieces = [sample(p, rows, c)[1] for c in np.array_split(cols, 3)]
    norm = np.linalg.norm

    def bounded(a, *args, **kwargs):
        assert a.size <= 65536 * 3
        return norm(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "norm", bounded)
    actual = sample(p, rows, cols)[1]
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, np.concatenate(pieces, axis=1))


@pytest.mark.parametrize("mode", [None, "nearest", "linear"])
def test_render_normal_interpolation(tmp_path, capsys, monkeypatch, mode):
    import tifffile

    # Isolate the single-process renderer cache from other volume fixtures.
    monkeypatch.setattr(render, "_STORE", {}, raising=False)
    mesh = tmp_path / "plane.tifxyz"
    mesh.mkdir()
    y, x = np.mgrid[:5, :6].astype(np.float32)
    for axis, plane in zip("xyz", (x * 0 + 8, 10 - x, y + 3)):
        tifffile.imwrite(mesh / f"{axis}.tif", plane)
    (mesh / "meta.json").write_text(json.dumps({"scale": [0.5, 0.5]}))
    axis = tmp_path / "axis.json"
    axis.write_text(json.dumps({"control_points": [dict(x=0, y=8, z=z) for z in (0, 15)]}))
    vol = io.write_zarr_layers(tmp_path / "vol.zarr", np.broadcast_to(np.arange(16, dtype=np.uint8),
                                                                     (16, 16, 16)).copy())
    out = tmp_path / "surface"
    args = ["render", str(mesh), "--volume", str(vol), "--cache", str(tmp_path / "cache"),
            "--out", str(out), "--umbilicus", str(axis), "--layers", "3", "--voxel-um", "8",
            "--procs", "1", "--fetch-workers", "1"]
    if mode:
        args.extend(["--normal-interpolation", mode])
    assert cli.main(args + ["--plan-only"]) == 0
    plan = json.loads(capsys.readouterr().out.splitlines()[0])
    assert cli.main(args) == 0
    assert plan == json.loads(capsys.readouterr().out.splitlines()[0])
    meta = json.loads((out / "surface.json").read_text())
    assert meta["normal_interpolation"] == (mode or "nearest")
    assert meta["flip_normals"] is plan["flip_normals"] is True
    layers = io.open_surface(out).read()
    np.testing.assert_array_equal(layers[:, 3, 3], [7, 8, 9])
    np.testing.assert_array_equal(layers[:, 0, 0], [7, 8, 9] if mode == "linear" else [0, 0, 0])


@pytest.mark.parametrize("rows, cols", [([], [1]), ([1], []), ([], [])])
def test_empty_grid(rows, cols):
    points, normals = sample(np.ones((3, 3, 3), np.float32), rows, cols)
    assert normals.shape == points.shape == (len(rows), len(cols), 3)


def test_interior_hole_with_finite_neighbors():
    y, x = np.mgrid[:5, :5].astype(np.float32)
    p = np.stack([x, y, np.ones_like(x)], -1)
    p[2, 2] = np.nan
    points, normals = sample(p, [1.5, 2.5], [0.5, 1.5, 2.5, 3.5])
    assert np.isnan(points[:, 1:3]).all()
    assert np.isnan(normals[:, 1:3]).all()
    assert np.isfinite(normals[:, [0, 3]]).all()
