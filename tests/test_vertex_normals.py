"""Bound scratch space for mesh normals without changing the stencil at block edges."""
import numpy as np
import pytest

from inksweep import render


@pytest.mark.parametrize("shape", [(1, 8), (8, 2), (3, 3), (513, 719), (5, 65539)])
def test_vertex_normals_match_whole_mesh(monkeypatch, shape):
    p = np.random.default_rng(17).normal(size=(*shape, 3)).astype(np.float32)[:, ::-1]
    p[::13, ::17] = np.nan
    p.flags.writeable = False
    expected = np.full_like(p, np.nan)
    expected[1:-1, 1:-1] = np.cross(p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1])

    cross = np.cross

    def bounded_cross(x, y):
        assert x.size == y.size <= 3 * max(65536, shape[1] - 2)
        return cross(x, y)

    monkeypatch.setattr(np, "cross", bounded_cross)
    actual = render.vertex_normals(p)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_sample_normals_match_dense_grid(monkeypatch):
    p = np.random.default_rng(19).normal(size=(7, 11, 3)).astype(np.float32)
    p[2, 4] = np.nan
    n = render.vertex_normals(p)
    rows = np.array([9, 3, 6, -1, 10])
    cols = np.arange(24, -1, -1)
    meshgrid = np.meshgrid

    def dense(*args, **kwargs):
        kwargs["sparse"] = False
        return meshgrid(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(np, "meshgrid", dense)
        expected = render.surface_at_pixels(p, n, rows, cols, 0.5)

    def check_size(*args, **kwargs):
        r, c = meshgrid(*args, **kwargs)
        assert (r.size, c.size) == (rows.size, cols.size)
        return r, c

    monkeypatch.setattr(np, "meshgrid", check_size)
    actual = render.surface_at_pixels(p, n, rows, cols, 0.5)
    for result, reference in zip(actual, expected):
        assert np.isfinite(result).any()
        np.testing.assert_array_equal(result, reference)
