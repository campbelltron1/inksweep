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
