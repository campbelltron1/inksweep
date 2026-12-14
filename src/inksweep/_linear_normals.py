"""Interpolate vertex directions on a tifxyz grid without a second full mesh."""
from __future__ import annotations

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.full_like(v, np.nan), where=(length > 0) & np.isfinite(length))


def _vertices(p, rows, cols):
    """Unit normals at selected nodes. Read neighbors from the original mesh across tile edges."""
    r, c = rows[:, None], cols
    centre = p[r, c]

    def tangent(before, after):
        # Missing neighbors (including the outer boundary) give a one-sided difference.
        lo = np.where(np.isfinite(before).all(-1, keepdims=True), before, centre)
        hi = np.where(np.isfinite(after).all(-1, keepdims=True), after, centre)
        return hi - lo

    dx = tangent(p[r, np.maximum(c - 1, 0)], p[r, np.minimum(c + 1, p.shape[1] - 1)])
    dy = tangent(p[np.maximum(r - 1, 0), c], p[np.minimum(r + 1, p.shape[0] - 1), c])
    normals = _unit(np.cross(dx, dy))
    # A missing node can itself have four finite neighbors.
    normals[~np.isfinite(centre).all(-1)] = np.nan
    return normals


def _indices(base):
    # On an upsampled surface many pixels share the same corners.
    nodes, indices = np.unique(np.stack([base, base + 1]), return_inverse=True)
    return nodes, indices.reshape(2, -1)


def _block(p, row, col, v, u):
    rows, (top, bottom) = _indices(row)
    cols, (left, right) = _indices(col)
    n = _vertices(p, rows, cols)
    top, bottom = top[:, None], bottom[:, None]
    u, v = u[None, :, None].astype(np.float32), v[:, None, None].astype(np.float32)
    upper = n[top, left] * (1 - u) + n[top, right] * u
    lower = n[bottom, left] * (1 - u) + n[bottom, right] * u
    normals = _unit(upper * (1 - v) + lower * v)

    # A fold can cancel a vertex tangent or the blend itself. Use the
    # bilinear patch's own tangents only where interpolation failed.
    i, j = np.nonzero(~np.isfinite(normals[..., 0]))
    if i.size:
        r, c = row[i], col[j]
        a, b = p[r, c], p[r, c + 1]
        d, e = p[r + 1, c], p[r + 1, c + 1]
        x, y = u[0, j], v[i, 0]
        du = (b - a) * (1 - y) + (e - d) * y
        dv = (d - a) * (1 - x) + (e - b) * x
        normals[i, j] = _unit(np.cross(du, dv))
    return normals


def interpolate(p, row, col, fr, fc):
    """Use the same cells and weights as the bilinear position sampler."""
    result = np.full((row.size, col.size, 3), np.nan, np.float32)
    if min(p.shape[:2]) < 2:
        return result
    # At most 128 x 128 samples and 256 x 256 distinct corners per block,
    # even for sparse, unordered input coordinates or very wide scanlines.
    for i in range(0, row.size, 128):
        r = slice(i, i + 128)
        for j in range(0, col.size, 128):
            c = slice(j, j + 128)
            result[r, c] = _block(p, row[r], col[c], fr[r], fc[c])
    return result
