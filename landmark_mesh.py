# SPDX-License-Identifier: MIT
"""Closest points on a gridded 3D surface with two explicit cell triangulations."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.linalg import norm
from scipy.spatial import cKDTree

TIE = 1e-9  # in scan voxels
NEAR = 1.0  # extra radius for an alternative branch, in voxels
FAR = 2.0  # branch separation in grid intervals
OFFSETS = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=int)
SPLITS = (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3)))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_vertices(xyz):
    """Validate an XYZ grid with the exact TIFXYZ (-1, -1, -1) hole convention."""
    a = np.asarray(xyz)
    require(
        a.ndim == 3 and a.shape[-1] == 3 and min(a.shape[:2]) >= 2,
        "Expected H × W × XYZ",
    )
    valid = (a >= 0).all(-1)
    require(np.isfinite(a).all() and (a[~valid] == -1).all(), "Invalid vertex or hole")
    return valid


def complete(valid):
    return valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, 1:] & valid[1:, :-1]


def corners(origin):
    """Control indices of each cell in top-left, top-right, bottom-right, bottom-left order."""
    rc = origin[:, None, :] + OFFSETS
    return rc[..., 0], rc[..., 1]


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def closest(p, triangles):
    """Closest point in each closed triangle for its paired point. Return distance and barycentrics."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v, q = b - a, c - a, p - a
    aa, ab, bb, qa, qb = dot(u, u), dot(u, v), dot(v, v), dot(q, u), dot(q, v)
    det = aa * bb - ab * ab
    require((det > 1e-12).all(), "Degenerate triangle")
    x, y = (bb * qa - ab * qb) / det, (aa * qb - ab * qa) / det
    weights = np.stack((1 - x - y, x, y), axis=1)
    residual = q - u * x[:, None] - v * y[:, None]
    best = np.where((weights >= 0).all(1), dot(residual, residual), np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        edge = triangles[:, j] - triangles[:, i]
        offset = p - triangles[:, i]
        t = np.clip(dot(edge, offset) / dot(edge, edge), 0, 1)
        d = offset - edge * t[:, None]
        sq = dot(d, d)
        replace = sq < best
        weights[replace] = 0
        weights[replace, i] = 1 - t[replace]
        weights[replace, j] = t[replace]
        best[replace] = sq[replace]
    return np.sqrt(best), weights


class Projection(NamedTuple):
    # All arrays have leading dimensions [query, diagonal].
    rc: np.ndarray
    xyz: np.ndarray
    distance: np.ndarray
    ambiguous: np.ndarray


class Mesh:
    """Complete cells only. The broad phase cannot skip a near triangle."""

    def __init__(self, xyz):
        valid = valid_vertices(xyz)
        self.cells = np.argwhere(complete(valid))
        require(len(self.cells) > 0, "No complete cell")
        r, c = corners(self.cells)
        self.xyz = np.asarray(xyz, dtype=float)[r, c]
        self.rc = np.stack((r, c), axis=-1)
        self.lo, self.hi = self.xyz.min(1), self.xyz.max(1)
        center = self.xyz.mean(1)
        self.tree = cKDTree(center)
        self.radius = float(norm(self.xyz - center[:, None], axis=2).max())
        # Every cell must also permit the alternative triangulation.
        for split in SPLITS:
            for i, j, k in split:
                u, v = self.xyz[:, j] - self.xyz[:, i], self.xyz[:, k] - self.xyz[:, i]
                require(
                    (dot(u, u) * dot(v, v) - dot(u, v) ** 2 > 1e-12).all(),
                    "Degenerate triangle",
                )

    def candidates(self, p):
        # A real corner of the nearest-centroid cell gives an attainable
        # distance. Every candidate point is inside its cell's enclosing
        # sphere and axis-aligned box. Pad by the ambiguity band in both tests.
        _, cell = self.tree.query(p)
        bound = norm(p[:, None] - self.xyz[cell], axis=2).min(1) + NEAR + 1e-7
        groups = self.tree.query_ball_point(p, bound + self.radius, return_sorted=True)
        src = np.repeat(np.arange(len(p)), [len(x) for x in groups])
        dst = np.concatenate(groups)
        sep = np.maximum(0, np.maximum(self.lo[dst] - p[src], p[src] - self.hi[dst]))
        keep = dot(sep, sep) <= bound[src] ** 2
        return src[keep], dst[keep]

    def batch(self, p):
        src, dst = self.candidates(p)
        idx = np.repeat(src, 2)
        first = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
        require(len(first) == len(p), "Incomplete candidate search")
        for split in SPLITS:
            tri = self.xyz[dst][:, split].reshape(-1, 3, 3)
            uv = self.rc[dst][:, split].reshape(-1, 3, 2)
            dist, w = closest(p[idx], tri)
            best = np.minimum.reduceat(dist, first)
            # Candidate order is source, row-major cell, triangle number.
            hit = np.where(dist <= best[idx] + TIE, np.arange(len(idx)), len(idx))
            take = np.minimum.reduceat(hit, first)
            rc = np.einsum("ij,ijk->ik", w, uv)
            xyz = np.einsum("ij,ijk->ik", w[take], tri[take])
            near = dist <= best[idx] + NEAR + TIE
            other = norm(rc - rc[take][idx], axis=1) >= FAR
            yield Projection(
                rc[take], xyz, dist[take], np.logical_or.reduceat(near & other, first)
            )

    def project(self, p, *, batch=512):
        """Closest surface point, row and column, separation and branch flag for both splits."""
        a = np.asarray(p, dtype=float)
        require(
            a.ndim == 2 and a.shape[1] == 3 and np.isfinite(a).all() and batch >= 1,
            "Expected finite XYZ queries and a positive batch size",
        )
        out = Projection(
            *(
                np.empty((len(a), 2, *tail), dtype=dtype)
                for tail, dtype in (
                    ((2,), float),
                    ((3,), float),
                    ((), float),
                    ((), bool),
                )
            )
        )
        for start in range(0, len(a), batch):
            sl = slice(start, start + batch)
            for k, item in enumerate(self.batch(a[sl])):
                for dst, value in zip(out, item, strict=True):
                    dst[sl, k] = value
        return out
