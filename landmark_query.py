"""Resolve raw PHerc0343 locations with two projected maps and explicit refusals."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from atlas_render import geometry
from local_source import checked

ROOT = Path(__file__).resolve().parent / "results" / "landmark"
# These pins are for the published map only. Only numeric, pickle-free arrays are loaded.
MAP_PIN = "885e9684471d4a0e395e20dc4b833dd9f6c47fc7ce3c91e3fff592f80dc98295"
CELLS_PIN = "70d8f9f35a10fa14d6130fccdbfc9e70f08e61255d0c3cee45a5cc3060a149ad"
DENSE_PIN = "0e5be2c0226b7530cca52b3b1445f281a1b8fa6dd0b8faeeb749dd93eb45b696"
OFFSETS = np.array([[[0, 0], [0, 1], [1, 1]], [[0, 0], [1, 0], [1, 1]]])
CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def coordinates(grid, rc, *, far_diagonal=False, cell=None):
    """Evaluate NW–SE, or NE–SW on the reference, inside one complete quad."""
    y, x = rc
    r, c = map(int, np.floor(rc) if cell is None else cell)
    if not (0 <= r < grid.shape[0] - 1 and 0 <= c < grid.shape[1] - 1):
        return None
    q = grid[r : r + 2, c : c + 2].astype(float).reshape(4, -1)
    if np.any(q < 0) or not np.isfinite(q).all():
        return None
    i, j = y - r, x - c
    if min(i, j, 1 - i, 1 - j) < -1e-8:
        return None
    if far_diagonal:
        b = max(i + j - 1, 0.0)
    else:
        b = min(i, j)
    return np.array([1 - i - j + b, j - b, i - b, b]) @ q


class Inverse:
    """All usable projected triangles, including those outside the clipped region."""

    def __init__(self, projection):
        good = np.isfinite(projection).all(-1)
        cells = np.argwhere(
            np.lib.stride_tricks.sliding_window_view(good, (2, 2)).all((2, 3))
        )
        nodes = (cells[:, None, None, :] + OFFSETS).reshape(-1, 3, 2)
        uv = projection[tuple(nodes.transpose(2, 0, 1))]
        span = np.max(np.linalg.norm(np.roll(uv, -1, axis=1) - uv, axis=2), axis=1)
        ds = uv[:, 1:] - uv[:, :1]
        keep = (span <= 3) & (np.abs(np.linalg.det(ds)) >= 1e-8)
        self.nodes = nodes[keep]
        self.edges = np.linalg.inv(ds[keep])
        self.origins = uv[keep, 0]
        self.centroid = cKDTree(uv[keep].mean(axis=1))
        # With edges <= 3, every point of a triangle is <= 2 from its centroid.

    def hits(self, raw_rc):
        candidates = np.asarray(
            self.centroid.query_ball_point(raw_rc, 2.00000001), dtype=int
        )
        ab = np.einsum(
            "ni,nij->nj", raw_rc - self.origins[candidates], self.edges[candidates]
        )
        weights = np.column_stack((1 - ab.sum(1), ab))
        live = (weights >= -1e-10).all(1)
        triangles = self.nodes[candidates[live]]
        if not len(triangles):
            return None, set()
        values = np.einsum("ni,nij->nj", weights[live], triangles)
        if np.max(np.ptp(values, axis=0)) > 1e-6:
            return None, None
        return values.mean(0), set(map(tuple, triangles[:, 0].tolist()))


def invert(pair, allowed, raw_rc):
    matches = [screen.hits(raw_rc) for screen in pair]
    if any(cells is None for _, cells in matches):
        return "ambiguous", None, None
    if any(value is None for value, _ in matches):
        return "unmapped", None, None
    (a, sa), (b, sb) = matches
    if np.max(np.abs(a - b)) > 0.1:
        return "diagonals_disagree", None, None
    common = sa & sb & allowed
    if not common:
        return "no_shared_accepted_cell", None, None
    return "ok", (a + b) * 0.5, min(common)


class Lookup:
    def __init__(self):
        self.doc = json.loads(checked(ROOT / "cells.json", CELLS_PIN))
        with np.load(
            io.BytesIO(checked(ROOT / "map.npz", MAP_PIN)), allow_pickle=False
        ) as arrays:
            self.uv = arrays["winner_rc"]
            accepted = arrays["accepted"]
        if accepted.tolist() != self.doc["accepted"]:
            raise ValueError("Inconsistent cell lists")
        dense = json.loads(checked(ROOT / "dense.json", DENSE_PIN))
        self.failures = {
            (item["box"], *item["origin"]): item["failed"] for item in dense["rows"]
        }
        self.grids, self.mask = geometry("PHerc0343")
        self.maps = [Inverse(self.uv[:, :, d]) for d in (0, 1)]
        self.cells = {record["id"]: set() for record in self.doc["boxes"]}
        for r, c, box in self.doc["accepted"]:
            if not self.mask[r, c]:
                raise ValueError("Cell outside clipped grid")
            self.cells[box].add((r, c))

    def locate(self, box, x, y, *, strict=False):
        if (
            type(box) is not int
            or box not in self.cells
            or not np.isfinite([x, y]).all()
        ):
            raise ValueError("Expect a box from 1 to 18 and finite raw X,Y")
        left, top, right, bottom = self.doc["boxes"][box - 1]["raw_xyxy"]
        if not (left <= x <= right and top <= y <= bottom):
            return {"status": "outside_box"}
        if not self.cells[box]:
            return {"status": "no_supported_cells"}
        status, rc, cell = invert(self.maps, self.cells[box], np.array([y, x]) / 20.0)
        if status != "ok":
            return {"status": status}
        failure = self.failures[(box, *cell)]
        detail = {
            "nw_se_failed": failure[0],
            "ne_sw_failed": failure[1],
            "samples_each": 400,
            "passes": not any(failure),
        }
        if strict and any(failure):
            return {"status": "failed_dense_check", "dense": detail}
        pts = {}
        for name, grid in self.grids.items():
            if name == "identity":
                continue
            xyz = coordinates(grid, rc, cell=cell)
            if xyz is None:
                raise ValueError("Unexpected geometry at accepted point")
            pts[name] = xyz.tolist()
        return {
            "status": "ok",
            "dense": detail,
            "catalog_rc": rc.tolist(),
            "cell": list(cell),
            "historical_xyz": pts.pop("source"),
            "december_xyz": pts,
        }

    def affine(self):
        """Comparison only. Single fit across the union of accepted corners."""
        unique = sorted(set.union(*self.cells.values()))
        target = np.unique(
            (np.asarray(unique)[:, None] + CORNERS).reshape(-1, 2), axis=0
        )
        ref = self.uv[tuple(target.T)].mean(1)
        return np.linalg.lstsq(np.c_[ref, np.ones(len(ref))], target, rcond=None)[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("box", type=int, choices=range(1, 19), metavar="BOX")
    cli.add_argument("x", type=float, help="Raw X on the author's uncropped grid")
    cli.add_argument("y", type=float, help="Raw Y on the author's uncropped grid")
    cli.add_argument(
        "--strict",
        action="store_true",
        help="Also require all 400 interior checks on both triangulations",
    )
    args = cli.parse_args()
    lookup = Lookup()
    try:
        result = lookup.locate(args.box, args.x, args.y, strict=args.strict)
    except ValueError as error:
        cli.error(str(error))
    print(
        json.dumps(
            {
                "sample": "PHerc0343",
                "segment": lookup.doc["segment"],
                "historical": lookup.doc["source"],
                "december": lookup.doc["target"],
                "box": args.box,
                "raw_xy": [args.x, args.y],
                **result,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
