"""Build or byte-check the standalone PHerc0814 survey viewer from local arrays."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "replica"
VIEWS = ("pooled", "previous", "unchanged", "axial", "affine", "smooth")
PLATES = ("previous", "unchanged", "smooth")
RADIUS = 24
SIDE = 2 * RADIUS
COUNT = 24


def section(grid, center):
    """Intersect valid triangles with z = center.z in 49-pixel XY image coordinates.

    As in cross_view.section, split each quad along its top-left to bottom-right
    diagonal. Integer XY pixel centers run from 0 to 48. The canvas clips lines.
    """
    if (
        grid.ndim != 3
        or grid.shape[2] != 3
        or center.shape != (3,)
        or not np.isfinite(grid).all()
        or not np.isfinite(center).all()
    ):
        raise ValueError("Expected a finite XYZ grid and center")
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
    triangles = np.stack([a, b, c, a, c, d], axis=-2).reshape(-1, 3, 3)
    triangles = triangles[(triangles >= 0).all(axis=(1, 2))].astype(float) - center
    nxt = np.roll(triangles, -1, axis=1)
    crosses = (triangles[..., 2] < 0) != (nxt[..., 2] < 0)
    p = triangles[crosses]
    dr = nxt[crosses] - p
    hits = (p[:, :2] - dr[:, :2] * p[:, 2:] / dr[:, 2:] + RADIUS).reshape(-1, 2, 2)
    intersects = (hits.min(axis=1) <= SIDE + 0.5) & (hits.max(axis=1) >= -0.5)
    return hits[intersects.all(axis=1)].round(4)


def check_center(grid, center, origin):
    """Reconstruct the previous or transferred XY camera from pooled UV."""
    start = np.asarray(origin) % 5
    last = (start + SIDE - 1) // 5
    nr, nc = last + 2
    if (
        grid.shape != (12, 12, 3)
        or not (grid[:nr, :nc] >= 0).all()
        or not (grid[nr:] == -1).all()
        or not (grid[:, nc:] == -1).all()
    ):
        raise ValueError("Invalid control lattice or padding")
    point = (start + RADIUS + 0.5) / 5
    r, c = np.floor(point).astype(int)
    v, u = point - [r, c]
    predicted = np.einsum(
        "i,j,ijk->k", [1 - v, v], [1 - u, u], grid[r : r + 2, c : c + 2]
    )
    if center.shape != (3,) or not np.allclose(predicted, center, atol=1e-7, rtol=0):
        raise ValueError("XY center differs from the pooled grid")


def encode(array):
    """Raw C-order uint8 values are sampled directly in JavaScript."""
    return base64.b64encode(array.tobytes()).decode("ascii")


def correlation(x, y):
    a, b = x.astype(float), y.astype(float)
    a -= a.mean()
    b -= b.mean()
    bottom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / bottom) if bottom > 1e-9 else None


def survey_data(root=ROOT):
    plan = json.loads((root / "survey.json").read_bytes())
    report = json.loads((root / "survey-ct.json").read_bytes())
    with np.load(root / "survey.npz", allow_pickle=False) as z:
        data = dict(z)
    keys = {"support", "origin_rc", *VIEWS}
    keys.update(f"{m}_{key}" for m in PLATES for key in ("grid", "center", "xy"))
    if set(data) != keys or report["arrays"] != {
        k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in data.items()
    }:
        raise ValueError("Survey arrays differ from the CT record")
    rows = plan["sites"]
    if (
        plan["side"] != SIDE
        or len(rows) != COUNT
        or data["origin_rc"].dtype != np.int32
        or data["origin_rc"].tolist() != [r["origin_rc"] for r in rows]
        or len({tuple(r["stratum"]) for r in rows}) != COUNT
        or data["support"].shape != (COUNT, SIDE, SIDE)
        or data["support"].dtype != np.bool_
        or not data["support"].all()
    ):
        raise ValueError("Unexpected survey selection or support")
    for m in VIEWS:
        if data[m].shape != (COUNT, 21, SIDE, SIDE) or data[m].dtype != np.uint8:
            raise ValueError("Invalid surface stack")
    for m in PLATES:
        xy = data[m + "_xy"]
        if xy.shape != (COUNT, SIDE + 1, SIDE + 1) or xy.dtype != np.uint8:
            raise ValueError("Invalid XY plane")
    records = []
    for i, (row, obs, used) in enumerate(
        zip(rows, report["sites"], report["positions"], strict=True)
    ):
        origin = row["origin_rc"]
        stratum = ((np.asarray(origin) + RADIUS) * 8 // [2130, 3455]).tolist()
        if (
            obs["origin_rc"] != origin
            or obs["supported"] != SIDE**2
            or stratum != row["stratum"]
            or any(c < 0 or c >= 8 for c in stratum)
            or not used
            or not set(map(tuple, used)) <= set(map(tuple, row["footprint_zyx"]))
        ):
            raise ValueError("Mismatched CT site, support or footprint")
        for ref in ("previous", "pooled"):
            for m in VIEWS:
                value = correlation(data[ref][i], data[m][i])
                recorded = obs["ncc"][ref][m]
                if (value is None) != (recorded is None) or (
                    value is not None and not abs(recorded - value) < 1e-7
                ):
                    raise ValueError("Published correlation differs from the stacks")
        xy = {}
        for m in PLATES:
            center, grid = data[m + "_center"][i], data[m + "_grid"][i]
            check_center(grid, center, origin)
            xy[m] = {
                "image": encode(data[m + "_xy"][i]),
                "xyz": center.tolist(),
                "lines": section(grid, center).tolist(),
            }
        records.append(
            {
                "origin": origin,
                "stratum": stratum,
                "ncc": obs["ncc"],
                "xy": xy,
                "stacks": {m: encode(data[m][i]) for m in VIEWS},
            }
        )
    return records


def build(root=ROOT):
    payload = json.dumps(survey_data(root), separators=(",", ":"), allow_nan=False)
    template = (
        Path(__file__).with_name("replica_view.html.in").read_text(encoding="utf8")
    )
    marker = "/*SURVEY*/[]"
    if template.count(marker) != 1:
        raise ValueError("Missing viewer insertion point")
    return template.replace(marker, payload.replace("<", r"\u003c")).encode("utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT, help="Survey input directory"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT, help="Directory for review.html"
    )
    parser.add_argument("--verify", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    html = build(args.source)
    path = args.out / "review.html"
    if args.verify:
        if path.read_bytes() != html:
            raise ValueError("Changed offline review")
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as fp:
            fp.write(html)
    print(COUNT, "survey sites,", len(html), "bytes,", hashlib.sha256(html).hexdigest())


if __name__ == "__main__":
    main()
