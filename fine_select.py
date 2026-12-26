# SPDX-License-Identifier: MIT
"""Reconstruct both PHerc0343P draws using meshes and registration metadata only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist, pdist

import atlas_render as ar
from fine_compare import RATIO, ROOT, SAMPLE, bounds, load, mesh, points, require
from fine_reader import BASE, HEADER, PREFIX, SHAPE, prepare
from local_source import checked

PIN = "128fae51235a6120f5f50b6f6b6b8af9395c0095d0e37d9da771e0fdb6b56655"
SALT = b"PHerc0343P:20250904233748:r2:crop:01:"


def metadata(originals=None):
    """Optional local cross-check against the two unmodified public JSON files."""
    data = json.loads(checked(ROOT / "selection.json", PIN))
    if originals is None:
        return data
    files = {}
    for name, (url, size, pin) in data["sources"].items():
        require(
            url.startswith(BASE + SAMPLE + "/transforms/"), "Unexpected metadata source"
        )
        source = originals / name
        require(source.stat().st_size == size, "Wrong metadata file size")
        files[name] = json.loads(checked(source, pin))
    require(
        files["r2-transform.json"]["deformation"]["control_points"]
        == data["control_points"],
        "Registration controls differ",
    )
    review = [
        {
            "id": p["id"],
            "origin_zyx": p["origin_zyx"],
            "centre_zyx": p["centre_zyx"],
            "accepted": (p.get("answer") or {}).get("answer") == "lines-up",
        }
        for p in files["r2-holdout.json"]["patches"]
    ]
    require(review == data["review"], "Screening records differ")
    return data


def rank(i):
    """Order by salted zero-based atlas cell index, before reading CT."""
    return hashlib.sha256(SALT + str(i).encode("ascii")).digest()


def historical_geometry(source, mask, meta):
    r, c = np.nonzero(mask)
    rc = np.column_stack((r, c))
    corners = np.stack(
        [source[r + i, c + j] for i, j in ((0, 0), (0, 1), (1, 1), (1, 0))], axis=1
    ).astype(float)
    mid = (corners[:, 0] + corners[:, 2]) / 2
    fit = np.asarray(meta["control_points"], dtype=float)
    centers = np.asarray([v["origin_zyx"][::-1] for v in meta["review"]]) + 64
    require(
        fit.shape == (186, 3) and centers.shape == (60, 3),
        "Unexpected registration size",
    )
    # The original draw used Delaunay membership. Test its equivalent half-spaces.
    faces = ConvexHull(fit).equations
    inside = np.ones(len(rc), bool)
    for xyz in corners.swapaxes(0, 1):
        inside &= np.max(xyz @ faces[:, :3].T + faces[:, 3], axis=1) <= 1e-9
    df = cdist(mid, fit).min(axis=1)
    dr = cdist(mid, centers, "chebyshev").min(axis=1)
    return rc, corners, mid, inside, df, dr


def choose_pilot(patches, corners, mid):
    """One complete cell per accepted patch, breaking midpoint ties in row-major order."""
    for patch in patches:
        if not patch["accepted"]:
            continue
        origin = np.array(patch["origin_zyx"][::-1])
        center = np.array(patch["centre_zyx"][::-1])
        idx = np.flatnonzero(
            ((corners >= origin) & (corners < origin + 128)).all((1, 2))
        )
        if len(idx):
            distance = np.linalg.norm(mid[idx] - center, axis=1)
            best = np.argmin(distance)
            yield patch["id"], int(idx[best]), len(idx), float(distance[best])


def strata(rc, eligible):
    """Eight equal-count row bands, then twelve approximately equal-count column bins."""
    for band in np.array_split(np.flatnonzero(eligible), 8):
        order = np.lexsort((rc[band, 0], rc[band, 1]))
        for group in np.array_split(band[order], 12):
            yield sorted(group.tolist(), key=rank)


def addresses(basis, i):
    lo, hi = bounds(points(basis, i, scale=RATIO), 4)
    require(
        np.all(np.array(lo) >= 0) and np.all(np.array(hi) <= SHAPE),
        "Truncated fine box",
    )
    return {tuple(q) for q in prepare([(lo, hi)])["chunks_zyx"]}


def same_row(row, ref):
    if set(row) != set(ref):
        return False
    return all(
        abs(v - ref[k]) <= 1e-9 if isinstance(v, float) else v == ref[k]
        for k, v in row.items()
    )


def verify(originals=None):
    spec = load()
    inputs = metadata(originals)
    studies = inputs["studies"]
    grids, mask = ar.geometry(SAMPLE)
    basis = ar.triangles(mesh(spec), mask)
    rc, corners, mid, inside, df, dr = historical_geometry(
        grids["source"], mask, inputs
    )
    used = set()
    prior = []
    pilot = []
    for name, i, n, distance in choose_pilot(inputs["review"], corners, mid):
        prior.append(i)
        used.update(addresses(basis, i))
        pilot.append(
            {
                "id": name,
                "cell_rc": rc[i].tolist(),
                "candidates": n,
                "offset_vox": distance,
                "all_corners_inside_fit": bool(inside[i]),
            }
        )
    require(
        len(set(prior)) == len(pilot) == 9 and len(used) == studies["pilot"]["chunks"],
        "Pilot plan changed",
    )
    excluded = used.copy()
    clear = inside & (df >= 64)
    eligible = clear & (dr >= 128)
    rejected = {"near": 0, "overlap": 0}
    spatial = []
    selected = []
    for no, group in enumerate(strata(rc, eligible)):
        for i in group:
            nearest = float(
                np.linalg.norm(mid[prior + selected] - mid[i], axis=1).min()
            )
            if nearest < 112:
                rejected["near"] += 1
                continue
            keys = addresses(basis, i)
            if used & keys:
                rejected["overlap"] += 1
                continue
            used.update(keys)
            selected.append(i)
            spatial.append(
                {
                    "id": f"b{no // 12 + 1:02}-{no % 12 + 1:02}",
                    "cell_rc": rc[i].tolist(),
                    "group_size": len(group),
                    "hull": True,
                    "fit_distance": float(df[i]),
                    "reserved_box_center_Linf": float(dr[i]),
                    "prior_distance": nearest,
                    "chunks": len(keys),
                }
            )
            break
        else:
            raise ValueError(f"No eligible cell in group {no + 1}")
    require(len(spatial) == 96, "Incomplete spatial draw")
    count = len(used - excluded)
    require(
        count == sum(p["chunks"] for p in spatial) == studies["spatial"]["chunks"],
        "Repeated spatial chunks",
    )
    addresses_used = {PREFIX + "/".join(map(str, key)) for key in used}
    require(
        addresses_used | {HEADER} == set(spec["sources"]),
        "Source ledger differs from the full draw",
    )
    census = {
        "complete": len(rc),
        "all_inside_hull": int(inside.sum()),
        "away_from_controls": int(clear.sum()),
        "eligible": int(eligible.sum()),
        "separation_rejections": rejected,
        "min_distance": float(pdist(mid[selected]).min()),
    }
    require(same_row(census, studies["spatial"]["census"]), "Selection counts differ")
    for name, rows in (("pilot", pilot), ("spatial", spatial)):
        for row, want, rec in zip(
            rows, studies[name]["rows"], spec["samples"][name], strict=True
        ):
            require(
                same_row(row, want)
                and all(row[k] == rec[k] for k in ("id", "cell_rc")),
                "Cell choice or geometry changed",
            )
    return {
        "pilot": len(pilot),
        "spatial": len(spatial),
        "pilot_chunks": len(excluded),
        "spatial_chunks": count,
        "spatial_overlap": 0,
        "census": census,
        "original_json_verified": originals is not None,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Check every roster row and all input addresses (default).",
    )
    cli.add_argument(
        "--metadata",
        type=Path,
        metavar="DIR",
        help="Also authenticate original r2-transform.json and r2-holdout.json in DIR.",
    )
    args = cli.parse_args()
    try:
        print(
            json.dumps(verify(args.metadata), indent=2, sort_keys=True, allow_nan=False)
        )
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
