"""Check the published comparison and our maps at 760 more mesh sites."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256

import numpy as np
from bundle_sources import EXTRA, download
from ct import Volume
from expand_measure import OUTPUT, extra_catalog, public_reference
from field_test import (
    CLEARANCE,
    MAX_COMPONENT,
    OUT,
    PER_SEGMENT,
    SEED,
    measure,
    read_ct,
    verify_observations,
    write,
)
from mesh import CACHE, load_grid, project, valid_mask
from scipy.spatial import Delaunay, cKDTree


def plan(sample):
    reg = json.loads((OUTPUT / (sample + ".json")).read_text())
    ref = public_reference(sample)
    tree = cKDTree([p["old_xyz"] for p in reg["points"]] + ref["fixed_landmarks"])
    records = download(
        {
            k: v
            for k, v in json.loads(EXTRA.read_text()).items()
            if k.startswith(sample + "/")
        }
    )
    rng = np.random.default_rng(SEED + int(sample[5:], 16))
    observed = set()
    rows = []
    dims = np.minimum(reg["source_shape_zyx"], reg["target_shape_zyx"])[::-1]
    hull = Delaunay(
        np.array([p["old_xyz"] for p in reg["points"] if p["used_for_fit"]])
    )
    for key in sorted(records):
        grid, _ = load_grid(CACHE / key)
        # Every sampled vertex lies in the central 20-voxel cube of its 64-cube.
        eligible = valid_mask(grid) & (np.abs(grid % 64 - 31.5) <= MAX_COMPONENT).all(
            -1
        )
        pos = np.argwhere(eligible)
        found = 0
        for i in rng.permutation(len(pos)):
            rc = pos[i]
            p = grid[tuple(rc)].astype(float)
            cell = (p // 64).astype(int)
            if np.any(cell < [0, 0, 1]) or np.any((cell + [1, 1, 2]) * 64 > dims):
                continue
            if tree.query(cell * 64 + 31.5)[0] <= CLEARANCE:
                continue
            x, y, z = map(int, cell)
            if (x, y, z) in observed:
                continue
            observed.update((x, y, z + j) for j in range(-2, 3))
            rows.append(
                dict(
                    segment=key.split("/")[1],
                    uv_row_col=rc.tolist(),
                    xyz=p.tolist(),
                    block_zyx=[z, y, x],
                    inside_fit_hull=bool(hull.find_simplex(p) >= 0),
                )
            )
            found += 1
            if found == PER_SEGMENT:
                break
        if found != PER_SEGMENT:
            raise ValueError(f"Not enough eligible locations on {key}")
    return dict(
        sample=sample,
        source=reg["old_id"],
        target=reg["new_id"],
        seed=SEED + int(sample[5:], 16),
        selection={"method": reg["selected_model"]},
        sites=rows,
    )


def run(sample, workers, prefetch):
    path = OUT / (sample + "-plan.json")
    data = plan(sample)
    write(path, data)
    rows = data["sites"]
    with extra_catalog():
        old, new = [Volume(sample, data[key]) for key in ("source", "target")]
    if prefetch:

        def preload(row):
            read_ct(old, new, row)

        task = preload
    else:
        from transfer import mapping

        reg, model, selected = mapping(sample)
        ref = public_reference(sample)
        inverse = np.linalg.inv(
            np.vstack((ref["transformation_matrix"], [0, 0, 0, 1]))
        )[:3]
        pts = np.asarray([r["xyz"] for r in rows])
        maps = dict(
            unchanged=pts,
            reference=project(pts, inverse),
            affine=project(pts, reg["matrix"]),
            selected=selected(pts),
        )
        for i, r in enumerate(rows):
            r["mapped"] = {k: v[i] for k, v in maps.items()}
        task = partial(measure, old, new)
    result = []
    with ThreadPoolExecutor(workers) as pool:
        for row in pool.map(task, rows):
            result.append(row)
            if len(result) % 100 == 0:
                print(sample, len(result), "of", len(rows), flush=True)
    if not prefetch:
        doc = dict(
            plan_sha256=sha256(path.read_bytes()).hexdigest(),
            method=model,
            observations=result,
        )
        out = OUT / (sample + "-ct.json")
        if out.exists():
            prior = json.loads(out.read_text())
            verify_observations(prior, doc)
            print("Pinned CT observations verified", sample, flush=True)
        else:
            write(out, doc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", choices=["PHerc1447", "PHerc0211"])
    ap.add_argument(
        "--prefetch", action="store_true", help="Plan and populate the CT cache only."
    )
    ap.add_argument("--workers", type=int, default=3, choices=range(1, 9))
    args = ap.parse_args()
    for name in [args.sample] if args.sample else ["PHerc0211", "PHerc1447"]:
        run(name, args.workers, args.prefetch)
