"""Independent, segment-balanced validation on newly sampled CT windows.

Freeze source locations and fold choices with --plan before --measure. Measuring
never uses a candidate map to find the CT correspondence. Verifies the native
source and destination data against published hashes on subsequent runs.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256

import numpy as np
from ct import Volume
from mesh import CACHE, PAIRS, RESULTS, fetch, load_grid, read_registration, valid_mask
from probes import ncc
from register import match
from scipy.ndimage import map_coordinates
from scipy.spatial import Delaunay, cKDTree
from selection import choose, predictors

OUT = RESULTS / "validation"
SEED = 78390213
PER_SEGMENT = 40
CLEARANCE = 320
RADIUS = 9
MAX_COMPONENT = 10
OFFSET = np.moveaxis(
    np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1], 0, -1
)


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    s = json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
    if path.exists() and path.read_text() != s:
        raise ValueError(
            f"Difference from pinned record {path}. Use a fresh output directory for a new experiment."
        )
    path.write_text(s)


def prior_centers(sample):
    rows = []
    for file, key in [
        (sample, "points"),
        ("refinement-" + sample, "points"),
        ("mesh-probes-" + sample, "probes"),
    ]:
        rows.extend(json.loads((RESULTS / (file + ".json")).read_text())[key])
    return np.array([p["old_xyz"] for p in rows])


def plan(sample):
    reg = read_registration(sample)
    if round(reg["coarse_shift_z"] / 64) != 0:
        raise ValueError(
            "This holdout code assumes these scans have zero whole-chunk offset"
        )
    tree = cKDTree(prior_centers(sample))
    rng = np.random.default_rng(SEED + int(sample[5:], 16))
    observed = set()
    rows = []
    dims = np.minimum(reg["source_shape_zyx"], reg["target_shape_zyx"])[::-1]
    hull = Delaunay(
        np.array([p["old_xyz"] for p in reg["points"] if p["used_for_fit"]])
    )
    for key in sorted(fetch([sample])):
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
        selection=choose(reg),
        sites=rows,
    )


def read_ct(old, new, row):
    idx = tuple(row["block_zyx"])
    a = old.chunk(idx)
    b = new.box((np.array(idx) - [1, 0, 0]) * 64, (192, 64, 64))
    return a, b


def sample_cube(block, p):
    grid = OFFSET + p
    if np.any(grid < 0) or np.any(grid > np.array(block.shape) - 1):
        return None
    return map_coordinates(
        block, np.moveaxis(grid, -1, 0), order=1, output=np.float32, prefilter=False
    )


def measure(old, new, row):
    # Use in-memory copies of exactly the bytes that get hashed.
    a, b = read_ct(old, new, row)

    class Source:
        def chunk(self, idx):
            return a

    class Target:
        def box(self, origin, shape):
            return b

    idx = np.array(row["block_zyx"])
    p = match(Source(), Target(), 0, ("field", tuple(idx)))
    origin = idx * 64
    source = sample_cube(a, np.array(row["xyz"])[::-1] - origin)
    scores = {}
    for name, xyz in row["mapped"].items():
        target = sample_cube(b, np.asarray(xyz)[::-1] - origin + [64, 0, 0])
        scores[name] = None if target is None else ncc(source, target)
    return dict(
        block_zyx=row["block_zyx"],
        match_xyz=p["new_xyz"],
        peak=p["peak_ncc"],
        boundary=p["boundary_peak"],
        reliable=p["reliable"],
        texture=scores,
        source_sha256=sha256(a).hexdigest(),
        target_sha256=sha256(b).hexdigest(),
    )


def verify_observations(prior, doc):
    """Compare both input identity and derived values on replay."""
    if prior["plan_sha256"] != doc["plan_sha256"] or prior.get("method") != doc.get(
        "method"
    ):
        raise ValueError("Different measurement plan or map")
    for x, y in zip(prior["observations"], doc["observations"], strict=True):
        if any(
            x[k] != y[k]
            for k in (
                "source_sha256",
                "target_sha256",
                "block_zyx",
                "reliable",
                "boundary",
            )
        ):
            raise ValueError("CT data or quality flag mismatch")
        np.testing.assert_allclose(x["match_xyz"], y["match_xyz"], atol=1e-3, rtol=0)
        np.testing.assert_allclose(x["peak"], y["peak"], atol=1e-5, rtol=0)
        if x["texture"].keys() != y["texture"].keys():
            raise ValueError("Texture model mismatch")
        for k, v in x["texture"].items():
            w = y["texture"][k]
            if v is None or w is None:
                if v is not w:
                    raise ValueError("Texture availability mismatch")
            else:
                np.testing.assert_allclose(v, w, atol=1e-5, rtol=0)


def run(sample, workers):
    path = OUT / (sample + "-plan.json")
    data = json.loads(path.read_text())
    reg = read_registration(sample)
    if data["selection"]["method"] != choose(reg)["method"]:
        raise ValueError("Choice changed")
    models = predictors(reg)
    pts = np.array([s["xyz"] for s in data["sites"]])
    for site in data["sites"]:
        site["mapped"] = {}
    for name, f in models.items():
        for site, q in zip(data["sites"], f(pts)):
            site["mapped"][name] = q
    old, new = [Volume(sample, s) for s in PAIRS[sample]]
    result = []
    with ThreadPoolExecutor(workers) as pool:
        for row in pool.map(partial(measure, old, new), data["sites"]):
            result.append(row)
            if len(result) % 100 == 0:
                print(sample, len(result), "of", len(pts), flush=True)
    doc = dict(plan_sha256=sha256(path.read_bytes()).hexdigest(), observations=result)
    out = OUT / (sample + "-ct.json")
    if out.exists():
        prior = json.loads(out.read_text())
        verify_observations(prior, doc)
        print("Pinned CT observations verified", sample, flush=True)
    else:
        write(out, doc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--sample", choices=list(PAIRS))
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    samples = [args.sample] if args.sample else list(PAIRS)
    if not args.plan and not args.measure:
        ap.error("Specify --plan or --measure")
    if args.plan:
        for name in samples:
            record = plan(name)
            path = OUT / (name + "-plan.json")
            if path.exists():
                before = json.loads(path.read_text())
                if (
                    before["sites"] != record["sites"]
                    or before["selection"]["method"] != record["selection"]["method"]
                ):
                    raise ValueError("Plan mismatch")
            else:
                write(path, record)
            print(
                name,
                len(record["sites"]),
                record["selection"]["method"],
                sha256(path.read_bytes()).hexdigest(),
                flush=True,
            )
    if args.measure:
        for name in samples:
            run(name, args.workers)
