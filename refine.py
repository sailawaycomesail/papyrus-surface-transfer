"""Optional smooth registration for TIFXYZ geometry, with a second test split.

The primary affine is the interoperable result. Here we also ask whether slowly
varying scanner distortion can be predicted from the same training patches.
The 72 additional check locations per scroll come from 12 intervening heights.
They are never fit or used to select the smoothing parameter.
"""

from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import numpy as np
from scipy.interpolate import RBFInterpolator

from coarse import PAIRS, preview
from ct import Volume
from register import match, stats
from mesh import (
    read_registration,
    project,
    save_grid,
    valid_mask,
    load_grid,
    RESULTS,
    CACHE,
)


def fit(reg):
    pts = [p for p in reg["points"] if p["used_for_fit"]]
    assert all(p["split"] == "train" for p in pts)
    x = np.array([p["old_xyz"] for p in pts])
    y = np.array([p["new_xyz"] for p in pts])
    mu, sig = x.mean(0), x.std(0)
    # Smooth each displacement component in normalized scan coordinates.
    # The polynomial tail includes any affine displacement exactly.
    displacement = RBFInterpolator(
        (x - mu) / sig, y - x, kernel="thin_plate_spline", degree=1, smoothing=0.5
    )

    def transform(xyz):
        flat = np.asarray(xyz, float).reshape(-1, 3)
        result = flat.copy()
        for i in range(0, len(flat), 16384):
            p = flat[i : i + 16384]
            result[i : i + len(p)] += displacement((p - mu) / sig)
        return result.reshape(np.shape(xyz))

    return transform


def check_centers(reg, source):
    """Stratified random occupied cells chosen without inspecting the target."""
    gen = np.random.default_rng(481516)
    heights = np.unique([int(p["old_xyz"][2] // 64) for p in reg["points"]])
    assert len(heights) == 21
    for i in np.round(np.linspace(0, len(heights) - 2, 12)).astype(int):
        z = int((heights[i] + heights[i + 1]) // 2)
        assert np.min(abs(heights - z)) >= 2
        plane = source[2 * z : 2 * z + 2].mean(axis=0)
        h, w = np.array(plane.shape) // 2
        strength = plane[: 2 * h, : 2 * w].reshape(h, 2, w, 2).mean(axis=(1, 3))
        coords = np.argwhere(strength >= max(45, np.percentile(strength, 99.2) * 0.72))
        for y, x in coords[gen.choice(len(coords), 6, replace=False)]:
            yield ("unseen", (z, int(y), int(x)))


def benchmark(sample):
    reg = read_registration(sample)
    model = fit(reg)
    old, new = [Volume(sample, i) for i in PAIRS[sample]]
    sites = list(check_centers(reg, preview(sample, reg["old_id"])))
    trial = partial(match, old, new, int(np.rint(reg["coarse_shift_z"] / 64)))
    with ThreadPoolExecutor(3) as pool:
        items = list(pool.map(trial, sites))
    x = np.array([p["old_xyz"] for p in items])
    y = np.array([p["new_xyz"] for p in items])
    good = np.array([p["reliable"] for p in items])
    p1 = project(x, reg["matrix"])
    p2 = model(x)
    compare = {}
    for label, pred in [("identity", x), ("affine", p1), ("smooth", p2)]:
        errors = np.linalg.norm(pred - y, axis=-1)
        compare[label] = stats(errors[good])
        for item, val in zip(items, errors):
            item[label + "_error"] = float(val)
    victories = sum(
        q["smooth_error"] < q["affine_error"] for q in items if q["reliable"]
    )
    report = dict(
        sample=sample,
        old_id=reg["old_id"],
        new_id=reg["new_id"],
        method="thin_plate_spline",
        smoothing=0.5,
        seed=481516,
        evaluation="Twelve new heights, six native CT patches per height; same reliable-peak criterion as affine training.",
        n_included=int(good.sum()),
        n_total=len(items),
        smooth_beats_affine=victories,
        distances_in_native_voxels=compare,
        points=items,
    )
    print(sample, {k: v for k, v in report.items() if k != "points"}, flush=True)
    (RESULTS / f"refinement-{sample}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def transform_grid(sample, key):
    """Save one derived segment in a separate subdirectory. No source writes."""
    reg = read_registration(sample)
    fetch_one(sample, key)
    xyz, meta = load_grid(CACHE / key)
    mask = valid_mask(xyz) & (xyz < np.array(reg["source_shape_zyx"])[::-1]).all(
        axis=-1
    )
    clean = np.full_like(xyz, -1)
    clean[mask] = fit(reg)(xyz[mask]).astype(np.float32)
    valid = valid_mask(clean) & (clean < np.array(reg["target_shape_zyx"])[::-1]).all(
        axis=-1
    )
    clean[~valid] = -1
    if not valid.any():
        raise ValueError("No valid vertices")
    out = (
        RESULTS
        / "smooth"
        / sample
        / (key.split("/")[1] + "-smooth-on-" + reg["new_id"] + ".tifxyz")
    )
    save_grid(
        out,
        clean,
        meta,
        {"bbox": [clean[valid].min(0).tolist(), clean[valid].max(0).tolist()]},
    )
    print(out, int(valid.sum()), "vertices")


def fetch_one(sample, key):
    from mesh import get_file, FILES

    rows = json.loads(Path(__file__).with_name("mesh_sources.json").read_text())
    if not key.startswith(sample + "/") or key not in rows:
        raise ValueError("Specify a segment ID from mesh_sources.json")
    for filename in FILES:
        get_file((key, rows[key], filename))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=list(PAIRS))
    parser.add_argument(
        "--segment",
        help="Transform this mesh instead of rerunning the benchmark. Requires --sample.",
    )
    args = parser.parse_args()
    if args.segment:
        if not args.sample:
            parser.error("Provide --sample and --segment together")
        transform_grid(args.sample, args.sample + "/" + args.segment)
    else:
        for name in [args.sample] if args.sample else PAIRS:
            benchmark(name)
