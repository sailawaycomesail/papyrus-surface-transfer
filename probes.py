"""Independent CT checks at geographically separated source-mesh vertices.

No local searches, fitted translations, histogram matching, or per-probe
corrections. Probe selection only uses geometry, bounds and fit-site exclusions.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from ct import Volume
from mesh import (
    CACHE,
    PAIRS,
    RESULTS,
    fetch,
    load_grid,
    project,
    read_registration,
    valid_mask,
)

RAD = 36
HALF_DEPTH = 3
N_SITES = 9
EXCLUDE = 160.0
LIMIT = 1200


def choose(reg, manifest, old_shape, new_shape):
    points = [p["old_xyz"] for p in reg["points"]]
    if not points:
        raise ValueError("No landmarks available for spatial exclusion")
    tree = cKDTree(points)
    options = []
    src = np.asarray(old_shape)[::-1]
    dst = np.asarray(new_shape)[::-1]
    for key in sorted(manifest):
        if not key.startswith(reg["sample"] + "/"):
            continue
        coords, _ = load_grid(CACHE / key)
        # Only interior points with a complete local 5 x 5 UV neighbourhood.
        uv = np.argwhere(binary_erosion(valid_mask(coords), np.ones((5, 5), bool)))
        if len(uv) == 0:
            continue
        uv = uv[np.linspace(0, len(uv) - 1, min(len(uv), LIMIT), dtype=int)]
        xyz = coords[tuple(uv.T)].astype(float)
        mapped = project(xyz, reg["matrix"])
        distances = tree.query(xyz)[0]
        valid = distances > EXCLUDE
        for p, size in ((xyz, src), (xyz, dst), (mapped, dst)):
            valid &= ((p > RAD + 6) & (p < size - RAD - 6)).all(axis=1)
        for i in np.flatnonzero(valid):
            options.append((key, uv[i], xyz[i], mapped[i], distances[i]))
    if len(options) < N_SITES:
        raise ValueError("Too few independent interior vertices")
    xyz = np.stack([x[2] for x in options])
    # Farthest-point sampling from a central vertex. Prefer unique segments.
    k = np.argmin(np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1))
    distance = np.full(len(xyz), np.inf)
    chosen = []
    keys = np.array([x[0] for x in options])
    for i in range(N_SITES):
        key, uv, p, q, dist = options[k]
        chosen.append(
            {
                "segment": key.split("/")[1],
                "row_col": uv.tolist(),
                "old_xyz": p.tolist(),
                "new_xyz": q.tolist(),
                "nearest_registration_probe_voxels": float(dist),
            }
        )
        distance = np.minimum(distance, np.linalg.norm(xyz - p, axis=1))
        distance[keys == key] = -1
        k = np.argmax(distance)
        if distance[k] <= 0 and i + 1 < N_SITES:
            raise ValueError("Not enough distinct valid source segments")
    return chosen


def interpolate(volume, xyz):
    zyx = xyz[..., ::-1]
    bounds = zyx.reshape(-1, 3)
    first = np.floor(bounds.min(axis=0)).astype(int)
    last = np.ceil(bounds.max(axis=0)).astype(int) + 1
    data = volume.box(first, tuple(last - first)).astype(np.float32)
    return map_coordinates(
        data,
        np.moveaxis(zyx - first, -1, 0),
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )


def ncc(a, b):
    x = np.array(a, dtype=np.float64, copy=True).ravel()
    y = np.array(b, dtype=np.float64, copy=True).ravel()
    x -= x.mean()
    y -= y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom <= 1e-9:
        return None
    return float(np.dot(x, y) / denom)


def measure(point, matrix, old, new, translation):
    z, y, x = np.mgrid[-HALF_DEPTH : HALF_DEPTH + 1, -RAD : RAD + 1, -RAD : RAD + 1]
    xyz = np.stack([x, y, z], axis=-1) + np.asarray(point["old_xyz"])
    stacks = [
        interpolate(old, xyz),
        interpolate(new, xyz),
        interpolate(new, project(xyz, matrix)),
        interpolate(new, xyz + translation),
    ]
    if not all(np.isfinite(a).all() for a in stacks):
        raise ValueError("Outside volume on resampling")
    high = [a - gaussian_filter(a, (1.0, 3.0, 3.0)) for a in stacks]
    report = dict(point)
    for key, i in [("identity", 1), ("registered", 2), ("translation", 3)]:
        report[key + "_ncc"] = ncc(stacks[0], stacks[i])
        report[key + "_detail_ncc"] = ncc(high[0], high[i])
    report["stdev"] = [float(a.std()) for a in stacks]
    report["all_zero"] = [bool(np.max(a) == 0) for a in stacks]
    images = [a[HALF_DEPTH - 1 : HALF_DEPTH + 2].mean(axis=0) for a in stacks[:3]]
    return report, images


def run_sample(sample, manifest):
    reg = read_registration(sample)
    old, new = [Volume(sample, ident, 0) for ident in PAIRS[sample]]
    sites = choose(reg, manifest, old.shape, new.shape)
    with ThreadPoolExecutor(4) as pool:
        entries = list(
            pool.map(
                lambda site: measure(
                    site,
                    reg["matrix"],
                    old,
                    new,
                    np.array(reg["training_median_translation_xyz"]),
                ),
                sites,
            )
        )
    rows = [x[0] for x in entries]
    summary = {}
    for suffix in ("_ncc", "_detail_ncc"):
        k1, k2 = "identity" + suffix, "registered" + suffix
        both = [p for p in rows if p[k1] is not None and p[k2] is not None]
        for key in k1, k2, "translation" + suffix:
            numbers = [p[key] for p in rows if p[key] is not None]
            summary["median_" + key] = float(np.median(numbers)) if numbers else None
            summary["n_defined_" + key] = len(numbers)
        summary["paired_median_change" + suffix] = (
            float(np.median([p[k2] - p[k1] for p in both])) if both else None
        )
        summary["n_improved" + suffix] = sum(p[k2] > p[k1] for p in both)
        summary["n_paired" + suffix] = len(both)
    # Show the median registered correlation, chosen after reporting the full set.
    order = sorted(
        (r["registered_ncc"], i)
        for i, r in enumerate(rows)
        if r["registered_ncc"] is not None
    )
    if not order:
        raise ValueError("All registered probes are constant")
    display_idx = order[len(order) // 2][1]
    report = {
        "sample": sample,
        "old_id": reg["old_id"],
        "new_id": reg["new_id"],
        "matrix": reg["matrix"],
        "translation_xyz": reg["training_median_translation_xyz"],
        "stdev_order": ["reference", "identity", "registered", "translation"],
        "sampling": "Nine distinct segment interiors, farthest-point sampling from a central vertex",
        "excluded_radius_from_fit_and_test_centres_voxels": EXCLUDE,
        "shape_zyx": [2 * HALF_DEPTH + 1, 2 * RAD + 1, 2 * RAD + 1],
        "metrics": "Zero-mean NCC of trilinear CT samples in the legacy grid. Detail subtracts a Gaussian blur with sigma (1,3,3) in zyx. Undefined NCC for constant patches is null.",
        "figure_probe_index_zero_based": display_idx,
        "summary": summary,
        "probes": rows,
    }
    (RESULTS / f"mesh-probes-{sample}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(sample, summary, flush=True)
    return report, entries[display_idx][1]


def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


def figure(items, filename):
    width, step, zoom = 1330, 356, 292
    im = Image.new("RGB", (width, 182 + step * len(items) + 93), "#f5f4ef")
    canvas = ImageDraw.Draw(im)

    def label(x, y, s, sz, color="#193334", bold=False):
        canvas.text((x, y), s, fill=color, font=font(sz, bold))

    label(43, 29, "Surface registration across CT reconstructions", 35, bold=True)
    label(
        44,
        83,
        "Full-resolution slices around mapped papyrus vertices. Rows show the upper median registered score for measurable sites.",
        18,
    )
    centers = (311, 646, 981)
    for x, s in zip(
        centers, ("Reference CT", "New CT at same XYZ", "New CT after registration")
    ):
        label(x, 132, s, 19, bold=True)
    label(44, 132, "Sample and segment", 19, bold=True)
    for i, (report, images) in enumerate(items):
        y = 177 + i * step
        canvas.line((44, y - 11, 1274, y - 11), fill="#c5ccc7")
        record = report["probes"][report["figure_probe_index_zero_based"]]
        label(44, y + 9, report["sample"], 27, bold=True)
        label(44, y + 53, record["segment"], 18)
        label(44, y + 105, "Reference XYZ", 16, "#45605c", True)
        label(44, y + 131, ", ".join(f"{v:.1f}" for v in record["old_xyz"]), 16)
        label(44, y + 188, "Median correlation", 16, "#45605c", True)

        def fmt(value):
            return "n/a" if value is None else f"{value:.3f}"

        stats = report["summary"]
        label(
            44,
            y + 265,
            f"{stats['n_paired_ncc']} of {N_SITES} sites measurable",
            16,
            "#45605c",
        )
        label(
            44,
            y + 216,
            f"{fmt(stats['median_identity_ncc'])}   to   {fmt(stats['median_registered_ncc'])}",
            23,
            "#0b6b5a",
            True,
        )
        newrange = np.percentile(np.stack(images[1:]), [0.5, 99.5])
        for j, (x, values) in enumerate(zip(centers, images)):
            low, high = np.percentile(values, [0.5, 99.5]) if j == 0 else newrange
            pixels = np.clip(
                (values - low) * (255 / max(1.0, high - low)), 0, 255
            ).astype("uint8")
            pic = Image.fromarray(pixels).resize(
                (zoom, zoom), Image.Resampling.BILINEAR
            )
            im.paste(pic, (x, y))
            cx, cy = x + zoom // 2, y + zoom // 2
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                canvas.line(
                    (cx + 10 * dx, cy + 10 * dy, cx + 23 * dx, cy + 23 * dy),
                    fill="#45fbd0",
                    width=2,
                )
            canvas.line(
                (x + 12, y + zoom - 14, x + 92, y + zoom - 14), fill="white", width=3
            )
            vals = [
                "Original geometry",
                "NCC  " + fmt(record["identity_ncc"]),
                "NCC  " + fmt(record["registered_ncc"]),
            ]
            label(x, y + 300, vals[j], 17, "#0b6b5a" if j == 2 else "#193334", j == 2)
    y = 177 + step * len(items)
    label(
        44,
        y,
        "Crosshair marks the grid vertex. Bar spans 20 voxels. Each 73 x 73 image averages the middle three slices of a seven-slice NCC window.",
        16,
    )
    label(
        44,
        y + 30,
        "New CT panels share one intensity window per row. Vesuvius Challenge data and derived images under CC BY-NC 4.0.",
        16,
    )
    im.save(filename)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", choices=sorted(PAIRS), action="append")
    args = ap.parse_args()
    samples = args.sample or list(PAIRS)
    sources = fetch(samples)
    results = [run_sample(s, sources) for s in samples]
    filename = (
        "mesh-comparison.png"
        if args.sample is None
        else "mesh-comparison-" + "-".join(samples) + ".png"
    )
    figure(results, RESULTS / filename)
