"""Transfer published Vesuvius Challenge TIFXYZ grids to a different reconstruction.

Paths are relative to this module. The input data and derived geometry are
CC BY-NC 4.0, separate from the software license. Rerun with --fetch-only to
cache just the 75 public meshes (~126 MB) without reading CT data.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import requests
import tifffile

from coarse import PAIRS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CACHE = HERE.parent / "work" / "mesh-cache"
ORIGIN = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")


def discover():
    """List only the current publication for each source grid, skipping superseded files."""
    r = requests.get(ORIGIN + "metadata.min.json", timeout=30)
    r.raise_for_status()
    samples = r.json()["samples"]
    manifest = {}
    for sample, (old, new) in PAIRS.items():
        entry = samples[sample]
        v1, v2 = (entry["volumes"][i] for i in (old, new))
        if (
            v1["scan_id"] != v2["scan_id"]
            or v1["properties"]["pixel_size_um"] != v2["properties"]["pixel_size_um"]
        ):
            raise ValueError(
                "A different acquisition or resolution needs explicit resampling"
            )
        for ident, seg in entry["segments"].items():
            for item in seg["data"]:
                if (
                    item["type"] != "tifxyz-transformed"
                    or item["parameters"]["target_volume"] != old
                ):
                    continue
                if "superseded_by" in item.get("properties", {}):
                    continue
                path = item["origins"][0]["path"]
                if (
                    not path.startswith(sample + "/segments/")
                    or "-on-" + old + "-" not in path
                    or ".." in path
                ):
                    raise ValueError(f"Unexpected source path: {path}")
                name = f"{sample}/{ident}"
                if name in manifest:
                    raise ValueError(f"Ambiguous grid {name}")
                manifest[name] = {"path": path, "sha256": {}}
    return dict(sorted(manifest.items()))


def get_file(job):
    key, entry, filename = job
    dst = CACHE / key / filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected = entry["sha256"].get(filename)
    if dst.exists() and expected is not None:
        digest = sha256(dst.read_bytes()).hexdigest()
        if expected == digest:
            return key, filename, digest
    for attempt in range(3):
        try:
            r = requests.get(ORIGIN + entry["path"] + filename, timeout=35)
            r.raise_for_status()
            digest = sha256(r.content).hexdigest()
            if expected is not None and expected != digest:
                raise ValueError(
                    f"Source differs from pinned SHA-256: {key}/{filename}"
                )
            temporary = dst.with_suffix(".part." + dst.name)
            temporary.write_bytes(r.content)
            temporary.replace(dst)
            return key, filename, digest
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(0.5 * (attempt + 1))


def fetch(selected, refresh=False, segment=None):
    file = HERE / "mesh_sources.json"
    if refresh and (set(selected) != set(PAIRS) or segment is not None):
        raise ValueError("Refresh only in a complete run")
    manifest = discover() if refresh else json.loads(file.read_text())
    subset = {k: v for k, v in manifest.items() if k.split("/")[0] in selected}
    if segment is not None:
        subset = {k: v for k, v in subset.items() if k.split("/")[1] == segment}
        if len(subset) != 1:
            raise ValueError("Select one segment ID listed in mesh_sources.json")
    if not refresh and any(set(e["sha256"]) != set(FILES) for e in subset.values()):
        raise ValueError("Incomplete mesh source checksums")
    jobs = [(k, v, f) for k, v in subset.items() for f in FILES]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for key, filename, digest in pool.map(get_file, jobs):
            manifest[key]["sha256"][filename] = digest
    if refresh:
        file.write_text(json.dumps(manifest, indent=2) + "\n")
    return subset


def load_grid(folder):
    meta = json.loads((folder / "meta.json").read_text())
    data = np.stack(
        [tifffile.imread(folder / f"{axis}.tif") for axis in "xyz"], axis=-1
    )
    if data.ndim != 3 or data.dtype != np.float32 or meta["format"] != "tifxyz":
        raise ValueError(f"Unexpected TIFXYZ format for {folder}")
    return data, meta


def valid_mask(p):
    return np.isfinite(p).all(axis=-1) & (p >= 0).all(axis=-1)


def project(p, matrix):
    a = np.asarray(matrix, dtype=np.float64)
    if a.shape != (3, 4) or not np.isfinite(a).all() or np.linalg.det(a[:, :3]) <= 0:
        raise ValueError("Expected a finite, orientation-preserving 3 by 4 XYZ affine")
    return np.asarray(p, np.float64) @ a[:, :3].T + a[:, 3]


def remap(p, matrix, target_zyx, source_zyx=None):
    """Retain the UV lattice. A vertex outside the target is an invalid triplet, never clamped."""
    mask = valid_mask(p)
    good = p[mask]
    xyz = project(good, matrix).astype(np.float32)
    in_source = (
        (good < np.asarray(source_zyx)[::-1]).all(axis=-1)
        if source_zyx is not None
        else np.ones(len(good), bool)
    )
    keep = (
        in_source & valid_mask(xyz) & (xyz < np.asarray(target_zyx)[::-1]).all(axis=-1)
    )
    out = np.full_like(p, -1, dtype=np.float32)
    mask[mask] = keep
    out[mask] = xyz[keep]
    n = int(keep.sum())
    if n == 0:
        raise ValueError("No mesh vertices lie within target")
    mapped = xyz[keep].astype(np.float64)
    a = np.asarray(matrix, np.float64)
    recovered = (mapped - a[:, 3]) @ np.linalg.inv(a[:, :3]).T
    distances = np.linalg.norm(recovered - good[keep], axis=1)
    info = {
        "shape_uv_rows_cols": list(p.shape[:2]),
        "n_source_vertices": len(good),
        "n_mapped_vertices": n,
        "n_outside": len(good) - n,
        "n_outside_source": int((~in_source).sum()),
        "n_outside_target_only": int(in_source.sum()) - n,
        "n_holes": int(mask.size - len(good)),
        "max_inverse_roundtrip_voxels": float(distances.max()),
        "bbox": [mapped.min(axis=0).tolist(), mapped.max(axis=0).tolist()],
    }
    return out, info


def save_grid(dst, mapped, meta, info):
    dst.mkdir(parents=True, exist_ok=True)
    for i, axis in enumerate("xyz"):
        # Match VC3D's scalar float32 TIFF convention. No image-space transformations.
        tifffile.imwrite(
            dst / (axis + ".tif"),
            mapped[..., i],
            compression="deflate",
            photometric="minisblack",
            metadata=None,
        )
    changed = {**meta, "uuid": dst.name.removesuffix(".tifxyz"), "bbox": info["bbox"]}
    (dst / "meta.json").write_text(json.dumps(changed, indent=2) + "\n")
    readback, attrs = load_grid(dst)
    if not np.array_equal(mapped, readback) or attrs != changed:
        raise OSError(f"Grid readback mismatch for {dst}")


def read_registration(sample):
    data = json.loads((RESULTS / f"{sample}.json").read_text())
    if (str(data["old_id"]), str(data["new_id"])) != PAIRS[sample] or data[
        "sample"
    ] != sample:
        raise ValueError("Unexpected transformation provenance")
    return data


def transfer(sample, records, segment_id=None):
    from scipy.spatial import Delaunay

    reg = read_registration(sample)
    shape = reg["target_shape_zyx"]
    old_shape = reg["source_shape_zyx"]
    train = np.array([p["old_xyz"] for p in reg["points"] if p["used_for_fit"]], float)
    lo, hi = train[:, 2].min(), train[:, 2].max()
    hull = Delaunay(train)
    outputs = []
    for key, source in records.items():
        if not key.startswith(sample + "/"):
            continue
        segment = key.split("/")[1]
        original, meta = load_grid(CACHE / key)
        mapped, info = remap(original, reg["matrix"], shape, old_shape)
        # Report geometric support independently of CT values. Use the old coordinates
        # of only retained vertices, so a pre-existing out-of-domain point is never counted.
        retained = original[valid_mask(mapped)]
        below = int((retained[:, 2] < lo).sum())
        above = int((retained[:, 2] > hi).sum())
        outside = int((hull.find_simplex(retained) < 0).sum())
        info.update(
            n_below_fit_z=below,
            n_above_fit_z=above,
            fraction_outside_fit_z=(below + above) / len(retained),
            n_outside_fit_hull=outside,
            fraction_outside_fit_hull=outside / len(retained),
        )
        dst = RESULTS / "meshes" / sample / f"{segment}-on-{reg['new_id']}.tifxyz"
        save_grid(dst, mapped, meta, info)
        outputs.append(
            {
                "segment": segment,
                "source": source["path"],
                "output": str(dst.relative_to(RESULTS)),
                **info,
            }
        )
    totals = {
        name: sum(row[name] for row in outputs)
        for name in (
            "n_source_vertices",
            "n_mapped_vertices",
            "n_outside",
            "n_holes",
            "n_outside_source",
            "n_outside_target_only",
            "n_below_fit_z",
            "n_above_fit_z",
            "n_outside_fit_hull",
        )
    }
    report = {
        "attribution": "Vesuvius Challenge public segment grids, transformed to the named reconstruction.",
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "sample": sample,
        "old_id": reg["old_id"],
        "new_id": reg["new_id"],
        "matrix": reg["matrix"],
        "target_shape_zyx": shape,
        "source_shape_zyx": old_shape,
        "n_grids": len(outputs),
        **totals,
        "source_fit_z_range": [float(lo), float(hi)],
        "fraction_outside_fit_z": (totals["n_below_fit_z"] + totals["n_above_fit_z"])
        / totals["n_mapped_vertices"],
        "fraction_outside_fit_hull": totals["n_outside_fit_hull"]
        / totals["n_mapped_vertices"],
        "max_inverse_roundtrip_voxels": max(
            row["max_inverse_roundtrip_voxels"] for row in outputs
        ),
        "grids": outputs,
    }
    suffix = ("-" + segment_id) if segment_id else ""
    (RESULTS / f"mesh-{sample}{suffix}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(sample, len(outputs), "grids", totals, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sample",
        choices=sorted(PAIRS),
        action="append",
        help="Repeat to select several",
    )
    ap.add_argument(
        "--segment",
        help="One segment ID from mesh_sources.json. Requires one --sample.",
    )
    ap.add_argument(
        "--refresh-sources",
        action="store_true",
        help="Replace the pinned manifest with current sources",
    )
    ap.add_argument(
        "--fetch-only", action="store_true", help="Download and verify meshes only"
    )
    return ap.parse_args()


def main():
    args = parse_args()
    samples = args.sample or list(PAIRS)
    if args.segment is not None and len(samples) != 1:
        raise SystemExit("For --segment choose exactly one --sample.")
    records = fetch(samples, args.refresh_sources, args.segment)
    print(f"{len(records)} source grids available", flush=True)
    if not args.fetch_only:
        for sample in samples:
            transfer(sample, records, args.segment)


if __name__ == "__main__":
    main()
