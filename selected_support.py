"""Offline filtering of selected TIFXYZ archives. Only build needs public CT data."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import warnings
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile
from mesh import CACHE, FILES, HERE, PAIRS, RESULTS, load_grid, save_grid, valid_mask
from PIL import Image
from scipy.spatial import Delaunay
from support import IN_HULL, NEW_SIGNAL, OLD_SIGNAL, PRESENT, signal

ROOT = RESULTS / "coverage"
BUNDLES = RESULTS / "selected"
REQUIRED = PRESENT | IN_HULL | OLD_SIGNAL | NEW_SIGNAL
SPARSE_FRACTION = 0.50


def read(path):
    return json.loads(path.read_text())


def save(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def training_hull(reg):
    fit = [p for p in reg["points"] if p["used_for_fit"]]
    if any(p["split"] != "train" for p in fit):
        raise ValueError("Unexpected held-out landmark in training set")
    return Delaunay(np.array([p["old_xyz"] for p in fit]))


def flags_for(old, new, hull, before, after):
    if old.shape != new.shape:
        raise ValueError("Different UV dimensions")
    present = valid_mask(new)
    if (present & ~valid_mask(old)).any():
        raise ValueError("A hole became a mapped vertex")
    src, dst = old[present], new[present]
    flags = np.zeros(present.shape, dtype=np.uint8)
    flags[present] = (
        PRESENT
        + IN_HULL * (hull.find_simplex(src) >= 0)
        + OLD_SIGNAL * signal(src, before)
        + NEW_SIGNAL * signal(dst, after)
    )
    return flags


def zip_grid(archive, row):
    folder = row["directory"]
    if Path(folder).name != folder or not folder.endswith(".tifxyz"):
        raise ValueError("Invalid grid name")
    data = {}
    for f in FILES:
        raw = archive.read(folder + "/" + f)
        if sha256(raw).hexdigest() != row["sha256"][f]:
            raise ValueError("Selected grid changed: " + folder)
        data[f] = raw
    grid = np.stack(
        [tifffile.imread(BytesIO(data[c + ".tif"])) for c in "xyz"], axis=-1
    )
    meta = json.loads(data["meta.json"])
    if grid.ndim != 3 or grid.dtype != np.float32 or meta.get("format") != "tifxyz":
        raise ValueError("Invalid TIFXYZ input")
    return grid, meta


def coverage_counts(flags):
    n = int((flags > 0).sum())
    kept = int((flags == REQUIRED).sum())
    status = (
        "empty" if kept == 0 else "sparse" if kept < SPARSE_FRACTION * n else "kept"
    )
    return {
        "vertices": n,
        "inside_hull": int(((flags & IN_HULL) > 0).sum()),
        "both_nonzero": int(((flags & 12) == 12).sum()),
        "kept": kept,
        "status": status,
    }


def aggregate(rows):
    totals = {
        key: sum(r[key] for r in rows)
        for key in ["vertices", "inside_hull", "both_nonzero", "kept"]
    }
    return {
        "grids": len(rows),
        **totals,
        "empty": sum(r["status"] == "empty" for r in rows),
        "sparse": sum(r["status"] == "sparse" for r in rows),
    }


def build():
    """Rebuild masks using only geometry, recorded training hulls and CT previews."""
    import ct
    from bundle_sources import EXTRA, download
    from coarse import preview
    from expand_measure import extra_catalog
    from mesh import fetch

    fetch(list(PAIRS))
    download(read(EXTRA))
    samples = {}
    for path in sorted(BUNDLES.glob("PHerc*.json")):
        bundle = read(path)
        sample = path.stem
        reg = read((RESULTS if sample in PAIRS else RESULTS / "expansion") / path.name)
        if (bundle["source"], bundle["target"]) != (reg["old_id"], reg["new_id"]):
            raise ValueError("Volume IDs disagree")
        hull = training_hull(reg)
        cache = ct.CACHE if sample in PAIRS else HERE.parent / "work" / "expand-cache"
        with extra_catalog(), patch.object(ct, "CACHE", cache):
            a, b = [preview(sample, bundle[k]) for k in ["source", "target"]]
        rows = []
        with ZipFile(BUNDLES / bundle["archive"]) as arc:
            if json.loads(arc.read("manifest.json")) != bundle:
                raise ValueError("Archive manifest mismatch")
            for g in bundle["grids"]:
                segment = g["segment"]
                old, _ = load_grid(CACHE / sample / segment)
                new, _ = zip_grid(arc, g)
                flags = flags_for(old, new, hull, a, b)
                counts = coverage_counts(flags)
                if (
                    counts["vertices"] != g["retained"]
                    or counts["vertices"] - counts["inside_hull"]
                    != g["outside_fit_hull"]
                ):
                    raise ValueError("Selection and hull mismatch")
                rel = Path(sample) / (segment + ".png")
                (ROOT / sample).mkdir(parents=True, exist_ok=True)
                Image.fromarray(flags).save(ROOT / rel)
                if not np.array_equal(np.asarray(Image.open(ROOT / rel)), flags):
                    raise ValueError("Mask readback mismatch")
                rows.append(
                    {
                        "segment": segment,
                        "directory": g["directory"],
                        "sha256": g["sha256"],
                        "source_path": g["source_path"],
                        "mask": str(rel),
                        "mask_sha256": sha256((ROOT / rel).read_bytes()).hexdigest(),
                        **counts,
                    }
                )
        samples[sample] = {
            k: bundle[k] for k in ["source", "target", "archive", "method"]
        }
        samples[sample].update(
            counts=aggregate(rows),
            grids=rows,
            old_l5_sha256=sha256(a).hexdigest(),
            new_l5_sha256=sha256(b).hexdigest(),
        )
        print(sample, samples[sample]["counts"], flush=True)
    all_rows = [g for entry in samples.values() for g in entry["grids"]]
    save(
        ROOT / "masks.json",
        {
            "required": REQUIRED,
            "sparse_below": SPARSE_FRACTION,
            "counts": aggregate(all_rows),
            "samples": samples,
        },
    )


def load_mask(row):
    data = (ROOT / row["mask"]).read_bytes()
    if sha256(data).hexdigest() != row["mask_sha256"]:
        raise ValueError("Coverage PNG changed")
    with Image.open(BytesIO(data)) as im:
        flags = np.asarray(im)
    if any(row[k] != v for k, v in coverage_counts(flags).items()):
        raise ValueError("Coverage counts disagree")
    return flags


def restrict(grid, flags):
    if not np.array_equal(valid_mask(grid), flags > 0):
        raise ValueError("Grid and support mask disagree")
    out = grid.copy()
    out[(flags > 0) & (flags != REQUIRED)] = -1
    return out


def export(destination, sample=None):
    """No network. Keep the original selected ZIPs and their UV lattices intact."""
    data = read(ROOT / "masks.json")
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose an unused output directory")
    if sample is not None and sample not in data["samples"]:
        raise ValueError("Unknown sample")
    destination.parent.mkdir(exist_ok=True, parents=True)
    report = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "filtered"
        stage.mkdir()
        for name, meta in data["samples"].items():
            if sample is not None and sample != name:
                continue
            with ZipFile(BUNDLES / meta["archive"]) as arc:
                for g in meta["grids"]:
                    grid, attrs = zip_grid(arc, g)
                    flags = load_mask(g)
                    out = restrict(grid, flags)
                    kept = flags == REQUIRED
                    if g["status"] != "kept":
                        warnings.warn(
                            f"{name}/{g['segment']} {g['status']}: {g['kept']}/{g['vertices']} vertices"
                            + (" — skipped" if not kept.any() else ""),
                            stacklevel=2,
                        )
                    rec = {
                        "sample": name,
                        "target": meta["target"],
                        "source_path": g["source_path"],
                        "segment": g["segment"],
                        **coverage_counts(flags),
                        "output": None,
                    }
                    if kept.any():
                        rel = Path(name) / g["directory"].replace(
                            ".tifxyz", "-filtered.tifxyz"
                        )
                        bbox = [out[kept].min(0).tolist(), out[kept].max(0).tolist()]
                        save_grid(stage / rel, out, attrs, {"bbox": bbox})
                        rec["output"] = str(rel)
                    report.append(rec)
        save(stage / "manifest.json", {"counts": aggregate(report), "grids": report})
        shutil.copyfile(HERE / "DATA.md", stage / "DATA.md")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    return aggregate(report)


def audit():
    """Retrospective join. Probe records are never consulted by build or export."""
    from score_field import evaluate

    masks = read(ROOT / "masks.json")
    details = []
    for sample, entry in masks["samples"].items():
        plan = read(RESULTS / "validation" / (sample + "-plan.json"))
        by_segment = {g["segment"]: load_mask(g) for g in entry["grids"]}
        for site, row in zip(plan["sites"], evaluate(sample), strict=True):
            if row["segment"] != site["segment"]:
                raise ValueError("Probe order mismatch")
            code = int(by_segment[site["segment"]][tuple(site["uv_row_col"])])
            details.append(
                {
                    "sample": sample,
                    "segment": site["segment"],
                    "rc": site["uv_row_col"],
                    "flags": code,
                    "eligible": code == REQUIRED,
                    "reliable": row["reliable"],
                    "match_distance": row["errors"]["selected"]
                    if row["reliable"]
                    else None,
                }
            )

    def counts(records):
        return {
            "attempted": len(records),
            "eligible": sum(t["eligible"] for t in records),
            "reliable": sum(t["reliable"] for t in records),
            "eligible_reliable": sum(t["eligible"] and t["reliable"] for t in records),
        }

    summary = {
        "overall": counts(details),
        "samples": {
            s: counts([t for t in details if t["sample"] == s])
            for s in masks["samples"]
        },
    }
    save(ROOT / "retrospective.json", {**summary, "sites": details})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser(
        "build", help="Recompute masks from pinned source grids and CT previews"
    )
    sub.add_parser("audit", help="Join masks to archived probe sites, offline")
    out = sub.add_parser(
        "export", help="Write screened TIFXYZ grids offline to an unused destination"
    )
    out.add_argument("destination", type=Path)
    out.add_argument("--sample")
    args = parser.parse_args()
    if args.action == "build":
        build()
    elif args.action == "audit":
        audit()
    else:
        print(export(args.destination, args.sample))
