# SPDX-License-Identifier: MIT
"""Replay PHerc0343P cells across two reconstructions and a separate finer scan."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter

import atlas_render as ar
from fine_reader import BASE, SHAPE, Reader, _read_file, prepare
from fine_scores import SIGNALS, compare, metric, tables
from local_ct import volume

LOCK = "d98173b61ecf563f68e2f1f77a4d5d4773e6e8a22947d3a5d874c4973ad771cd"
ROOT = Path(__file__).resolve().parent / "results" / "fine_compare"
SPEC = ROOT / "manifest.json"
SAMPLE = "PHerc0343P"
RATIO = 8.64 / 2.215


def require(cond, message):
    if not cond:
        raise ValueError(message)


def load():
    data = SPEC.read_bytes()
    require(sha256(data).hexdigest() == LOCK, "Manifest changed")
    spec = json.loads(data)
    require(
        tables(spec) == json.loads((ROOT / "summary.json").read_bytes()),
        "Summary differs from paired scores",
    )
    return spec


def mesh(spec):
    axes = []
    for axis in "xyz":
        name = "t2-" + axis + ".tif"
        url, size, expected = spec["geometry"][name]
        require(
            url.startswith(BASE + SAMPLE + "/segments/")
            and url.endswith("-t2.tifxyz/" + axis + ".tif"),
            "Unexpected mesh location",
        )
        body = _read_file(ROOT / name, size)
        require(sha256(body).hexdigest() == expected, "Fine geometry changed")
        plane = tifffile.imread(BytesIO(body))
        require(
            plane.shape == (181, 125)
            and plane.dtype == np.float32
            and np.isfinite(plane).all(),
            "Unexpected fine-grid type",
        )
        axes.append(plane)
    return np.stack(axes, -1)


def points(basis, index, q=20, scale=1.0):
    a, u, v, n, _ = basis
    y, x = (np.indices((q, q), dtype=float) + 0.5) / q
    arg = index, (x > y).astype(int)
    center = a[index] + u[arg] * x[..., None] + v[arg] * y[..., None]
    return (center[None] + ar.DEPTHS[:, None, None, None] * (n[arg] * scale)[None])[
        ..., ::-1
    ]


def bounds(q, pad=0):
    pts = q.reshape(-1, 3)
    lo = np.floor(pts.min(axis=0)).astype(int) - pad
    hi = np.floor(pts.max(axis=0)).astype(int) + 2 + pad
    return [lo.tolist(), hi.tolist()]


def sample(block, q, lo, kind):
    rel = q - lo
    flat = rel.reshape(-1, 3)
    require(
        (flat >= 0).all() and (flat < np.asarray(block.shape) - 1).all(),
        "Uncovered interpolation",
    )
    return map_coordinates(
        block,
        np.moveaxis(rel, -1, 0),
        order=1,
        prefilter=False,
        output=kind,
        mode="constant",
        cval=np.nan,
    )


def coarse(readers, bases, rec, index):
    planes = {}
    for name in ar.METHODS:
        reader = readers["old" if name == "source" else "new"]
        q = points(bases[name], index)
        lo, hi = bounds(q)
        img = reader.box(tuple(lo), tuple(np.subtract(hi, lo).tolist()))
        out = sample(img, q, lo, "f4")
        require(
            sha256(out.astype("<f4").tobytes()).hexdigest() == rec["coarse_f32"][name],
            f"Coarse values changed for {name}",
        )
        planes[name] = out
    return planes


def fine(reader, basis, rec, index):
    q = points(basis, index, scale=RATIO)
    lo, hi = bounds(q, 4)
    require(
        np.all(np.array(lo) >= 0) and np.all(np.array(hi) <= SHAPE),
        "Fine stencil outside volume",
    )
    block = reader.read(lo, hi)
    smooth = gaussian_filter(block, RATIO / np.sqrt(12), output=np.float64, radius=4)
    images = {
        "raw": sample(block, q, lo, np.float64),
        "blurred": sample(smooth, q, lo, np.float64),
        "detail": sample(block, points(basis, index, 80, RATIO), lo, np.float64),
    }
    # For an even filter, center at floor(q) + 1 to cover floor(q) - 4 through +5.
    nearest = np.moveaxis(np.floor(q - lo).astype(int) + 1, -1, 0)
    images["zero_stencil"] = minimum_filter(block, size=10)[tuple(nearest)] == 0
    require(
        images["zero_stencil"].sum((1, 2)).tolist() == rec["zero_stencils"],
        "Zero-stencil counts changed",
    )
    return images


def displayed(key, values):
    """Integer CT for inspection only. Preserve a known exact half-byte at 80 × 80."""
    require(
        np.isfinite(values).all()
        and values.min() >= -1.0e-10
        and values.max() <= 255 + 1.0e-10,
        "Invalid CT samples",
    )
    return np.rint(np.round(values, 7) if key == "detail" else values).astype("u1")


def check_display(record, fields):
    for k, expected in record["display_u8"].items():
        data = fields[k]
        require(
            sha256(displayed(k, data).tobytes()).hexdigest() == expected,
            f"Different {k} image for {record['id']}",
        )
        if k != "detail":
            require(
                (data == 0).sum(axis=(1, 2)).tolist() == record["zeros"][k],
                "Wrong zero count",
            )


def compare_scores(ref, coarse_planes, fine_planes):
    results = {}
    for level in SIGNALS:
        scores = {}
        for name, c in coarse_planes.items():
            observed = metric(c, fine_planes[level])
            prior = ref["expected"][level][name]
            require(set(observed) == set(prior), "Incomplete scores")
            for key, y in observed.items():
                x = prior[key]
                require(
                    (y is None and x is None)
                    or (y is not None and x is not None and abs(y - x) < 1.0e-9),
                    f"Different {level} {name} {key} score",
                )
            scores[name] = observed
        results[level] = scores
    return results


def replay(cache, choice, fetch=False, *, details=False):
    """Check all sources and scores. Return the receipt and unrounded arrays."""
    spec = load()
    groups = spec["samples"]
    matches = [
        (s, r) for s, rows in groups.items() for r in rows if choice in (s, r["id"])
    ]
    require(
        len(matches) >= 1 and len({s for s, _ in matches}) == 1,
        "Choose spatial, pilot or a listed ID",
    )
    require(
        isinstance(cache, Path) and not cache.is_symlink(), "Use a dedicated cache path"
    )
    cohort = matches[0][0]
    grid, mask = ar.geometry(SAMPLE)
    fine_grid = mesh(spec)
    derived = ar.triangles(fine_grid, mask)
    bases = {k: ar.triangles(g, mask) for k, g in grid.items()}
    indices = {tuple(row): idx for idx, row in enumerate(np.argwhere(mask))}
    selected = [(record, indices[tuple(record["cell_rc"])]) for _, record in matches]
    boxes = [bounds(points(derived, i, scale=RATIO), 4) for _, i in selected]
    plan = prepare(boxes)
    require(
        set(plan["objects"]) <= spec["sources"].keys(), "Outside planned fine inputs"
    )
    pins = {key: spec["sources"][key] for key in plan["objects"]}
    reader = Reader(cache, pins=pins, budget=spec["budget_bytes"][cohort], workers=1)
    if fetch:
        reader.fetch(boxes)
    require(reader.verify(boxes)["sha256"] == pins, "Unexpected fine sources")
    ledger = ar.manifest()["ranges"]
    readers = {
        k: volume(SAMPLE, k, cache, fetch=fetch, pins=ledger) for k in ("old", "new")
    }
    rows = []
    records = []
    arrays = []
    for rec, i in selected:
        c = coarse(readers, bases, rec, i)
        f = fine(reader, derived, rec, i)
        fields = {**c, **f}
        check_display(rec, fields)
        scores = compare_scores(rec, c, f)
        rows.append(
            {"id": rec["id"], "cell_rc": rec["cell_rc"], "arms": scores["blurred"]}
        )
        if details:
            records.append(
                {
                    "id": rec["id"],
                    "cell_rc": rec["cell_rc"],
                    "scores": scores,
                    "zero_stencils": rec["zero_stencils"],
                }
            )
        arrays.append(fields)
    used = {
        k
        for reader in readers.values()
        for k, v in reader.reads.items()
        if v != "absent"
    }
    result = {
        "cohort": cohort,
        "choice": choice,
        "count": len(rows),
        "coarse_ranges": len(used),
        "fine_chunks": plan["chunk_count"],
        "source_bytes": plan["bytes_upper"] + sum(ledger[k][0] for k in used),
        "primary": compare(rows)["depth_0"],
        "checked": "All five depths, both fine signals, matched and displaced controls, zero counts and display hashes",
    }
    if details:
        result["records"] = records
        result["source_sha256"] = {
            **pins,
            **{key: ledger[key][1] for key in sorted(used)},
        }
    if len(rows) == 1:
        result["cell_rc"] = rows[0]["cell_rc"]
    samples = {k: np.stack([fields[k] for fields in arrays]) for k in arrays[0]}
    samples.update(
        ids=np.array([r["id"] for r in rows]),
        cell_rc=np.array([r["cell_rc"] for r in rows], dtype="<i4"),
        depths=ar.DEPTHS.copy(),
        credit=np.array(spec["credit"]),
        sample=np.array(SAMPLE),
        segment=np.array(spec["segment"]),
        scan_ids=np.array(
            [spec["scan_ids"][k] for k in ("historical", "december", "fine")]
        ),
        manifest_sha256=np.array(LOCK),
    )
    return result, samples


def run(cache, choice, fetch=False):
    return replay(cache, choice, fetch)[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--cache",
        type=Path,
        required=True,
        help="Dedicated CT directory. Missing inputs stop the offline replay.",
    )
    cli.add_argument(
        "--case",
        default="b01-01",
        help="One site ID such as b01-01 or p0336, or all cells of spatial or pilot.",
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch absent CT inputs from the public Vesuvius collection. The spatial set needs up to 1.44 GB.",
    )
    cli.add_argument(
        "--arrays",
        type=Path,
        metavar="NEW.npz",
        help="Also save the unrounded fields and their IDs. Never replaces a file.",
    )
    cli.add_argument(
        "--details",
        action="store_true",
        help="Include all per-cell scores, displaced controls and CT source hashes in the JSON result.",
    )
    args = cli.parse_args()
    if args.arrays and (
        args.arrays.suffix != ".npz"
        or args.arrays.exists()
        or args.arrays.is_symlink()
        or not args.arrays.parent.is_dir()
    ):
        cli.error("--arrays needs a new .npz in an existing directory")
    try:
        receipt, arrays = replay(
            args.cache, args.case, args.fetch, details=args.details
        )
        if args.arrays:
            with args.arrays.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
        print(json.dumps(receipt, allow_nan=False, indent=2, sort_keys=True))
    except FileNotFoundError as exc:
        cli.error(
            f"Missing input. Use a complete checkout and populate the CT cache with --fetch. {exc}"
        )
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
