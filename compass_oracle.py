# SPDX-License-Identifier: MIT
"""Exhaustive local control-lattice checks. No CT reads or placement accelerators."""

from __future__ import annotations

import argparse
import json
from itertools import product
from math import ceil, floor, prod
from pathlib import Path

import numpy as np
from field_return import apply, numeric_id
from inspect_surface import OPEN, get_grid
from selected_support import REQUIRED


def starts(n, q, size):
    """Try each possible local index strictly between the two outer edges."""
    for inside in range(1, size - 1):
        start = q - inside
        if 0 <= start and start + size <= n:
            yield start


def rectangles(lattice, request, sizes):
    """Yield half-open control bounds for each allowed shape, in no score order."""
    h, w = lattice
    q, p = request
    for height, width in sizes:
        for r, c in product(starts(h, q, height), starts(w, p, width)):
            yield r, c, r + height, c + width


def supported(flags, codes, rect):
    """Check all control and all quad predicates directly, including the rim."""
    r, c, u, v = rect
    n, m = flags.shape
    if not (0 <= r < u - 1 < n and 0 <= c < v - 1 < m):
        return False
    return bool(
        np.all(flags[r:u, c:v] == REQUIRED)
        and np.all(codes[r : u - 1, c : v - 1] == OPEN)
    )


def crop(points, extent_zyx):
    """Recalculate the 24-voxel halo and balanced 16-alignment axis by axis."""
    origin, size = [], []
    for coordinate, limit in zip(
        np.moveaxis(points, -1, 0), reversed(extent_zyx), strict=True
    ):
        first = floor(float(coordinate.min())) - 24
        last = ceil(float(coordinate.max())) + 24
        length = 16 * ceil((last - first + 1) / 16)
        start = first - (length - (last - first + 1)) // 2
        if start < 0 or start + length > limit or length > 640:
            return None
        size.append(length)
        origin.append(start)
    if prod(size) > 64 * 1024**2:
        return None
    shift = np.asarray(origin, dtype=np.float32)
    if not np.array_equal((points - shift) + shift, points):
        return None
    return origin, size[::-1]


def address(q, shape):
    if (
        not isinstance(q, (tuple, list))
        or len(q) != 2
        or not all(type(x) is int and 0 <= x < n for x, n in zip(q, shape, strict=True))
    ):
        raise ValueError("Expected an in-bounds [row, column] of control indices")
    return tuple(q)


def answer(xyz, flags, codes, extent_zyx, query):
    """Try every strictly containing square at each size, in score order.

    The search uses only the supplied arrays. No window map or suggested
    patch from the inspection tool participates in choosing an answer.
    """
    q, p = address(query, flags.shape)
    if flags[q, p] != REQUIRED:
        return None
    for k in (4, 3, 2):
        side = 2 * k + 1
        ranks = []
        for r, c, u, v in rectangles(flags.shape, (q, p), [(side, side)]):
            i, j = (r + u - 1) // 2, (c + v - 1) // 2
            ranks.append(((i - q) ** 2 + (j - p) ** 2, i, j))
        for _, i, j in sorted(ranks):
            r, c, u, v = i - k, j - k, i + k + 1, j + k + 1
            if not supported(flags, codes, (r - 1, c - 1, u + 1, v + 1)):
                continue
            if crop(xyz[r:u, c:v], extent_zyx) is not None:
                return [k, i, j]
    return None


def verify_field(info, xyz, flags, codes, extent_zyx, result):
    """Recheck a selected field by pointwise predicates, then try fixed edits.

    The patch is cut at the returned address, without moving the request.
    The guide volume/surface names below exist only for the in-memory edit
    API. No CT, project or object-store files are read or written.
    """
    k, i, j = result
    h, w = flags.shape
    lo, hi = (i - k, j - k), (i + k, j + k)
    if not (
        k in (2, 3, 4) and lo[0] > 0 and lo[1] > 0 and hi[0] + 1 < h and hi[1] + 1 < w
    ):
        raise ValueError("Missing outer ring")
    for r in range(lo[0] - 1, hi[0] + 2):
        for c in range(lo[1] - 1, hi[1] + 2):
            if int(flags[r, c]) != REQUIRED:
                raise ValueError("Unsupported ring or field control")
            if r <= hi[0] and c <= hi[1] and int(codes[r, c]) != OPEN:
                raise ValueError("Blocked ring or field cell")
    patch = xyz[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
    # Reconstruct the field builder's box independently of the scalar search.
    lower = np.floor(patch.min(axis=(0, 1))).astype("i8") - 24
    upper = np.ceil(patch.max(axis=(0, 1))).astype("i8") + 25
    span = upper - lower
    dimensions = (span + 15) // 16 * 16
    origin = lower - (dimensions - span) // 2
    if (
        np.any(origin < 0)
        or np.any(origin + dimensions > extent_zyx[::-1])
        or np.any(dimensions > 640)
        or int(np.prod(dimensions)) > 64 * 1024**2
    ):
        raise ValueError("Ineligible CT box")
    local = patch - origin.astype("f4")
    if not np.array_equal(local.astype("f8") + origin, patch):
        raise ValueError("Inexact local coordinates")
    spec = {
        "sample": info["sample"],
        "target": info["target"],
        "segment": info["segment"],
        "surface": "oracle-local",
        "volume": "oracle-crop",
        "scale": info["scale"],
        "grid_origin_rc": list(lo),
        "local_shape_rc": list(local.shape[:2]),
        "origin_xyz": origin.tolist(),
        "shape_zyx": dimensions[::-1].tolist(),
        "parent_files": {},
    }
    metadata = {
        "uuid": numeric_id(spec),
        "name": spec["surface"],
        "coordinates": {"volume_uuid": spec["volume"], "scale_factor": 1.0},
        "scale": spec["scale"],
        "tiff_dimensions": list(local.shape[:2][::-1]),
    }
    refusals = {}
    for mode, margin in [("interior", 1), ("whole_field", 0)]:
        edited = local.copy()
        n = len(edited)
        edited[margin : n - margin, margin : n - margin, 2] += np.float32(0.5)
        try:
            lifted, report = apply(spec, xyz, local, edited, metadata, include_rim=True)
        except ValueError as exc:
            refusals[mode] = str(exc)
            continue
        a, b = lo[0] + margin, lo[1] + margin
        e, f = hi[0] - margin + 1, hi[1] - margin + 1
        if (
            report["changed"] != (n - 2 * margin) ** 2
            or report["boundary_moved"] != (margin == 0)
            or not np.array_equal(
                lifted[a:e, b:f, 2], xyz[a:e, b:f, 2] + np.float32(0.5)
            )
        ):
            raise RuntimeError("Unexpected parent edit displacement")
    return refusals


def evaluate(document, *, loader=get_grid, dimensions=None):
    """Keep input order and retain answers even when the separate edit probe refuses."""
    if dimensions is None:
        from inspect_surface import BUNDLES

        dimensions = json.loads(
            (BUNDLES.parent / "projects" / "remote.json").read_bytes()
        )["samples"]
    output = []
    audit = {
        "queries": 0,
        "placed": 0,
        "placement_failures": [],
        "brush_refusals": {"interior": [], "whole_field": []},
    }
    for row in document["rows"]:
        sample, segment = row["sample"], row["segment"]
        info, xyz, flags, codes = loader(sample, segment, cells=8)
        scan = dimensions[sample]
        if (info["sample"], info["segment"], info["target"]) != (
            sample,
            segment,
            scan["volume"],
        ):
            raise ValueError("Incorrect scan or grid")
        shape = scan["shape_zyx"]
        answers = []
        tested = {}
        for q in row["queries"]:
            pick = answer(xyz, flags, codes, shape, q)
            answers.append(pick)
            audit["queries"] += 1
            if pick is None:
                continue
            audit["placed"] += 1
            k, i, j = pick
            site = {
                "sample": sample,
                "segment": segment,
                "query": list(q),
                "answer": pick,
            }
            if not (i - k < q[0] < i + k and j - k < q[1] < j + k):
                audit["placement_failures"].append(
                    site | {"reason": "Request outside strict interior"}
                )
                continue
            key = tuple(pick)
            if key not in tested:
                try:
                    tested[key] = verify_field(info, xyz, flags, codes, shape, pick)
                except ValueError as exc:
                    tested[key] = str(exc)
            checks = tested[key]
            if isinstance(checks, str):
                audit["placement_failures"].append(site | {"reason": checks})
                continue
            for mode, reason in checks.items():
                audit["brush_refusals"][mode].append(site | {"reason": reason})
        output.append({**row, "answers": answers})
    return {**document, "rows": output}, audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "input",
        type=Path,
        help="Query JSON containing rows of sample, segment and queries",
    )
    p.add_argument("--out", type=Path, required=True, help="New answer JSON")
    p.add_argument(
        "--audit",
        type=Path,
        required=True,
        help="Separate new placement and edit diagnostic JSON",
    )
    args = p.parse_args(argv)
    if args.out.resolve() == args.audit.resolve() or any(
        path.exists() or path.is_symlink() or not path.parent.is_dir()
        for path in (args.out, args.audit)
    ):
        p.error("Use two different new outputs, with existing parent directories")
    results, audit = evaluate(json.loads(args.input.read_bytes()))
    for path, doc in [(args.out, results), (args.audit, audit)]:
        with path.open("x", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"), sort_keys=True, allow_nan=False)
            f.write("\n")
    print(
        json.dumps(
            {
                "queries": audit["queries"],
                "placed": audit["placed"],
                "placement_failures": len(audit["placement_failures"]),
                "refusals": {
                    k: len(rows) for k, rows in audit["brush_refusals"].items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
