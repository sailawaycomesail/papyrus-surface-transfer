# SPDX-License-Identifier: MIT
"""Locate unsupported depth samples on a matching VC3D surface. Read-only inputs."""

import argparse
import hashlib
import itertools
import json
import math
import tempfile
import uuid
from array import array
from collections import deque
from pathlib import Path

import depth_check as d
import numpy as np
import tifffile
from review_view import review_page

ISSUES = {3: ("outside", [1.0, 0, 0.85]), 4: ("absent", [0.1, 0.7, 1.0])}
LIMIT = 256


def sha(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_json(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def regions(bad, limit):
    """Four-neighbor islands. Padded flat indices avoid links across row ends."""
    w = bad.shape[1] + 2
    todo = np.pad(bad, 1, constant_values=False).ravel()
    for start in np.flatnonzero(todo):
        if not todo[start]:
            continue
        limit -= 1
        d.need(limit >= 0, "Too many components for review. Select a smaller window")
        queue = deque([int(start)])
        todo[start] = False
        indices = array("I")
        while queue:
            center = queue.popleft()
            indices.append(center)
            for p in (center - 1, center + 1, center - w, center + w):
                if todo[p]:
                    queue.append(p)
                    todo[p] = False
        r, c = divmod(np.frombuffer(indices, dtype=np.uint32).astype(np.int64), w)
        yield r - 1, c - 1


def nearest(r, c, anchor_ok):
    """Minimize squared distance to the whole island's centroid. Ties go to the first row, then column."""
    ok = anchor_ok[r, c]
    if not ok.any():
        return None
    y, x = r[ok], c[ok]
    # Compare integer distances exactly for ordinary sites. For large fields use Python integers.
    sy, sx = int(r.sum()), int(c.sum())
    m = len(r)
    if max(int(r.max() - r.min()), int(c.max() - c.min())) * m < 2**31:
        dist = (y * m - sy) ** 2 + (x * m - sx) ** 2
        subset = np.flatnonzero(dist == dist.min())
        i = subset[np.argmin(y[subset] * anchor_ok.shape[1] + x[subset])]
        return int(y[i]), int(x[i])
    return min(
        zip(map(int, y), map(int, x)),
        key=lambda item: ((item[0] * m - sy) ** 2 + (item[1] * m - sx) ** 2, *item),
    )


def spans(window, subdivide, components):
    """Never merge islands across a TIFXYZ cut, including at step one."""
    _, left, _, width = window
    right = left + width
    for start, stop in components or [[left, right]]:
        lo, hi = max(start, left), min(stop, right)
        if hi > lo:
            yield (lo - left) * subdivide, (hi - 1 - left) * subdivide + 1


def source_hashes(surface, store):
    records = {}
    for base, prefix, names in [
        (surface, "surface", ["meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"]),
        (store, "ct", ["meta.json", ".zarray", ".zattrs"]),
    ]:
        for name in names:
            p = base / name
            if (
                name in ("mask.tif", ".zattrs")
                and not p.exists()
                and not p.is_symlink()
            ):
                continue
            limit = (
                d.MIB if name.endswith(("json", ".zarray", ".zattrs")) else 256 * d.MIB
            )
            records[f"{prefix}/{name}"] = sha(d.regular(p, limit))
    return records


def identity(value):
    return (
        isinstance(value, str)
        and value.strip() == value
        and 0 < len(value) <= 256
        and value.isprintable()
    )


def frame(surface, store):
    meta = d.metadata(surface / "meta.json")
    ct = d.metadata(store / "meta.json")
    vol = ct.get("uuid")
    coord = meta.get("coordinates")
    d.need(
        identity(vol)
        and isinstance(coord, dict)
        and vol == coord.get("volume_uuid")
        and set(coord) == {"volume_uuid", "scale_factor"}
        and type(coord.get("scale_factor")) in (float, int)
        and coord["scale_factor"] == 1
        and ct.get("type") == "vol"
        and ct.get("format") == "zarr",
        "Need matching native TIFXYZ.coordinates and local Zarr meta.json",
    )
    d.need(identity(meta.get("uuid")), "Surface identity required")
    dims = [ct.get(k) for k in ("slices", "height", "width")]
    d.need(
        all(type(v) is int and 2 <= v <= 2**24 for v in dims)
        and d.metadata(store / ".zarray").get("shape") == dims,
        "CT metadata disagrees with Zarr v2 shape or exceeds exact voxel indexing",
    )
    attrs = store / ".zattrs"
    if attrs.exists():
        tags = d.metadata(attrs)
        d.need(
            tags.get("_ARRAY_DIMENSIONS", ["z", "y", "x"]) == ["z", "y", "x"],
            "Expected ZYX storage order",
        )
        d.need(
            not any(
                k in tags
                for k in ["coordinateTransformations", "multiscales", "transform"]
            ),
            "Use a local level-zero array without transforms",
        )
    d.need(
        not any(
            k in ct or k in meta
            for k in (
                "transform",
                "coordinateTransformations",
                "origin_xyz",
                "origin",
                "translation",
            )
        ),
        "Unsupported origin or transform. Supply a native local frame",
    )
    return vol, meta["uuid"], dims


def repairs(value, points, dims, chunk, absent):
    """Minimal geometric growth or union of absent positive-weight neighbors."""
    if value == 3:
        low = np.maximum(0, -np.floor(points.min(0))).astype(np.int64)
        high = np.maximum(0, np.ceil(points.max(0)) + 1 - np.array(dims[::-1])).astype(
            np.int64
        )
        return {"grow_low_xyz": low.tolist(), "grow_high_xyz": high.tolist()}
    found = set()
    shape = tuple((a + b - 1) // b for a, b in zip(dims, chunk, strict=True))
    for start in range(0, len(points), 65536):
        zyx = points[start : start + 65536, ::-1]
        lo = np.floor(zyx).astype(np.int64) // chunk
        hi = np.ceil(zyx).astype(np.int64) // chunk
        for corner in itertools.product((0, 1), repeat=3):
            ids = np.unique(np.ravel_multi_index(np.where(corner, hi, lo).T, shape))
            found.update(zip(*np.unravel_index(ids, shape)))
    missing = [list(map(int, k)) for k in sorted(found & absent)]
    d.need(missing, "A blocked site has no missing neighbors")
    return {"missing_zyx": missing}


def generate(
    surface, store, destination, *, offsets, subdivide, window=None, allow_missing=False
):
    """Recompute status from a trusted local snapshot. Never edit the project."""
    surface, store, destination = map(Path, (surface, store, destination))
    d.need(
        all(
            p.is_dir() and not p.is_symlink()
            for p in (surface, store, destination.parent)
        ),
        "Use local input directories and an existing output parent",
    )
    d.need(
        not destination.exists() and not destination.is_symlink(), "Output must be new"
    )
    d.need(
        all(
            root.resolve() not in destination.resolve().parents
            for root in (surface, store)
        ),
        "Write outside the source folders",
    )
    d.need(
        isinstance(offsets, (tuple, list))
        and 1 <= len(offsets) <= 129
        and all(type(v) in (float, int) and abs(v) <= 10000 for v in offsets),
        "Expected a list of numeric offsets",
    )
    d.need(
        window is None
        or (
            isinstance(window, (tuple, list))
            and len(window) == 4
            and all(type(v) is int for v in window)
        ),
        "Window needs four integer values",
    )
    offsets = list(map(float, offsets))
    d.need(
        0 in offsets
        and len(set(offsets)) == len(offsets)
        and len(offsets) <= 129
        and all(math.isfinite(v) and abs(v) <= 10000 for v in offsets),
        "Supply distinct finite voxel offsets including zero",
    )
    d.need(
        type(subdivide) is int and 1 <= subdivide <= 128,
        "Expected integer subdivision in 1..128",
    )
    before = source_hashes(surface, store)
    vol, surf, dims = frame(surface, store)
    g, cuts = d.read_grid(surface, with_components=True)
    meta = d.metadata(surface / "meta.json")
    dimensions = meta.get("tiff_dimensions", list(g.shape[:2][::-1]))
    d.need(
        type(dimensions) is list
        and all(type(a) is int for a in dimensions)
        and dimensions == list(g.shape[:2][::-1])
        and meta.get("type", "seg") == "seg",
        "Surface type or tiff_dimensions disagree with the grid",
    )
    pt, n = d.sample_grid(g, subdivide, window, components=cuts)
    d.need(
        max(pt.shape[:2]) <= 16384
        and pt.shape[0] * pt.shape[1] * len(offsets) <= 3000000,
        "Reduce window size, offsets or subdivisions for review",
    )
    geom = hashlib.sha256(g.astype("<f4").tobytes()).hexdigest()
    del g
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        dest = Path(temp) / "review"
        dest.mkdir()
        strip = dest / "strip"
        report = d.run(
            surface,
            strip,
            offsets=offsets,
            store=store,
            subdivide=subdivide,
            window=window,
            allow_missing=allow_missing,
        )
        d.need(
            before == source_hashes(surface, store),
            "Geometry or metadata changed while reading",
        )
        blocks = d.metadata(strip / "chunks.json", 64 * d.MIB)
        missing = set(map(tuple, blocks["missing_zyx"]))
        flags = tifffile.imread(strip / "status.tif").reshape(
            (len(offsets), *pt.shape[:2])
        )
        origin = report["window_rc_hw"][:2]
        xyz32 = pt.astype("<f4")
        anchor_ok = (flags[offsets.index(0)] == 2) & (
            (xyz32 >= 0) & (xyz32 <= np.array(dims[::-1]) - 1)
        ).all(-1)
        context = {
            "volume_uuid": vol,
            "surface_uuid": surf,
            "input_xyz_sha256": geom,
            "surface_meta_sha256": before["surface/meta.json"],
            "ct_meta_sha256": before["ct/meta.json"],
            "source_sha256": before,
            "shape_zyx": dims,
            "origin_xyz": [0, 0, 0],
            "subdivide": subdivide,
            "window_rc_hw": report["window_rc_hw"],
            "offsets": offsets,
            "status_sha256": report["sha256"]["status.tif"],
            "chunks_sha256": report["sha256"]["chunks.json"],
        }
        sites = []
        collections = {}
        for k, offset in enumerate(offsets):
            for value, (kind, color) in ISSUES.items():
                for start, stop in spans(report["window_rc_hw"], subdivide, cuts):
                    bad = flags[k, :, start:stop] == value
                    if not bad.any():
                        continue
                    for rows, cols in regions(bad, LIMIT - len(sites)):
                        cols += start
                        hit = nearest(rows, cols, anchor_ok)
                        endpoints = pt[rows, cols] + offset * n[rows, cols]
                        rec = dict(
                            type=kind,
                            offset=offset,
                            pixels=len(rows),
                            strip_rc=hit,
                            **repairs(
                                value,
                                endpoints,
                                dims,
                                blocks["chunk_shape_zyx"],
                                missing,
                            ),
                        )
                        sites.append(rec)
                        if hit is None:
                            rec["reason"] = (
                                "no member has a supported zero-offset anchor"
                            )
                            continue
                        xyz = xyz32[hit].tolist()
                        rec.update(
                            control_rc=(np.asarray(hit) / subdivide + origin).tolist(),
                            surface_xyz=pt[hit].tolist(),
                            stored_xyz=xyz,
                            focus_xyz=np.rint(pt[hit]).astype(np.int64).tolist(),
                            endpoint_xyz=(pt[hit] + offset * n[hit]).tolist(),
                        )
                        cid = str(
                            uuid.uuid5(
                                uuid.NAMESPACE_URL,
                                "depth-review:" + digest_json([context, rec]),
                            )
                        )
                        i = len(collections) + 1
                        rec.update(point_id=i, collection_uuid=cid)
                        collections[str(i)] = {
                            "uuid": cid,
                            "name": f"QA{i} {kind} {offset:+g} vx ({len(rows)})",
                            "color": color,
                            "metadata": {"winding_is_absolute": False},
                            "points": {
                                str(i): {"p": xyz, "creation_time": 0, "wind_a": None}
                            },
                        }
        d.need(
            sum(v["pixels"] for v in sites) == int(np.count_nonzero(flags >= 3)),
            "Unexpected status outside component columns",
        )
        if collections:
            write(
                dest / "markers.json",
                {
                    "vc_pointcollections_json_version": "1",
                    "coordinates": {"volume_uuid": vol, "scale_factor": 1.0},
                    "collections": collections,
                },
            )
        result = {
            "context": context,
            "issued": len(collections),
            "omitted": len(sites) - len(collections),
            "issues": sites,
            "missing_geometry": report["vertices"]["missing"],
            "undefined_normals": report["vertices"]["no_normal"],
        }
        write(dest / "sites.json", result)
        values = tifffile.imread(strip / "depth.tif").reshape(flags.shape)
        (dest / "focus.html").write_text(
            review_page(result, flags, values), encoding="utf-8"
        )
        d.need(
            not destination.exists() and not destination.is_symlink(),
            "Output already exists",
        )
        dest.rename(destination)
    return result


def verify(surface, store, destination):
    """Regenerate from the same input snapshots and compare before a marker is used."""
    folder = Path(destination)
    d.need(
        folder.is_dir() and not folder.is_symlink(), "Expected a previous review folder"
    )
    d.need(
        all(
            root.resolve() != folder.resolve()
            and root.resolve() not in folder.resolve().parents
            for root in (Path(surface), Path(store))
        ),
        "Keep reviews outside the sources",
    )
    previous = d.metadata(folder / "sites.json", 64 * d.MIB)
    ctx = previous.get("context")
    d.need(
        isinstance(ctx, dict)
        and all(
            k in ctx for k in ["window_rc_hw", "offsets", "subdivide", "source_sha256"]
        ),
        "Expected the saved review context",
    )
    d.need(
        source_hashes(Path(surface), Path(store)) == ctx["source_sha256"],
        "Stale review. Geometry or metadata changed. Generate a new review",
    )
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp) / "comparison"
        result = generate(
            surface,
            store,
            work,
            offsets=ctx["offsets"],
            window=ctx["window_rc_hw"],
            subdivide=ctx["subdivide"],
            allow_missing=True,
        )
        d.need(
            result["context"]["chunks_sha256"] == ctx.get("chunks_sha256"),
            "Stale review. CT blocks or availability changed. Generate a new review",
        )
        d.need(not (folder / "strip").is_symlink(), "Unexpected strip link")
        for path in sorted(work.rglob("*")):
            if path.is_file():
                old = folder / path.relative_to(work)
                d.need(
                    old.is_file()
                    and not old.is_symlink()
                    and old.stat().st_size == path.stat().st_size
                    and sha(old) == sha(path),
                    f"Review differs at {path.relative_to(work)}. Regenerate before use",
                )
        if not result["issued"]:
            d.need(
                not (folder / "markers.json").exists()
                and not (folder / "markers.json").is_symlink(),
                "Unexpected marker file",
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--offsets", type=float, nargs="+")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild and verify an existing review with its saved parameters",
    )
    parser.add_argument("--subdivide", type=int)
    parser.add_argument("--window", type=int, nargs=4)
    parser.add_argument("--allow-missing", action="store_true")
    try:
        args = vars(parser.parse_args())
        if args.pop("check"):
            if (
                args["offsets"]
                or args["subdivide"] is not None
                or args["window"]
                or args["allow_missing"]
            ):
                parser.error("Use --check alone with the same three paths")
            r = verify(args["surface"], args["store"], args["destination"])
            print("Review matches this export, volume metadata and sampled blocks.")
        else:
            if args["offsets"] is None:
                parser.error("Supply --offsets including zero, or use --check")
            if args["subdivide"] is None:
                args["subdivide"] = 1
            r = generate(**args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(r["issued"], "markers,", r["omitted"], "unanchored components")
    for issue in r["issues"]:
        if "focus_xyz" in issue:
            print(
                f"QA{issue['point_id']} {issue['type']} {issue['offset']:+g} vx ({issue['pixels']})",
                ", ".join(map(str, issue["focus_xyz"])),
            )


if __name__ == "__main__":
    main()
