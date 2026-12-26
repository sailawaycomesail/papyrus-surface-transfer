# SPDX-License-Identifier: MIT
"""Check and compose independent VC3D field returns against a single pinned parent."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

import field_return as fr

RESULTS = Path(fr.__file__).resolve().parent / "results"
BINDINGS = "6733570847667a7d1bfb401e9f7198fc7cca7fa457b6c04c557e9e0e2be1426e"


def digest(a):
    """Hash the complete row-major XYZ array, including (-1,-1,-1) holes."""
    return fr.h(a.astype("<f4", copy=False).tobytes())


def doc_bytes(doc):
    return (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def checked_doc(path, pin):
    raw = fr.blob(path)
    fr.require(fr.h(raw) == pin, "Published manifest checksum mismatch")
    return json.loads(raw)


def _metadata(path):
    def unique(pairs):
        obj = dict(pairs)
        fr.require(len(obj) == len(pairs), "Ambiguous duplicate JSON keys")
        return obj

    doc = json.loads(fr.blob(path), object_pairs_hook=unique)
    fr.require(isinstance(doc, dict), "Expected a JSON object")
    doc_bytes(doc)  # Reject nonfinite JSON numbers even in nested metadata.
    return doc


def _field(root, results):
    """Pin the parent before consulting any user-supplied grid dimensions."""
    for d in (root, root / "ct.zarr", root / "local.tifxyz", root / "parent.tifxyz"):
        fr.require(
            d.is_dir() and not d.is_symlink(), "Expected plain field directories"
        )
    spec = _metadata(root / "field.json")
    sample = spec["sample"]
    catalog = checked_doc(results / "projects/remote.json", BINDINGS)["samples"]
    fr.require(sample in catalog, "Unknown sample")
    binding = catalog[sample]
    source = checked_doc(
        results / "selected" / (sample + ".json"), binding["manifest_sha256"]
    )
    rows = [g for g in source["grids"] if g["segment"] == spec["segment"]]
    fr.require(len(rows) == 1, "Unknown parent segment")
    grid = rows[0]
    fr.require(
        type(spec["level"]) is int
        and spec["target"] == binding["volume"]
        and spec["voxel_um"] == binding["pitch_um"]
        and spec["source_url"] == binding["url"] + "/"
        and spec["parent_directory"] == grid["directory"]
        and spec["parent_shape_rc"] == grid["shape_rc"]
        and spec["parent_files"] == grid["sha256"]
        and spec["scale"] == grid["scale"],
        "Field differs from the published scan or parent grid",
    )
    checked, parent, meta, local = fr.load_field(root)
    fr.require(checked == spec, "Field metadata changed during read")
    side, width = spec["local_shape_rc"]
    r, c = spec["grid_origin_rc"]
    k = side // 2
    fr.require(
        side == width == 2 * k + 1
        and spec["center_rc"] == [r + k, c + k]
        and all(type(x) is int for x in spec["center_rc"])
        and re.fullmatch("[0-9a-f]{64}", spec["ct_sha256"]),
        "Invalid field size, center or CT digest",
    )
    suffix = f"{sample}-{spec['target']}-{spec['segment']}-r{r}-c{c}-{k}-{spec['ct_sha256'][:12]}"
    fr.require(
        spec["surface"] == "local-" + suffix and spec["volume"] == "field-" + suffix,
        "Incorrect field identity",
    )
    # Reconstruct the balanced 24-voxel margins used in field_project.source.
    xyz = parent[r : r + side, c : c + side]
    lower = np.floor(xyz.min((0, 1))).astype(int) - 24
    span = np.ceil(xyz.max((0, 1))).astype(int) + 25 - lower
    size = ((span + 15) // 16) * 16
    origin = lower - (size - span) // 2
    fr.require(
        spec["shape_zyx"] == size[::-1].tolist()
        and spec["origin_xyz"] == origin.tolist()
        and (origin[::-1] + size[::-1] <= binding["shape_zyx"]).all(),
        "Incorrect level-zero crop frame",
    )
    fr.require(
        fr.read_doc(root / "ct.zarr/.zattrs") == {"_ARRAY_DIMENSIONS": ["z", "y", "x"]},
        "Unexpected CT axes",
    )
    fr.volume(root, spec)
    return spec, parent, meta, local


def _attributes(a, uid, scale):
    points = a[a[..., 0] >= 0]
    return {
        "format": "tifxyz",
        "type": "seg",
        "uuid": uid,
        "scale": scale,
        "bbox": [points.min(0).tolist(), points.max(0).tolist()],
    }


def _grid(folder, shape):
    fr.require(
        folder.is_dir() and not folder.is_symlink(), "Expected a plain grid directory"
    )
    meta = _metadata(folder / "meta.json")
    data, attrs = fr.read_grid(folder, shape)
    fr.require(attrs == meta, "Grid metadata changed during read")
    for name in fr.COMPONENTS[:3]:
        with tifffile.TiffFile(folder / name) as src:
            fr.require(
                src.pages[0].tags.valueof("Orientation", 1) == 1,
                "Unexpected TIFF orientation",
            )
    return data, attrs


def _replay(field, result, edit, results):
    spec, parent, meta, local = _field(field, results)
    fr.require(
        result.is_dir() and not result.is_symlink(), "Expected a plain return directory"
    )
    if edit.suffix == ".vcobj":
        changed, attrs = fr.read_store(edit, spec)
    else:
        changed, attrs = _grid(edit, spec["local_shape_rc"])
    fr.require(
        isinstance(attrs.get("coordinates"), dict)
        and type(attrs["coordinates"].get("scale_factor")) in (float, int),
        "Invalid edit frame",
    )
    # A successful return may already have moved the rim. Recheck the full ring.
    expected, report = fr.apply(spec, parent, local, changed, attrs, include_rim=True)
    raw = fr.blob(result / "return.json")
    fr.require(
        raw == doc_bytes(report), "return.json differs from replay of the saved edit"
    )
    name = meta["uuid"] + "-field-" + report["xyz_sha256"][:12]
    folder = result / (name + ".tifxyz")
    fr.require(
        {f.name for f in result.iterdir()} == {folder.name, "return.json"}
        and not folder.is_symlink()
        and folder.is_dir()
        and {f.name for f in folder.iterdir()} == set(fr.COMPONENTS),
        "Expected only return.json and its single original TIFXYZ grid",
    )
    actual, returned = _grid(folder, spec["parent_shape_rc"])
    fr.require(
        returned == _attributes(expected, name, spec["scale"]),
        "Wrong returned grid identity, spacing or bounds",
    )
    fr.require(
        actual.tobytes() == expected.tobytes(),
        "Returned parent bytes differ from replay, including holes or untouched controls",
    )
    source = {
        "surface_uuid": report["surface_uuid"],
        "ct_sha256": spec["ct_sha256"],
        "grid_origin_rc": spec["grid_origin_rc"],
        "local_shape_rc": spec["local_shape_rc"],
        "edited_xyz_sha256": digest(changed),
        "xyz_sha256": report["xyz_sha256"],
        "return_sha256": fr.h(raw),
        "changed": report["changed"],
        "boundary_moved": report["boundary_moved"],
        "max_motion_voxels": report["max_motion_voxels"],
    }
    identity = {
        key: spec[key]
        for key in (
            "sample",
            "segment",
            "target",
            "scale",
            "voxel_um",
            "parent_shape_rc",
            "parent_directory",
            "parent_files",
        )
    }
    identity["parent_xyz_sha256"] = digest(parent)
    moves = report["edits"]
    for move in moves:
        rc = tuple(move["local_rc"])
        move["delta"] = tuple(changed[rc].astype("f8") - local[rc])
    return identity, parent, source, moves


def _edges(quads):
    return np.stack(
        (
            quads[:, 1] - quads[:, 0],
            quads[:, 3] - quads[:, 2],
            quads[:, 2] - quads[:, 0],
            quads[:, 3] - quads[:, 1],
        ),
        axis=1,
    )


def _deformation(before, after, cells):
    """Apply field_return.check_faces to every touched cell, recording the worst geometry."""
    if not cells:
        return {}, []
    # NW, NE, SW, SE, each in the original parent coordinates.
    rc = np.asarray(cells)[:, None, :] + np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    indices = (rc[..., 0], rc[..., 1])
    a, b = (grid[indices].astype("f8") for grid in (before, after))
    fr.require((a >= 0).all() and (b >= 0).all(), "Incomplete affected cell")
    u, v = _edges(a), _edges(b)

    def corners(e):
        return np.cross(e[:, :2, None, :], e[:, None, 2:, :]).reshape(len(e), 4, 3)

    def dot(x, y):
        return (x * y).sum(axis=-1)

    x, y = corners(u), corners(v)
    p, q = zip(*combinations(range(4), 2), strict=True)
    length2 = dot(y, y)
    align = dot(x, y)
    coherence = dot(y[:, p], y[:, q])
    bad = (length2.min(1) <= 1e-4) | (align.min(1) <= 0) | (coherence.min(1) <= 0)
    failed = []
    for idx in np.flatnonzero(bad):
        try:
            fr.check_faces(a[idx].reshape(2, 2, 3), b[idx].reshape(2, 2, 3))
        except ValueError as exc:
            failed.append({"parent_rc": list(cells[idx]), "reason": str(exc)})
        else:
            raise ValueError("Corner checks disagree")
    lengths = np.linalg.norm(v, axis=-1) - np.linalg.norm(u, axis=-1)
    differential = np.linalg.norm(v - u, axis=-1)
    i, j = np.unravel_index(differential.argmax(), differential.shape)

    def least_cosine(dot_product, a2, b2):
        denom = np.sqrt(a2 * b2)
        return float((dot_product / denom).min()) if (denom > 0).all() else None

    return {
        "min_squared_normal": float(length2.min()),
        "min_before_after_cosine": least_cosine(align, dot(x, x), length2),
        "min_corner_pair_cosine": least_cosine(coherence, length2[:, p], length2[:, q]),
        "max_edge_length_change_voxels": float(np.abs(lengths).max()),
        "max_neighbor_delta_voxels": float(differential[i, j]),
        "worst_edge_rc": rc[i, [(0, 1), (2, 3), (0, 2), (1, 3)][j]].tolist(),
    }, failed


def _combine(identity, parent, sources):
    # Compare exact returned float32 triples in the common parent frame.
    votes = defaultdict(lambda: defaultdict(set))
    motions = defaultdict(set)
    for key, (_, moves) in sources.items():
        for move in moves:
            addr = tuple(move["parent_rc"])
            value = np.array(move["after_xyz"], dtype="<f4").tobytes()
            votes[addr][value].add(key)
            motions[addr, value].add(move["delta"])
    edits, conflicts = [], []
    touched = defaultdict(set)
    result = parent.copy()
    for rc, choices in sorted(votes.items()):
        choices_out = []
        for value, keys in sorted(choices.items()):
            xyz = np.frombuffer(value, dtype="<f4")
            choices_out.append({"after_xyz": xyz.tolist(), "sources": sorted(keys)})
            for dr, dc in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
                touched[(rc[0] + dr, rc[1] + dc)].update(keys)
        info = {"parent_rc": list(rc), "before_xyz": parent[rc].tolist()}
        if len(choices_out) > 1:
            conflicts.append(dict(info, options=choices_out))
        else:
            edits.append({**info, **choices_out[0]})
            result[rc] = edits[-1]["after_xyz"]
    cells = sorted(touched)
    shared = [list(key) for key in cells if len(touched[key]) > 1]
    rounded = sorted({rc for (rc, _), deltas in motions.items() if len(deltas) > 1})
    report = {
        "pre_rounding_differences": len(rounded),
        "pre_rounding_differences_rc": [list(rc) for rc in rounded],
        "format": "villa-field-join-1",
        **identity,
        "parts": [sources[k][0] for k in sorted(sources)],
        "status": "conflict" if conflicts else "ok",
        "changed": len(edits),
        "edits": edits,
        "conflicts": conflicts,
        "affected_cells": len(cells),
        "shared_cells": len(shared),
        "shared_cells_rc": shared,
        "unsafe_cells": [],
        "deformation": None,
        "shared_deformation": None,
        "max_motion_voxels": None,
        "xyz_sha256": None,
        "directory": None,
    }
    if conflicts:
        return report, None
    report["deformation"], failed = _deformation(parent, result, cells)
    report["shared_deformation"] = (
        _deformation(parent, result, [tuple(rc) for rc in shared])[0]
        if shared
        else None
    )
    report["unsafe_cells"] = failed
    if failed:
        report["status"] = "unsafe"
        return report, None
    delta = np.asarray(
        [np.subtract(m["after_xyz"], m["before_xyz"]) for m in edits]
    ).reshape(-1, 3)
    report["max_motion_voxels"] = float(np.linalg.norm(delta, axis=1).max(initial=0))
    fr.require(
        report["max_motion_voxels"] <= fr.LIMIT, "Merged motion exceeds four voxels"
    )
    report["xyz_sha256"] = digest(result)
    name = identity["parent_directory"].removesuffix(".tifxyz")
    report["directory"] = name + "-field-" + report["xyz_sha256"][:12] + ".tifxyz"
    return report, result


def _write(out, report, result):
    with TemporaryDirectory(dir=out.parent) as tmp:
        grid = Path(tmp) / report["directory"]
        grid.mkdir()
        meta = _attributes(result, grid.stem, report["scale"])
        fr.store_doc(grid / "meta.json", meta)
        for i, k in enumerate(fr.COMPONENTS[:3]):
            tifffile.imwrite(
                grid / k,
                result[..., i].copy(),
                metadata=None,
                software=False,
                photometric="minisblack",
            )
        actual, attrs = _grid(grid, report["parent_shape_rc"])
        fr.require(
            digest(actual) == report["xyz_sha256"] and attrs == meta,
            "Joined grid readback failed",
        )
        receipt = Path(tmp) / "join.json"
        fr.store_doc(receipt, report)
        # Exclusive mkdir reserves a fresh directory. Never replace a pre-existing path.
        out.mkdir()
        grid.rename(out / grid.name)
        receipt.rename(out / receipt.name)


INPUT_ERRORS = (
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    OSError,
    ValueError,
    OverflowError,
    RuntimeError,
    sqlite3.Error,
)


def join(parts, output=None, *, results=RESULTS):
    """Return a JSON-ready decision. Each part is (field, return folder, saved edit)."""
    paths = [tuple(map(Path, p)) for p in parts]
    fr.require(
        len(paths) >= 2 and all(len(p) == 3 for p in paths),
        "Supply at least two FIELD RETURN EDIT triples",
    )
    if output is not None:
        out = Path(output)
        fr.require(
            not os.path.lexists(out)
            and out.parent.is_dir()
            and not out.parent.is_symlink(),
            "Choose a fresh output in an existing directory",
        )
        for part in paths:
            for p in part:
                fr.require(
                    not out.resolve().is_relative_to(p.resolve()),
                    "Keep output outside the input directories",
                )
    sources = {}
    base = None
    for index, part in enumerate(paths, 1):
        try:
            identity, parent, source, edits = _replay(*part, Path(results))
            if base is None:
                base, reference = identity, parent
            fr.require(
                identity == base, "Inputs belong to different parent grids or scans"
            )
            key = fr.h(doc_bytes(source))
            sources[key] = ({**source, "id": key}, edits)
        except INPUT_ERRORS as exc:
            raise ValueError(f"Part {index}: {exc}") from exc
    report, result = _combine(base, reference, sources)
    if output is not None and result is not None:
        _write(out, report, result)
    return report


def join_fields(fields, output=None, *, include_rim=False, results=RESULTS):
    """Check local edits first. No intermediate full grids are kept."""
    fields = [tuple(map(Path, p)) for p in fields]
    fr.require(
        len(fields) >= 2 and all(len(p) == 2 for p in fields),
        "Supply at least two FIELD EDIT pairs",
    )
    with TemporaryDirectory() as work:
        parts = []
        for i, (root, edit) in enumerate(fields, 1):
            dest = Path(work) / str(i)
            try:
                fr.return_edit(root, edit, dest, include_rim=include_rim)
            except INPUT_ERRORS as exc:
                raise ValueError(f"Field {i}: {exc}") from exc
            parts.append((root, dest, edit))
        return join(parts, output, results=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--field",
        action="append",
        nargs=2,
        type=Path,
        metavar=("FIELD", "EDIT"),
        help="Use the original field and an untrimmed export or closed store",
    )
    parser.add_argument(
        "--include-rim",
        action="store_true",
        help="Allow --field boundary edits only after checking the surrounding parent cells",
    )
    group.add_argument(
        "--part",
        "--proof",
        action="append",
        nargs=3,
        type=Path,
        metavar=("FIELD", "RETURN", "EDIT"),
        help="Replay a prior field_return result against its field and saved edit",
    )
    parser.add_argument(
        "--results", type=Path, default=RESULTS, help="Published results directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write a new TIFXYZ and join.json on acceptance only",
    )
    args = parser.parse_args(argv)
    try:
        if args.field:
            report = join_fields(
                args.field,
                args.output,
                include_rim=args.include_rim,
                results=args.results,
            )
        else:
            fr.require(not args.include_rim, "Use --include-rim with --field only")
            report = join(args.part, args.output, results=args.results)
    except (ValueError, OSError) as exc:
        report = {"status": "invalid", "reason": str(exc)}
    print(doc_bytes(report).decode(), end="")
    return {"ok": 0, "conflict": 1, "unsafe": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
