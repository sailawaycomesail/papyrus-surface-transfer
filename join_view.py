# SPDX-License-Identifier: MIT
"""Inspect two saved edits on the same parent in a self-contained CT viewer."""

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from field_join import join_fields
from field_return import (
    apply,
    h,
    load_field,
    read_doc,
    read_grid,
    read_store,
    require,
    volume,
)
from locator_view import lines, surface

HERE = Path(__file__).resolve().parent


def png(pixels):
    buf = BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG", compress_level=9)
    return b64encode(buf.getvalue()).decode("ascii")


def samples(ct, xyz):
    position = surface(xyz, step=24)
    require(np.array_equal(position[::24, ::24], xyz), "Control interpolation mismatch")
    return map_coordinates(
        ct, np.moveaxis(position[..., ::-1], -1, 0), order=1, output=np.float64
    )


def view(field, edit, include_rim, target=None, expected=None):
    spec, parent, _, local = load_field(field)
    ct = volume(field, spec)
    if edit.suffix == ".vcobj":
        points, meta = read_store(edit, spec)
    else:
        points, meta = read_grid(edit, spec["local_shape_rc"])
    try:
        _result, report = apply(
            spec, parent, local, points, meta, include_rim=include_rim
        )
    except ValueError as ex:
        if expected is None or expected != {"accepted": False, "reason": str(ex)}:
            raise
        status = str(ex)
    else:
        if expected is not None:
            require(
                expected["xyz_sha256"] == report["xyz_sha256"] and expected["accepted"],
                "Different parent",
            )
        status = "Returned"
    start = spec["grid_origin_rc"]
    delta = points.astype("f8") - local
    length = np.linalg.norm(delta, axis=2)
    if target is None:
        i, j = map(int, np.unravel_index(length.argmax(), length.shape))
    else:
        i, j = (v - first for v, first in zip(target, start, strict=True))
    require(
        0 <= i < len(local) and 0 <= j < local.shape[1] and length[i, j] > 0,
        "Choose a moved control",
    )
    z = int(np.rint(local[i, j, 2]))
    require(0 <= z < len(ct), "Section outside the scan")
    before, after = local.astype("f8"), points.astype("f8")
    old, new = samples(ct, before), samples(ct, after)
    roi = (
        slice(start[0], start[0] + len(local)),
        slice(start[1], start[1] + local.shape[1]),
    )
    missing = np.pad((parent < 0).any(axis=2), 1, constant_values=True)
    outside = (
        np.argwhere(
            missing[
                start[0] : start[0] + len(local) + 2,
                start[1] : start[1] + local.shape[1] + 2,
            ]
        )
        - 1
    )
    # A flat pixel change measures the same CT sampled at a different position.
    # No display window is used to compute the absolute signal difference.
    diff = np.abs(new - old)
    return {
        "origin": spec["origin_xyz"],
        "start": start,
        "side": len(local),
        "selected": [i, j],
        "shape": spec["shape_zyx"],
        "surface": spec["segment"],
        "sample": spec["sample"],
        "scan": spec["target"],
        "pitch": spec["voxel_um"],
        "parent": spec["parent_shape_rc"],
        "base_xyz": parent[roi].reshape(-1, 3).tolist(),
        "delta": delta.reshape(-1, 3).tolist(),
        "changed": int((length > 0).sum()),
        "rim": int((length > 0).sum() - (length[1:-1, 1:-1] > 0).sum()),
        "abs_mean": float(diff.mean()),
        "abs_max": float(diff.max()),
        "missing": outside.tolist(),
        "status": status,
        "original": old,
        "saved": new,
        "before": lines(before, z),
        "after": lines(after, z),
        "z": z + spec["origin_xyz"][2],
        "xy": ct[z].copy(),
        "original_hash": h(local.tobytes()),
        "saved_hash": h(points.tobytes()),
        "ct_hash": spec["ct_sha256"],
    }


def paired_contrast(first, second):
    """One display window per modality and no change of window after the edit."""

    def window(key):
        x = np.concatenate((first[key].ravel(), second[key].ravel()))
        lo, hi = np.percentile(x, [1, 99])
        require(hi > lo, "No display range in this pair")
        return [float(lo), float(hi)]

    def gray(a, bounds):
        lo, hi = bounds
        return png(
            np.clip(np.rint((a.astype("f8") - lo) * 255 / (hi - lo)), 0, 255).astype(
                "u1"
            )
        )

    flat, cut = window("original"), window("xy")
    for item in (first, second):
        item["window"] = flat
        item["original"] = gray(item["original"], flat)
        item["saved"] = gray(item["saved"], flat)
        item["xy"] = {
            "png": gray(item["xy"], cut),
            "window": cut,
            "shape": list(item["xy"].shape),
        }


def personal(fields, include_rim):
    require(len(fields) == 2, "Use two FIELD EDIT pairs")
    status = join_fields(fields, include_rim=include_rim)
    views = {}
    for key, (field, edit) in zip(("A", "B"), fields, strict=True):
        v = view(field, edit, include_rim)
        require(
            any(
                p["edited_xyz_sha256"] == v["saved_hash"]
                and p["ct_sha256"] == v["ct_hash"]
                and p["grid_origin_rc"] == v["start"]
                for p in status["parts"]
            ),
            "Input changed during inspection",
        )
        views[key] = v
    require(
        status == join_fields(fields, include_rim=include_rim),
        "Inputs changed during inspection",
    )
    paired_contrast(views["A"], views["B"])
    return {"views": views, "sets": [decision(status, ["A", "B"])], "experiment": False}


def decision(report, ids):
    return {
        "ids": ids,
        "status": report["status"],
        "changed": report["changed"],
        "cells": report["affected_cells"],
        "conflicts": [p["parent_rc"] for p in report["conflicts"]],
        "unsafe": [p["parent_rc"] for p in report["unsafe_cells"]],
        "digest": report["xyz_sha256"],
    }


def experiment(base):
    from aim_replay import DATA, cases
    from aim_groups import part

    groups = read_doc(DATA / "groups.json")["disjoint"]
    views = {}
    for row in cases():
        key = row["id"]
        field, _out, edit = part(base, key)
        v = view(field, edit, True, row["query"], row["include_rim"])
        require(
            v["ct_hash"] == row["ct_sha256"]
            and v["saved_hash"] == row["edited_local_xyz_sha256"],
            "Different CT or local edit",
        )
        views[key] = v
    for i in range(1, 21):
        paired_contrast(views[f"{i:02d}-nearest"], views[f"{i:02d}-locator"])
    sets = []
    for name, record in sorted(groups.items()):
        if not name.endswith("-locator"):
            continue
        result = read_doc(base / name / "join.json")
        require(
            result["status"] == record["status"] == "ok"
            and result["xyz_sha256"] == record["xyz_sha256"]
            and result["changed"] == record["changed"],
            "Different joined surface",
        )
        sets.append(decision(result, record["inputs"]))
    return {"experiment": True, "views": views, "sets": sets}


def write(out, obj):
    payload = json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    require("<" not in payload and ">" not in payload, "Invalid field label")
    pattern = "/*DATA*/null"
    template = (HERE / "join_template.html").read_text(encoding="utf-8")
    require(template.count(pattern) == 1, "Wrong template")
    with out.open("x", encoding="utf-8") as f:
        f.write(template.replace(pattern, payload))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New local HTML file")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--field",
        nargs=2,
        type=Path,
        action="append",
        metavar=("FIELD", "EDIT"),
        help="Use twice. Each EDIT is a local untrimmed TIFXYZ or closed store.",
    )
    mode.add_argument(
        "--experiment",
        type=Path,
        help="Regenerate the published viewer from the output of aim_groups.py",
    )
    p.add_argument(
        "--include-rim",
        action="store_true",
        help="Confirm rim movement and check adjoining cells",
    )
    a = p.parse_args()
    if a.field:
        require(
            all(
                not a.output.resolve().is_relative_to(f.resolve())
                for part in a.field
                for f in part
            ),
            "Write outside all inputs",
        )
        obj = personal(a.field, a.include_rim)
    else:
        require(not a.include_rim, "The recorded example has a fixed rim policy")
        require(
            not a.output.resolve().is_relative_to(a.experiment.resolve()),
            "Write outside the experiment",
        )
        obj = experiment(a.experiment)
    write(a.output, obj)


if __name__ == "__main__":
    main()
