# SPDX-License-Identifier: MIT
"""Recompute the real edit and synthetic comparisons, optionally from source CT."""

from __future__ import annotations

import argparse
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

import field_return as field
import fieldmap_build as builder
import fieldmap_geometry as geo
import fine_projection as fine
import fine_return
from field_return import require
from local_source import checked, digest
import support_compare as compare
import support_render as renderer
import support_plan as support

ROOT = Path(__file__).resolve().parent / "results/support"
PINS = {
    "protocol.json": "413d7550c06e4fc869721e6e1830754f60203fe1dac904c91cede2328c67935e",
    "measurements.json": "33e6dfd2fa360ca74f8ec29e415ae31de4b8a962ec85db5468f8f5bc2c5b3dc4",
    "cases.json": "e85cdc5dbc55409bec79f48bb2a447d2a278b61dd567d3f4c2fae166d1013141",
    "stacks.npz": "9e944a7d81bf91710376067a724d2d93400ffce62e1341260ce7176986450ae5",
    "exports.zip": "db569ed4f95058d28c54f47fdcc93c4a0183430b1e7c3e053bc63b0197233b3f",
    "trial/objects.json": "7a0218aa5afa8ef67088c7383364c7d0d54c6299bbb2a30d5c2f53c2d6c34d38",
}


def load(k):
    return json.loads(checked(ROOT / k, PINS[k]))


def inputs():
    p = load("protocol.json")
    checked(Path(support.__file__), p["support_plan"])
    checked(ROOT / "trial/lock.json", p["trial_lock"])
    roster = json.loads(checked(ROOT / "trial/plan.json", p["hash"]))
    objects = load("trial/objects.json")
    t = datetime.fromisoformat(p["utc"])
    require(
        t < min(datetime.fromisoformat(e["utc"]) for e in objects["attempts"]),
        "Edit plan must predate all fresh block reads",
    )
    rows = roster["rows"]
    require(
        len(rows) == 8 and {r["segment"] for r in rows} == set(geo.SEGMENTS),
        "Wrong roster",
    )
    results = load("measurements.json")["rows"]
    require(
        [(r["segment"], m) for r in rows for m in compare.MODES]
        == [(x["segment"], x["mode"]) for x in results],
        "Missing or reshuffled outcome",
    )
    return rows, results, objects["sha256"]


def unpack(z, row, x, folder, base):
    mode = x["mode"]
    seg = row["segment"]
    path = folder / (mode + ".tifxyz")
    if mode == "stress":
        moved = base.copy()
        moved[..., 1] += row["motion_y"]
        spec = json.loads(z.read(seg + "/field.json"))
        fine.write_grid(path, moved, spec["surface"], spec["volume"], spec["scale"])
    else:
        path.mkdir()
        for name in field.COMPONENTS:
            (path / name).write_bytes(z.read(f"{seg}/{mode}.tifxyz/{name}"))
    return path


def rebuild(cache):
    """Yield the locked row, recorded result and a checked case for all 24 edits."""
    rows, results, all_pins = inputs()
    with ZipFile(BytesIO(checked(ROOT / "exports.zip", PINS["exports.zip"]))) as z:
        for i, row in enumerate(rows):
            with TemporaryDirectory() as td:
                folder = Path(td)
                root = folder / "field"
                report = builder.build(
                    row["segment"], row["center_rc"], cache=cache, output=root
                )
                require(
                    report["charged_bytes"] == 0
                    and report["verified"]
                    and report["sha256"]
                    == {k: all_pins[k] for k in report["source_plan"]["objects"]},
                    "Trial source mismatch",
                )
                require(
                    (root / "field.json").read_bytes()
                    == z.read(row["segment"] + "/field.json"),
                    "Regenerated field changed",
                )
                field.store_doc(folder / "build.json", report)
                base = field.load_field(root)[3]
                for x in results[3 * i : 3 * i + 3]:
                    edit = unpack(z, row, x, folder, base)
                    case = renderer.inspect(
                        root, edit, build_report=folder / "build.json", include_rim=True
                    )
                    require(case.receipt == x["receipt"], "Changed return or geometry")
                    yield row, x, case


def _check_controls(x, row, base, edited):
    """Verify the planned intervention against the saved export and recorded actions."""
    mode = x["mode"]
    info = x["controls"]
    if mode == "stress":
        delta = edited.astype(float) - base
        require(
            info is None
            and x["shift_y"] == row["motion_y"]
            and np.all(delta == [0, row["motion_y"], 0]),
            "Wrong synthetic intervention",
        )
        return
    rc, pulses, sign = compare.goal(row, base, mode)
    aim = info["target"]
    normal = aim["hover_normal_xyz"]
    target = tuple(rc)
    observed = np.subtract(aim["hover_xyz"], aim["target_local_xyz"])
    motion = edited.astype(float) - base
    require(
        x["shift_y"] is None
        and info["confirmed"] == pulses
        and info["version"] >= 2
        and aim["target_local_rc"] == rc
        and aim["target_local_xyz"] == base[target].tolist()
        and np.linalg.norm(observed) < 1e-4
        and abs(np.linalg.norm(observed) - aim["hover_error_voxels"]) < 1e-10
        and abs(np.linalg.norm(normal) - 1) < 1e-4
        and abs(normal[1]) > 0.55
        and info["direction"] == ("pull" if sign * normal[1] < 0 else "push")
        and info["changed"] == np.count_nonzero((motion != 0).any(-1))
        and info["target_dy"] == motion[target][1]
        and abs(info["max_motion"] - np.linalg.norm(motion, axis=-1).max()) < 1e-9
        and info["readback"] == digest(edited.tobytes()),
        "Wrong intervention receipt",
    )


def _offline(z, row, x, folder):
    seg = row["segment"]
    rc = row["center_rc"]
    g = geo.geometry(geo.ROOT, seg)
    parent = g.original["fine"]
    pin = x["receipt"]["field_sha256"]
    data = z.read(seg + "/field.json")
    require(digest(data) == pin, "Unexpected field identity")
    spec = json.loads(data)
    origin, shape = g.envelope(rc)
    require(
        spec["segment"] == x["segment"] == seg
        and spec["center_rc"] == x["center_rc"] == rc
        and spec["origin_xyz"] == origin == row["origin_zyx"][::-1]
        and spec["shape_zyx"] == shape == row["shape_zyx"]
        and spec["grid_origin_rc"] == [v - 2 for v in rc]
        and spec["local_shape_rc"] == [5, 5]
        and spec["scale"] == list(geo.FINE)
        and spec["sample"] == geo.SAMPLE
        and x["selection"]
        == ("targeted" if row["group"] == "challenge" else "control"),
        "Unexpected field address or identity",
    )
    world = parent[geo.square(parent.shape[:2], rc, 2)]
    base = (world.astype(float) - origin).astype("<f4")
    require(np.array_equal(base.astype(float) + origin, world), "Inexact initial grid")
    edit = unpack(z, row, x, folder, base)
    local, meta, mode = fine_return.local_edit(spec, edit)
    _check_controls(x, row, base, local)
    target, summary = field.apply(spec, parent, base, local, meta, include_rim=True)
    proposed = support.plan(base, local, origin, shape)
    require(proposed["original"]["base"]["near"] == 0, "Original lacks support")
    returned = {}
    for method in geo.METHODS:
        grids, _ = geo.project(g, rc, target, method)
        returned[method] = {k: digest(a.tobytes()) for k, a in grids.items()}
    receipt = x["receipt"]
    require(
        receipt["plan"] == proposed
        and receipt["edit_sha256"] == digest(local.tobytes())
        and receipt["changed_controls"] == summary["changed"]
        and abs(receipt["max_motion_voxels"] - summary["max_motion_voxels"]) < 1e-9
        and receipt["input_mode"] == mode
        and receipt["returned_xyz_sha256"] == returned,
        "Changed return, support or edit",
    )
    ref = compare.reference(local, row, x["mode"])
    paired = ref is not None and proposed["status"] != "blocked"
    require(
        ref == x["reference_shift_y"]
        and x["status"] == proposed["status"]
        and paired == ("values" in x) == ("hashes" in x),
        "Unaccounted outcome",
    )
    if x["mode"] == "stress":
        require(
            ref == row["shift_y"]
            and proposed["origin_xyz"][::-1] == row["expanded_zyx"]
            and proposed["shape_zyx"] == row["expanded_shape_zyx"]
            and proposed["original"]["edited"]["outside"] == row["outside"],
            "Wrong primary comparison",
        )
    return support.mask(local, shape)


def archived():
    names = load("cases.json")
    with np.load(
        BytesIO(checked(ROOT / "stacks.npz", PINS["stacks.npz"])), allow_pickle=False
    ) as a:
        require(sorted(a.files) == sorted(compare.KEYS), "Wrong stack names")
        bundle = {k: a[k] for k in compare.KEYS}
    for k, v in bundle.items():
        require(
            v.shape == (len(names), 5, 312, 312)
            and v.dtype == (bool if k == "outside" else np.uint8),
            "Unexpected array shape or encoding",
        )
    return names, bundle


def totals(results):
    book = {}
    for mode in compare.MODES:
        rows = [r for r in results if r["mode"] == mode]
        pairs = [r["values"] for r in rows if "values" in r]
        counts = [r["receipt"]["plan"]["original"]["edited"]["outside"] for r in rows]
        group = {
            "fields": len(rows),
            "outside_fields": sum(n > 0 for n in counts),
            "outside_samples": sum(counts),
            "paired_fields": len(pairs),
            "status": {
                s: sum(r["status"] == s for r in rows)
                for s in ("extended", "unchanged", "blocked")
            },
        }
        for area in ("outside", "inside"):
            group[area] = {}
            for version in ("tight", "extended"):
                terms = [v[area][version] for v in pairs]
                peaks = [i["maximum"] for i in terms if i["maximum"] is not None]
                group[area][version] = {
                    k: sum(a[k] for a in terms)
                    for k in (
                        "samples",
                        "different",
                        "over_one",
                        "absolute_sum",
                        "zeros",
                        "reference_zeros",
                    )
                }
                group[area][version]["maximum"] = max(peaks, default=None)
        book[mode] = group
    return book


def verify(cache=None, appimage=None):
    require(
        cache is not None or appimage is None,
        "Supply original source cache with the native renderer",
    )
    rows, results, _ = inputs()
    names, stacks = archived()
    expected = {r["segment"] + "/field.json" for r in rows}
    expected.update(
        f"{r['segment']}/{m}.tifxyz/{n}"
        for r in rows
        for m in ("saved", "directed")
        for n in field.COMPONENTS
    )
    i = 0
    with ZipFile(BytesIO(checked(ROOT / "exports.zip", PINS["exports.zip"]))) as z:
        require(
            z.namelist() == sorted(expected) and z.testzip() is None,
            "Unexpected export archive",
        )
        for j, x in enumerate(results):
            with TemporaryDirectory() as td:
                mask = _offline(z, rows[j // 3], x, Path(td))
            if "values" not in x:
                continue
            require(
                names[i]
                == {
                    k: x[k]
                    for k in (
                        "segment",
                        "center_rc",
                        "mode",
                        "shift_y",
                        "reference_shift_y",
                        "status",
                        "selection",
                    )
                },
                "Wrong stack identity",
            )
            arrays = {k: v[i] for k, v in stacks.items()}
            require(
                np.array_equal(mask, arrays["outside"])
                and compare.measure(**arrays) == x["values"]
                and {k: digest(a.tobytes()) for k, a in arrays.items()} == x["hashes"],
                "Changed stack or measurement",
            )
            i += 1
    require(i == len(names) == 18, "Unexpected number of matched cases")
    summary = totals(results)
    out = {
        "results": summary,
        "credit": renderer.CREDIT,
        "native_replayed": False,
        "source_checked": False,
    }
    if cache is None:
        return out
    i = 0
    different = 0
    peak = 0
    n = 0
    for row, x, case in rebuild(cache):
        if case.receipt["plan"]["status"] == "blocked":
            continue
        ct, (before, after) = case.crop(cache)
        renderer.portable(ct, before)
        port = renderer.portable(ct, after)
        if "values" in x:
            delta = np.abs(port.astype(np.int16) - stacks["extended"][i])
            different += int(np.count_nonzero(delta))
            peak = max(peak, int(delta.max()))
            n += delta.size
            if appimage is not None:
                regenerated = compare.native_comparison(
                    case, row, x["mode"], cache, appimage
                )
                require(
                    all(
                        np.array_equal(regenerated[k], v[i]) for k, v in stacks.items()
                    ),
                    "Independent stock-app replay differs",
                )
            i += 1
    require(i == 18, "Missing paired native evidence")
    require(peak <= 1, "Portable sampler differs by more than one level")
    out.update(
        source_checked=True,
        native_replayed=appimage is not None,
        portable_vs_released={"samples": n, "different": different, "maximum": peak},
    )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--verify", action="store_true", required=True)
    cli.add_argument(
        "--cache",
        type=Path,
        help="Also authenticate the original CT and replay portable sampling",
    )
    cli.add_argument(
        "--appimage",
        type=Path,
        help="Also replay native comparisons with the pinned Linux application",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            verify(args.cache, args.appimage), indent=2, sort_keys=True, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
