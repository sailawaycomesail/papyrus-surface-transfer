# SPDX-License-Identifier: MIT
"""Rebuild the fields, replay each desktop geometry and verify two-visit joins."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from aim_replay import DATA, cases, check_aim, export
from field_join import join
from field_project import build, write_doc
from field_return import load_field, read_doc, read_grid, require, return_edit, h
from gesture_replay import xyz_hash


def part(base, key):
    folder = base / key
    return folder / "field", folder / "return", folder / "edit.tifxyz"


def prepare(base, row, cache, fetch):
    check_aim(row)
    key = row["id"]
    field, out, edit = part(base, key)
    field.parent.mkdir()
    spec = build(row["sample"], row["segment"], row["center"], 4, field, cache, fetch)
    export(row, spec, edit)
    outcome = row["include_rim"]
    try:
        report = return_edit(field, edit, out, include_rim=True)
    except ValueError as exc:
        require(
            not out.exists() and outcome == {"accepted": False, "reason": str(exc)},
            "Different refusal",
        )
        write_doc(field.parent / "refused.json", outcome)
    else:
        require(
            outcome["accepted"]
            and h((out / "return.json").read_bytes()) == outcome["report_sha256"]
            and report["xyz_sha256"] == outcome["xyz_sha256"],
            "Return differs",
        )
    return key


def combine(base, a, b, name, *, disjoint):
    # Read back both actual full-parent TIFFs. Do not take the join's edit lists as the oracle.
    pair = (a, b)
    keys = [r["id"] for r in pair]
    entry = {"inputs": keys, "sample": a["sample"], "segment": a["segment"]}
    require(
        a["parent_xyz_sha256"] == b["parent_xyz_sha256"]
        and a["segment"] == b["segment"]
        and a["sample"] == b["sample"],
        "Different parent",
    )
    if not all(r["include_rim"]["accepted"] for r in pair):
        return {
            **entry,
            "status": "unavailable",
            "refused": [r["id"] for r in pair if not r["include_rim"]["accepted"]],
        }
    parts = [part(base, key) for key in keys]
    spec, original, _, _ = load_field(parts[0][0])
    require(xyz_hash(original) == a["parent_xyz_sha256"], "Incorrect original")
    (x, y) = [
        read_grid(next(dest.glob("*.tifxyz")), spec["parent_shape_rc"])[0]
        for _, dest, _ in parts
    ]
    for r, target in zip(pair, (x, y), strict=True):
        require(
            xyz_hash(target) == r["include_rim"]["xyz_sha256"], "Different input grid"
        )
    left = (x != original).any(2)
    right = (y != original).any(2)
    collide = left & right
    differs = collide & (x != y).any(2)
    overlap = int(collide.sum())
    if disjoint:
        require(
            not overlap and left[tuple(a["query"])] and right[tuple(b["query"])],
            "Disjointness or movement lost",
        )
    entry.update(
        first=int(left.sum()),
        second=int(right.sum()),
        common_changed=overlap,
        conflicting=int(differs.sum()),
    )
    dest = base / name
    decision = join(parts, dest)
    reverse = join(parts[::-1])
    require(reverse == decision, "Order-dependent decision")
    entry["status"] = decision["status"]
    entry["pre_rounding_differences"] = decision["pre_rounding_differences"]
    if differs.any():
        actual = [p["parent_rc"] for p in decision["conflicts"]]
        require(
            decision["status"] == "conflict"
            and actual == np.argwhere(differs).tolist()
            and not dest.exists(),
            "Wrong conflict decision",
        )
        return entry
    require(
        decision["status"] == "ok" and read_doc(dest / "join.json") == decision,
        "No checked return",
    )
    expected = np.where(left[..., None], x, y)
    actual = read_grid(dest / decision["directory"], spec["parent_shape_rc"])[0]
    require(
        expected.tobytes() == actual.tobytes()
        and xyz_hash(actual) == decision["xyz_sha256"],
        "Changed a saved coordinate",
    )
    require(
        np.array_equal((original < 0).any(2), (actual < 0).any(2))
        and decision["changed"] == int((left | right).sum()),
        "Holes or change count differ",
    )
    if disjoint:
        # Also materialize the reverse order and compare every file.
        with TemporaryDirectory(dir=base) as tmp:
            other = Path(tmp) / "check"
            require(join(parts[::-1], other) == decision, "Different reverse decision")

            def files(folder):
                return {
                    str(f.relative_to(folder)): h(f.read_bytes())
                    for f in folder.rglob("*")
                    if f.is_file()
                }

            require(files(other) == files(dest), "Order-dependent files")
    return {
        **entry,
        "changed": decision["changed"],
        "holes": int((original < 0).any(2).sum()),
        "unchanged": int((~(left | right)).sum()),
        "affected_cells": decision["affected_cells"],
        "shared_cells": decision["shared_cells"],
        "xyz_sha256": decision["xyz_sha256"],
    }


def study(base, rows):
    by_key = {r["id"]: r for r in rows}
    groups = {}
    for i in range(1, len(rows) // 2 + 1, 2):
        for method in ("nearest", "locator"):
            key = f"join-{i:02d}-{i + 1:02d}-{method}"
            a, b = (by_key[f"{n:02d}-{method}"] for n in (i, i + 1))
            groups[key] = combine(base, a, b, key, disjoint=True)
    extra = {}
    for i in range(1, len(rows) // 2 + 1):
        name = f"overlap-{i:02d}"
        extra[name] = combine(
            base,
            by_key[f"{i:02d}-nearest"],
            by_key[f"{i:02d}-locator"],
            name,
            disjoint=False,
        )
    stats = {}
    for method in ("nearest", "locator"):
        ok = [
            r
            for key, r in groups.items()
            if key.endswith(method) and r["status"] == "ok"
        ]
        stats[method] = {
            "available": len(ok),
            **{
                k: sum(r[k] for r in ok)
                for k in (
                    "first",
                    "second",
                    "changed",
                    "affected_cells",
                    "holes",
                    "unchanged",
                )
            },
        }
    return {"disjoint": groups, "totals": stats, "overlap_exploratory": extra}


def native(base, study_result, binary):
    from remote_project import run

    receipts = {}
    for name, row in study_result["disjoint"].items():
        if row["status"] != "ok":
            continue
        # The temporary work tree can be large. Keep the checked receipt, one group at a time.
        with TemporaryDirectory(dir=base) as tmp:
            dest = Path(tmp) / "project"
            run(
                row["sample"],
                dest,
                binary,
                parts=[part(base, k) for k in row["inputs"]],
            )
            grid = read_doc(dest / "returned-grid.json")
            require(
                grid["xyz_sha256"] == row["xyz_sha256"]
                and grid["changed"] == row["changed"],
                "Wrong native grid",
            )
            require(
                read_doc(dest / "returned/join.json")
                == read_doc(base / name / "join.json"),
                "Native join changed",
            )
            receipts[name] = {"grid": grid, "native": read_doc(dest / "rejoin.json")}
    return receipts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New working directory")
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument(
        "--fetch", action="store_true", help="Fetch missing public crop data"
    )
    p.add_argument(
        "--binary", type=Path, help="Also run the trusted local remote_store executable"
    )
    args = p.parse_args()
    base = args.output
    rows = cases()
    base.mkdir()
    for row in rows:
        print(prepare(base, row, args.cache, args.fetch), flush=True)
    study_result = study(base, rows)
    write_doc(base / "groups.json", study_result)
    require(study_result == read_doc(DATA / "groups.json"), "Group results changed")
    if args.binary:
        receipts = native(base, study_result, args.binary)
        write_doc(base / "native.json", receipts)
        require(receipts == read_doc(DATA / "native.json"), "Native receipts changed")
    print(json.dumps(study_result["totals"], indent=2))


if __name__ == "__main__":
    main()
