# SPDX-License-Identifier: MIT
"""Check the five shifted controls or all prepared starters, including rejoining the full grid."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from field_locator import RESULTS, locate
from field_project import build, check, read, write_doc
from field_return import apply, load_field, read_grid, read_store, volume


def first():
    chosen = {}
    for row in read(RESULTS / "outcomes.json")["rows"]:
        if row["sample"] in chosen:
            continue
        for item in row["records"]:
            if item["locator"] and item["q"] != item["locator"][0][1:]:
                chosen[row["sample"]] = (row["segment"], item["q"], item["locator"][0])
                break
    return chosen


def invoke(program, *args):
    process = subprocess.run(
        [str(program), *map(str, args)], capture_output=True, timeout=120, check=False
    )
    if process.returncode:
        raise RuntimeError(process.stderr.decode()[-512:])
    return json.loads(process.stdout)


def probe(s, seg, q, pick, folder, args):
    plan = locate(s, seg, q)
    check(plan["choice"] == pick, "Placement changed")
    field = folder / "field"
    if args.starters:
        from field_starter import build as assemble

        spec = assemble(s, seg, field, args.cache, args.fetch)
    else:
        spec = build(s, seg, pick[1:], pick[0], field, args.cache, args.fetch)
    check(
        all(
            spec[key] == plan[key]
            for key in ["center_rc", "origin_xyz", "shape_zyx", "target"]
        ),
        "Different field",
    )
    m, parent, _, local = load_field(field)
    a, b = plan["requested_local_rc"]
    check(
        np.array_equal(
            local[a, b] + np.asarray(spec["origin_xyz"], dtype="f4"), parent[tuple(q)]
        ),
        "Wrong requested control",
    )
    ct = volume(field, spec)
    levels = ct[tuple(np.rint(local[..., ::-1]).astype(int).transpose(2, 0, 1))]
    if args.starters:
        native = invoke(args.tools / "field_store", "check", field)
    elif args.appimage:
        from field_desktop import build as import_with_desktop

        imported = folder / "desktop"
        import_with_desktop(field, imported, args.appimage)
        field = imported
        check(read(field / "field.json") == spec, "Unexpected desktop field identity")
        native = invoke(args.tools / "field_store", "check", field)
    else:
        native = invoke(args.tools / "field_store", "create", field)
    check(
        native == invoke(args.tools / "field_store", "check", field)
        and native["ct_sha256"] == spec["ct_sha256"]
        and native["controls"] == levels.size,
        "Native CT or geometry mismatch",
    )
    before, metadata = read_store(field / "surfaces.vcobj", m)
    check(np.array_equal(before, local), "Store geometry changed")
    whole = local.copy()
    whole[..., 2] += 0.5
    lifted, stamp = apply(m, parent, local, whole, metadata, include_rim=True)
    r, c = m["grid_origin_rc"]
    n = len(local)
    expected = parent.copy()
    expected[r : r + n, c : c + n, 2] += 0.5
    check(
        stamp["changed"] == n * n
        and stamp["boundary_moved"]
        and lifted.tobytes() == expected.tobytes(),
        "Unexpected rim return",
    )
    del lifted, expected
    run = folder / "copy"
    obs = invoke(
        args.tools / "harbor_edit",
        field / (s + ".vcproj"),
        run,
        field / "local.tifxyz",
        "--at",
        a,
        b,
    )
    check(obs["surfaces"][0]["control_rc"] == [a, b], "Different native control")
    check(
        obs["stale_write_rejected"] and obs["reference_checked"], "Version check failed"
    )
    digests = {}
    for stage, dz in [("edited", 0.5), ("restored", 0.0)]:
        files = list((run / stage).glob("*.tifxyz"))
        check(len(files) == 1, "Expected a single exported surface")
        edited, meta = read_grid(files[0], list(local.shape[:2]))
        recovered, report = apply(m, parent, local, edited, meta)
        expected = parent.copy()
        expected[q[0], q[1], 2] += dz
        check(
            recovered.tobytes() == expected.tobytes()
            and report["changed"] == int(dz > 0),
            "Wrong parent change",
        )
        digests[stage] = report["xyz_sha256"]
    check(
        invoke(args.tools / "field_store", "check", field) == native, "Original changed"
    )
    from remote_project import run as full_project

    joined = folder / "review"
    (emitted,) = (run / "edited").glob("*.tifxyz")
    full_project(s, joined, args.tools / "remote_store", return_field=(field, emitted))
    report = read(joined / "rejoin.json")
    check(
        report["returned_surface"].endswith("-field-" + digests["edited"][:12])
        and report["wrong_ids_rejected"] == report["surfaces"],
        "Full project check failed",
    )
    return {
        **plan,
        "review": report,
        "whole_field_xyz_sha256": stamp["xyz_sha256"],
        "ct_sha256": spec["ct_sha256"],
        "controls": int(levels.size),
        "nonzero_controls": int(np.count_nonzero(levels)),
        "nearest_ct": int(levels[a, b]),
        "parent_xyz_sha256": digests,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--tools",
        type=Path,
        required=True,
        help="Directory of the three compiled tools",
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--appimage",
        type=Path,
        help="Use the pinned desktop importer instead of native create",
    )
    p.add_argument(
        "--starters", action="store_true", help="Test all 94 prebuilt project templates"
    )
    args = p.parse_args()
    if args.starters and args.appimage:
        p.error("The starters already contain native stores")
    check(
        not args.output.exists() and not args.output.is_symlink(), "Choose a new file"
    )
    cases = []
    if args.starters:
        rows = read(RESULTS / "requests.json")["rows"]
        jobs = [
            (row["sample"], row["segment"], row["starter"][1:], row["starter"])
            for row in rows
        ]
    else:
        jobs = [(s, seg, q, pick) for s, (seg, q, pick) in first().items()]
    for s, seg, q, pick in jobs:
        with TemporaryDirectory() as d:
            cases.append(probe(s, seg, q, pick, Path(d), args))
            print(len(cases), s, seg, "verified", flush=True)
    write_doc(args.output, {"cases": cases})


if __name__ == "__main__":
    main()
