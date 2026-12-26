# SPDX-License-Identifier: MIT
"""Check an extracted starter, replay a saved edit or return a new edit offline."""

import argparse
import json
import sqlite3
from pathlib import Path

import compact_field as compact
import compact_return as back
import field_return as field
import fieldmap_geometry as geo
import fine_projection as fine
from field_return import require
from local_source import checked, digest

PIN = "322c9601cef88377cfb707bf9707b511ae9fc2c9062ab9f4d27cfe273d4dc063"
ROWS = ("131", "134")


def info():
    return json.loads(checked(compact.ROOT / "examples.json", PIN))


def pristine(folder, row):
    """Only use a clean original as the reference, including the closed starter store."""
    site = info()["sites"][row]
    root = fine.check_path(Path(folder) / ("row-" + row))
    field.closed_store(root / "surfaces.vcobj")
    shm = root / "surfaces.vcobj-shm"
    require(
        not shm.exists() and not shm.is_symlink(),
        "Close VC3D cleanly first. Do not delete store sidecars.",
    )
    for name, h in site["files"].items():
        p = fine.check_path(root / name)
        require(
            p.is_file() and p.stat().st_size <= 1024**2 and digest(field.blob(p)) == h,
            "Changed starter file "
            + name
            + ". Re-extract the original beside your working copy.",
        )
    return root, site


def run(
    folder,
    row,
    *,
    edit=None,
    include_rim=False,
    output=None,
    cache=None,
    placement="both",
):
    require(row in ROWS, "Choose 131 or 134")
    root, site = pristine(folder, row)
    pin = site["field_sha256"]
    plan = compact.plan(info()["segment"], site["center_rc"])
    require(site["shift_zyx"] == plan["shift_zyx"], "Unexpected crop offset")
    source = root / "saved.tifxyz" if edit is None else Path(edit)
    back.fine_return._paths(geo.ROOT, output, root, source)
    if cache is not None:
        back.fine_return._paths(Path(cache), output, root, source)
    jobs = back.compute(
        root,
        source,
        pin,
        placement=placement,
        include_rim=edit is None or include_rim,
        cache=cache,
    )
    summary = {}
    for name, frames in jobs.items():
        report = frames["fine"][1]
        hashes = {k: digest(v[0].tobytes()) for k, v in frames.items()}
        if edit is None:
            require(
                report["changed"] == 25 and hashes == site["saved"][name],
                "Saved example differs",
            )
        summary[name] = {
            "changed": report["changed"],
            "frames": hashes,
            "cycle_fine_voxels": report["checks"]["max_december_cycle_fine_voxels"],
        }
    back.fine_return._save(output, jobs)
    return {
        "segment": plan["segment"],
        "center_rc": site["center_rc"],
        "field_sha256": pin,
        "shift_zyx": plan["shift_zyx"],
        "canonical_chunks": plan["canonical_chunks"],
        "chunks": plan["chunks"],
        "placements": summary,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("row", choices=ROWS)
    cli.add_argument(
        "--folder",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Folder containing the clean extracted row directories",
    )
    cli.add_argument(
        "--edit",
        type=Path,
        help="Closed .vcobj or full TIFXYZ. Default is the saved example.",
    )
    cli.add_argument("--cache", type=Path, help="Optional existing native source cache")
    cli.add_argument("--placement", choices=(*geo.METHODS, "both"), default="both")
    cli.add_argument(
        "--include-rim",
        action="store_true",
        help="Allow a boundary edit after inspection",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="New output directory. Omit to check without writing.",
    )
    args = cli.parse_args()
    try:
        result = run(
            args.folder,
            args.row,
            edit=args.edit,
            include_rim=args.include_rim,
            output=args.output,
            cache=args.cache,
            placement=args.placement,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        sqlite3.Error,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
