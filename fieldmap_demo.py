# SPDX-License-Identifier: MIT
"""Return a saved fine edit in three frames and inspect it offline with a single command."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import field_return as field
import fine_projection as fine
import fine_return
from field_return import require
from local_source import digest

import fieldmap_examples as examples
import fieldmap_geometry as model
import fieldmap_return as back
import fieldmap_view as view

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "PHerc0343P"
IDENTITY = "79523ba823e1212c0fb78a7f4a3dffa6bc69e9e85acf454a485469e02a8b74b5"


def run(destination, *, root=None, edit=None, expected=None, include_rim=False):
    """Default to the known 48-push series. Require explicit choices for any other edit."""
    example = root is None and edit is None and expected is None
    if example:
        root = EXAMPLE
        edit = root / "saved.tifxyz"
        expected = IDENTITY
        include_rim = True
        require(
            (root / "field.json").is_file(),
            "Extract the field map kit or supply --field, --edit and --expected",
        )
    require(
        root is not None and edit is not None and expected,
        "Supply --field, --edit and --expected together",
    )
    root, edit, destination = map(Path, (root, edit, destination))
    fine_return._paths(model.ROOT, destination, root, edit)
    with TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        body, stats = view.review(root, edit, expected, include_rim)
        report = {
            "sample": fine.SAMPLE,
            "volume": fine.FINE,
            "expected": expected,
            "example": example,
            "view": stats,
            "placements": {},
            "credit": fine.CREDIT,
        }
        (stage / "review.html").write_bytes(body)
        outputs = []
        for method in model.METHODS:
            info = back.apply(
                root,
                edit,
                model.ROOT,
                expected,
                method,
                include_rim=include_rim,
                output=stage / method,
            )
            out = {k: v["xyz_sha256"] for k, v in info["frames"].items()}
            require(
                len(out) == 3
                and info["changed"] == stats["changed_controls"]
                and info["local_edit"]["edit_xyz_sha256"] == stats["edit_xyz_sha256"],
                "Changed input edit",
            )
            if example:
                ref = examples.manifest()["trials"][examples.FIRST]["cases"]["48"]
                require(
                    out == ref["returned_xyz"][method]
                    and stats["base_sha256"] == ref["portable"]["base"]["sha256"]
                    and stats["after_sha256"] == ref["portable"]["stroke"]["sha256"],
                    "Example output differs",
                )
            for role, item in info["frames"].items():
                folder = stage / method / role
                shape = field.read_doc(root / "field.json")["parent_shape_rc"]
                xyz, meta = field.read_grid(folder / (item["name"] + ".tifxyz"), shape)
                require(
                    digest(xyz.tobytes()) == out[role]
                    and meta["uuid"] == item["uuid"]
                    and meta["coordinates"]["volume_uuid"] == item["volume"],
                    "Incorrect reloaded target",
                )
            outputs.append(out)
            report["placements"][method] = out
        require(
            all(outputs[0][key] == outputs[1][key] for key in ("fine", "historical")),
            "Placement changed a shared frame",
        )
        field.store_doc(stage / "checks.json", report)
        require(field.read_doc(stage / "checks.json") == report, "Receipt mismatch")
        fine.publish(stage, destination)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--output", type=Path, required=True, help="New folder outside the input field"
    )
    cli.add_argument(
        "--field", type=Path, help="Clean built field containing the original CT"
    )
    cli.add_argument("--edit", type=Path, help="Closed store or untrimmed 5 × 5 export")
    cli.add_argument(
        "--expected", help="Original field.json SHA-256 from the build receipt"
    )
    cli.add_argument(
        "--include-rim", action="store_true", help="Allow a checked boundary edit"
    )
    a = cli.parse_args()
    try:
        report = run(
            a.output,
            root=a.field,
            edit=a.edit,
            expected=a.expected,
            include_rim=a.include_rim,
        )
        print(json.dumps(report, indent=2))
        print("Open", a.output / "review.html")
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        sqlite3.Error,
        BadZipFile,
        AttributeError,
        IndexError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
