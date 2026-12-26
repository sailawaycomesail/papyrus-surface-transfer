# SPDX-License-Identifier: MIT
"""Show why two separate desktop saves on one PHerc0211 project must stay separate."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from aim_replay import DATA, check_aim, export
from field_join import join_fields
from field_return import h, load_field, read_doc, read_grid, require
from gesture_replay import replay, xyz_hash
from join_view import personal, write
from locator_view import RESULTS


def verify(output=None):
    archive = RESULTS / "PHerc0211-pair.zip"
    require(
        h(archive.read_bytes())
        == "bae35a11d10b31832664d889f60766d19a3eecf9294384e66cb97646f387b81d",
        "Wrong source ZIP",
    )
    source = read_doc(RESULTS / "gesture.json")
    development = read_doc(DATA / "development.json")
    require(
        development["development"] and len(development["cases"]) == 1, "Wrong trial"
    )
    (old,) = [r for r in source["cases"] if r["id"] == "05-locator"]
    new = development["cases"][0]
    require(
        all(
            old[k] == new[k]
            for k in (
                "id",
                "query",
                "center",
                "surface_uuid",
                "ct_sha256",
                "initial_local_xyz_sha256",
            )
        ),
        "Changed field",
    )
    require(replay(old) and new["success"], "Expected two admissible edits")
    check_aim(new)
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        with ZipFile(archive) as z:
            for name in z.namelist():
                if name.startswith("locator/"):
                    z.extract(name, base)
        root = base / "locator"
        spec, _, _, ref = load_field(root)
        first = root / "brush.tifxyz"
        second = base / "aimed.tifxyz"
        require(
            xyz_hash(read_grid(first, [9, 9])[0]) == old["edited_local_xyz_sha256"]
            and xyz_hash(ref) == new["initial_local_xyz_sha256"],
            "Different export",
        )
        export(new, spec, second)
        fields = [(root, first), (root, second)]
        target = base / "must-not-exist"
        result = join_fields(fields, target, include_rim=True)
        require(
            result["status"] == "conflict" and not target.exists(),
            "Expected refusal without output",
        )
        require(
            result == join_fields(fields[::-1], target, include_rim=True)
            and not target.exists(),
            "Reverse order changed refusal",
        )
        require(
            len(result["conflicts"]) == 68
            and any(item["parent_rc"] == [51, 6] for item in result["conflicts"]),
            "Different conflicting addresses",
        )
        if output:
            data = personal(fields, True)
            require(
                data["sets"][0]["conflicts"]
                == [v["parent_rc"] for v in result["conflicts"]],
                "Different review",
            )
            write(output, data)
        return {
            "conflicting_controls": len(result["conflicts"]),
            "field": spec["parent_directory"],
            "output_grid": False,
            "order_independent": True,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, help="New, standalone HTML inspection file")
    print(json.dumps(verify(p.parse_args().review), indent=2))
