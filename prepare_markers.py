# SPDX-License-Identifier: MIT
"""Set up one disposable PHerc1447 marker example from a specific public field kit.

This script only prepares inputs. It never edits an existing file, starts VC3D
or connects to a live project. Credit: Vesuvius Challenge and contributors,
CC BY-NC 4.0. See the extracted DATA.md. Prepared with OpenAI Codex.
"""

import argparse
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import field_return as field

PIN = "9e5efd50395956d0c29fd36505e9ac6e895a653ae2013d39dacd01b717924b85"
PROJECT = "PHerc1447.vcproj"
OMIT = "1.0.2"


def write_doc(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def prepare(archive, root):
    # Hash and use the same private bytes. Do not run code from the input ZIP.
    archive, root = Path(archive), Path(root)
    field.require(
        archive.is_file()
        and not archive.is_symlink()
        and archive.stat().st_size == 2275389,
        "Expected the original PHerc1447-small.zip",
    )
    field.require(
        root.parent.is_dir() and not root.parent.is_symlink(),
        "Use an existing output parent directory",
    )
    blob = field.blob(archive)
    field.require(
        hashlib.sha256(blob).hexdigest() == PIN,
        "Expected PHerc1447-small.zip from the release",
    )
    root.mkdir()
    project = root / "project"
    selected = {"DATA.md", "LICENSE", "surfaces.vcobj", "field.json"}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        config = json.loads(z.read(PROJECT))
        for name in z.namelist():
            if name not in selected and not name.startswith(
                ("local.tifxyz/", "ct.zarr/")
            ):
                continue
            path = (
                root / name
                if name in {"DATA.md", "LICENSE", "field.json"}
                else project / name
            )
            field.require(
                path.resolve().is_relative_to(root.resolve()), "Unexpected archive path"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(z.read(name))
    spec = field.read_doc(root / "field.json")
    field.volume(project, spec)
    field.require(
        config["view"]["current_volume"] == spec["volume"]
        and config["volumes"] == [{"location": "ct.zarr", "tags": []}]
        and len(config["stores"]) == 1
        and config["stores"][0]["location"] == "surfaces.vcobj",
        "Unexpected project binding",
    )
    config["stores"][0]["read_only"] = True
    write_doc(project / PROJECT, config)
    # The original local export has no coordinate frame. Only the exact, clean
    # original VC3D store can supply its native volume identity and surface UUID.
    original = project / "local.tifxyz"
    xyz, meta = field.read_grid(original, spec["local_shape_rc"], spec["local_files"])
    stored, binding = field.read_store(project / "surfaces.vcobj", spec)
    field.require(
        stored.astype("<f4").tobytes() == xyz.astype("<f4").tobytes()
        and meta["uuid"] == binding["name"]
        and binding["scale"] == meta["scale"] == spec["scale"]
        and binding["coordinates"]
        == {"volume_uuid": spec["volume"], "scale_factor": 1},
        "Project geometry or frame mismatch",
    )
    bound = root / "inputs" / "local.tifxyz"
    bound.mkdir(parents=True)
    for channel in "xyz":
        filename = channel + ".tif"
        shutil.copyfile(original / filename, bound / filename)
    write_doc(bound / "meta.json", {**meta, **binding})
    # No block is removed from the project. Only copy the other blocks into
    # a separate diagnostic volume, preserving full CT for human inspection.
    shutil.copytree(
        project / "ct.zarr", root / "partial.zarr", ignore=shutil.ignore_patterns(OMIT)
    )
    return {
        "project": PROJECT,
        "volume": spec["volume"],
        "surface": binding["uuid"],
        "shape_zyx": spec["shape_zyx"],
        "origin_xyz": spec["origin_xyz"],
        "ct_sha256": spec["ct_sha256"],
        "omitted_zyx": OMIT,
        "points_sha256": hashlib.sha256(stored.astype("<f4").tobytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("new", type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.archive, args.new), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
