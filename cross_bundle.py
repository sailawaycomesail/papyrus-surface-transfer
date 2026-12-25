"""Extract or regenerate the one-surface w016 download using only local files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from cross_render import read_grid
from cross_surface import GRID_NAME, REG, ROOT
from ink_split import read

ZIP = ROOT / "w016.zip"
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
NOTE = """PHerc0139 / w016 / pooled UV
Open the .tifxyz directory against PHerc0139 volume 20261223220525.
This new grid transports the 2.399 micrometre trace through the published
revision 2 map and our smooth December correction. Scale 0.2 preserves the
7,020 by 7,220 pooled annotation canvas. Each grid edge spans five pixels.
The grid covers the existing segment 20250108000004-w029_2025010827.
Treat automated registration as a starting point. Check local sheet identity.
No labels or trained weights are in this archive.
Vesuvius Challenge contributors, CC BY-NC 4.0. Preserve DATA.md.
Usage, versions, credits and code
https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.3.0/CROSS.md
"""


def contents(folder):
    read_grid(folder)
    files = {GRID_NAME + "/" + name: (folder / name).read_bytes() for name in FILES}
    manifest = {
        "sample": "PHerc0139",
        "segment": "20250108000004-w029_2025010827",
        "source": "20260102150214",
        "via": REG["old_id"],
        "target": REG["new_id"],
        "grid": read(ROOT / "grid.json"),
        "sources": read(ROOT / "sources.json"),
        "sha256": {p: hashlib.sha256(raw).hexdigest() for p, raw in files.items()},
    }
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    ).encode()
    files["README.txt"] = NOTE.encode()
    files["DATA.md"] = (ROOT.parents[1] / "DATA.md").read_bytes()
    return files


def pack(folder, path):
    files = contents(folder)
    with ZipFile(path, "x") as z:
        for key, value in sorted(files.items()):
            info = ZipInfo(key, (2026, 12, 25, 0, 0, 0))
            info.compress_type = ZIP_STORED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            z.writestr(info, value)


def unpack(archive, folder):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    if (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        != read(ROOT / "bundle.json")["sha256"]
    ):
        raise ValueError("Incorrect surface ZIP")
    with ZipFile(archive) as z:
        files = {GRID_NAME + "/" + n for n in FILES}
        if sorted(z.namelist()) != sorted(
            files | {"README.txt", "DATA.md", "manifest.json"}
        ):
            raise ValueError("Unexpected package members")
        folder.mkdir(parents=True)
        for name in FILES:
            with (folder / name).open("xb") as f:
                f.write(z.read(GRID_NAME + "/" + name))
        expected = contents(folder)
        for name, value in expected.items():
            # The bundle carries the attribution text at the time of release.
            if name != "DATA.md" and value != z.read(name):
                raise ValueError("Different archive content " + name)
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["unpack", "pack"])
    p.add_argument("--grid", type=Path, default=ROOT / GRID_NAME)
    p.add_argument("--zip", type=Path, default=ZIP)
    args = p.parse_args()
    if args.action == "unpack":
        print(unpack(args.zip, args.grid))
    else:
        pack(args.grid, args.zip)
        print(hashlib.sha256(args.zip.read_bytes()).hexdigest(), args.zip)
