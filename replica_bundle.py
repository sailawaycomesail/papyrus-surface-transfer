"""Pack, unpack or verify the offline PHerc0814 46527 surface download."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from mesh import FILES, load_grid, valid_mask
from replica_native import NAME as GRID_NAME
from replica_native import XYZ_SHA, check

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "replica"
ZIP = ROOT / "PHerc0814-46527.zip"
NOTE = """PHerc0814 / 46527 / December surface

Extract all files. Open PHerc0814-46527-20261223201937.tifxyz as a directory
against PHerc0814 volume 20261223201937 (9.362 micrometres). Keep the three
coordinate TIFFs and meta.json together. Missing vertices are (-1, -1, -1).

The Vesuvius Challenge segmentation contributors traced the original surface,
20260226000000-46527_2um_try2. We used the team's revision 2 calibration from
volume 20260309142202 to 20250804134230 and applied our smooth December map.
Scale 0.2 preserves the pooled 2,130-row by 3,455-column canvas. Each control
interval spans five pixels. Check local sheet identity before interpreting ink.
This package contains geometry, provenance and credits only.

The original data and this derived surface are licensed under CC BY-NC 4.0.
Retain DATA.md and this change notice when redistributing the surface.
https://scrollprize.org/data
https://creativecommons.org/licenses/by-nc/4.0/
Code and reproduction instructions
https://github.com/sailawaycomesail/papyrus-surface-transfer
"""


def read(name):
    return json.loads((ROOT / name).read_text())


def digest(data):
    return sha256(data).hexdigest()


def receipt(path):
    raw = path.read_bytes()
    return {"sha256": digest(raw), "bytes": len(raw)}


def read_grid(folder):
    grid, meta = load_grid(folder)
    ref = read("grid.json")
    ok = valid_mask(grid)
    xyz = grid[ok]
    if not (
        digest(grid.astype("<f4", copy=False).tobytes())
        == ref["december_xyz"]
        == XYZ_SHA
        and meta["uuid"] == Path(GRID_NAME).stem
        and meta["type"] == "seg"
        and meta["format"] == "tifxyz"
        and meta["scale"] == ref["scale"] == [0.2, 0.2]
        and list(ok.shape) == ref["shape_rc"] == [426, 691]
        and ref["canvas_rc"] == [2130, 3455]
        and int(ok.sum()) == ref["valid"] == 175568
        and int((~ok).sum()) == ref["missing"] == 118798
        and (grid[~ok] == -1).all()
        and meta["bbox"] == ref["bbox"] == [xyz.min(0).tolist(), xyz.max(0).tolist()]
    ):
        raise ValueError("Different December grid or metadata")
    return grid


def contents(folder):
    pins = read("native.json")["file_sha256"]
    files = {}
    for name in FILES:
        data = (folder / name).read_bytes()
        if digest(data) != pins[name]:
            raise ValueError("Different published grid file " + name)
        files[GRID_NAME + "/" + name] = data
    read_grid(folder)
    files["README.txt"] = NOTE.encode("utf-8")
    files["DATA.md"] = (HERE / "DATA.md").read_bytes()
    manifest = {
        "sample": "PHerc0814",
        "segment": "20260226000000-46527_2um_try2",
        "source": "20260309142202",
        "via": "20250804134230",
        "target": "20261223201937",
        "transfer": "Published revision 2 XYZ, float32, then smooth December correction",
        "grid_directory": GRID_NAME,
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "source_root": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/",
        "grid": read("grid.json"),
        "sources": read("sources.json"),
        "sha256": {name: digest(raw) for name, raw in files.items()},
    }
    files["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode()
    return files


def pack(folder, path):
    files = contents(folder)
    with ZipFile(path, "x") as archive:
        for key, data in sorted(files.items()):
            info = ZipInfo(key, (2026, 12, 25, 0, 0, 0))
            info.create_system = 3
            info.compress_type = ZIP_STORED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return receipt(path)


def unpack(archive, folder):
    """Extract only the four named grid files after checking all seven members."""
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    if receipt(archive) != read("bundle.json"):
        raise ValueError("Incorrect surface ZIP")
    with ZipFile(archive) as z:
        expected = {GRID_NAME + "/" + name for name in FILES}
        if sorted(z.namelist()) != sorted(
            expected | {"README.txt", "DATA.md", "manifest.json"}
        ):
            raise ValueError("Unexpected ZIP members")
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / GRID_NAME
            work.mkdir()
            for name in FILES:
                (work / name).write_bytes(z.read(GRID_NAME + "/" + name))
            files = contents(work)
            if any(z.read(key) != data for key, data in files.items()):
                raise ValueError("Different archived files or manifest")
    folder.mkdir(parents=True)
    for name in FILES:
        with (folder / name).open("xb") as f:
            f.write(files[GRID_NAME + "/" + name])
    return folder


def verify(archive, reader=None, recompute=False):
    if recompute and reader is None:
        raise ValueError("Use --reader with --from-t2")
    with TemporaryDirectory() as tmp:
        folder = unpack(archive, Path(tmp) / GRID_NAME)
        rebuilt = Path(tmp) / "rebuilt.zip"
        result = pack(folder, rebuilt)
        if rebuilt.read_bytes() != archive.read_bytes():
            raise ValueError("Repack does not match the original bytes")
        result["identical_repack"] = True
        if reader is not None:
            report = check(reader, folder, recompute)
            expected = read("native.json")
            for k in (
                "metadata",
                "file_sha256",
                "xyz_float32_le_sha256",
                "valid_vertices",
                "missing_triplets_minus_one",
                "pixel_centers",
                "exact_integer_anchors",
            ):
                if report[k] != expected[k]:
                    raise ValueError("Different native result " + k)
            result["native"] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "unpack", "verify"))
    parser.add_argument("--grid", type=Path, default=ROOT / GRID_NAME)
    parser.add_argument("--zip", type=Path, default=ZIP)
    parser.add_argument("--reader", type=Path, help="demo-villa bridge for verify")
    parser.add_argument(
        "--from-t2",
        action="store_true",
        help="Also compare with a fresh transfer of the cached t2 grid",
    )
    args = parser.parse_args()
    if (args.reader or args.from_t2) and args.action != "verify":
        parser.error("Use reader options with verify")
    if args.action == "unpack":
        print(unpack(args.zip, args.grid))
    else:
        result = (
            pack(args.grid, args.zip)
            if args.action == "pack"
            else verify(
                args.zip, args.reader.resolve() if args.reader else None, args.from_t2
            )
        )
        print(json.dumps(result, indent=2, allow_nan=False))
