# SPDX-License-Identifier: MIT
"""Rebuild or inspect the two self-contained mask examples without network access."""

from pathlib import Path
import argparse
from hashlib import sha256
from io import BytesIO
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import json
import tifffile
import numpy as np
from surface_distance import Surface, digest, check, villa

BASE = Path(__file__).resolve().parent
ROOT = BASE / "results" / "clearance"
KIT = ROOT / "mask-kit.zip"
MASK = ROOT / "w023-mask.zip"
RESOURCES = ["DATA.md", "LICENSE"]
CASES = ("center", "origin", "lattice", "context")


def entries(paths):
    return {k: (BASE / k).read_bytes() for k in paths}


def collect(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file()
    }


def example(sample):
    files = entries(RESOURCES + ["surface_distance.py", "test_surface_distance.py"])
    deps = {
        "numpy",
        "scipy",
        "tifffile",
        "numcodecs",
        "imagecodecs",
        "typing-extensions",
        "packaging",
    }
    files["requirements.txt"] = b"".join(
        s
        for s in (BASE / "requirements.txt").read_bytes().splitlines(True)
        if s.decode().strip().split("==")[0] in deps
    )
    files["README.md"] = (BASE / "DISTANCE_EXAMPLE.md").read_bytes()
    files["sample.json"] = (ROOT / "sample.json").read_bytes()
    pins = json.loads(files["sample.json"])["center"]["report"]
    for role in ["train", "reserve"]:
        check(
            Surface.load(sample / (role + ".json")).info() == pins[role], "Wrong input"
        )
        for key in (role + ".json", role + ".tif"):
            files[key] = (sample / key).read_bytes()
        folder = pins[role]["name"] + ".tifxyz"
        for key in ("meta.json", "x.tif", "y.tif", "z.tif"):
            files[folder + "/" + key] = (sample / folder / key).read_bytes()
    return files


def validate_maps(files):
    native = json.loads((ROOT / "villa.json").read_bytes())
    study = json.loads((ROOT / "study.json").read_bytes())
    ref = native["train"]
    shape = tuple(ref["mask_shape"])
    for mode in CASES:
        with tifffile.TiffFile(BytesIO(files[mode + ".tif"])) as t:
            a = t.asarray(maxworkers=1)
        check(
            a.shape == shape
            and a.dtype == np.uint8
            and int(a.max()) == 2
            and digest(a > 0) == ref["mask_sha256"],
            "Different original support",
        )
        check(
            digest(a == 1) == native["variants"][mode]["mask_sha256"],
            "Retained mask changed",
        )
        if mode != "origin":
            check(digest(a) == study[mode]["status_sha256"], "Screen changed")
    return a


def masks(folder):
    files = entries(RESOURCES)
    files["README.md"] = (BASE / "DISTANCE_MASK.md").read_bytes()
    for key in ("study.json", "villa.json"):
        files[key] = (ROOT / key).read_bytes()
    for key in CASES:
        files[key + ".tif"] = (folder / (key + ".tif")).read_bytes()
    validate_maps(files)
    info = json.loads(files["villa.json"])["train"]
    s = Surface(
        info["name"],
        info["volume"],
        info["voxel_um"],
        info["stride"],
        tuple(info["canvas"]),
        tuple(info["origin"]),
        tuple(info["control_origin"]),
        info["grid_step"],
        np.empty((0, 0, 3)),
        np.empty((0, 0), bool),
    )
    kept = tifffile.imread(BytesIO(files["origin.tif"])) == 1
    with TemporaryDirectory() as tmp:
        villa(Path(tmp) / "supervision_mask.zarr", s, kept)
        files.update(collect(Path(tmp)))
    return files


def build(files):
    sums = "".join(
        sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(files.items())
    )
    output = BytesIO()
    with ZipFile(output, "w") as z:
        for key, raw in sorted({**files, "SHA256SUMS": sums.encode()}.items()):
            item = ZipInfo(key, (2026, 12, 26, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, raw, compress_type=ZIP_DEFLATED, compresslevel=9)
    return output.getvalue()


def verify(path, expected):
    with ZipFile(path) as z:
        check(
            z.testzip() is None and len(z.namelist()) == len(expected) + 1,
            "Damaged archive",
        )
        check(
            set(z.namelist()) == set(expected) | {"SHA256SUMS"}, "Different member list"
        )
        for k, v in expected.items():
            check(z.read(k) == v, "Different payload " + k)
    check(build(expected) == path.read_bytes(), "Different archive bytes")


def unpack_inputs(src, root, names):
    with ZipFile(src) as z:
        for key in names:
            p = root / key
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(key))


def check_kits():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        sample = ["train.json", "reserve.json", "train.tif", "reserve.tif"]
        sample += [
            s + ".tifxyz/" + k
            for s in ("w023", "w028")
            for k in ("meta.json", "x.tif", "y.tif", "z.tif")
        ]
        unpack_inputs(KIT, root, sample)
        verify(KIT, example(root))
        unpack_inputs(MASK, root, [k + ".tif" for k in CASES])
        verify(MASK, masks(root))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--sample", type=Path)
    p.add_argument("--statuses", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.verify:
        if args.out or args.sample or args.statuses:
            p.error("Use --verify by itself")
        check_kits()
        print("Both kits match the pinned masks, code and documentation")
    else:
        if not (args.sample and args.statuses and args.out):
            p.error("Supply --sample, --statuses and --out")
        contents = [(KIT, example(args.sample)), (MASK, masks(args.statuses))]
        args.out.mkdir()
        for path, files in contents:
            target = args.out / path.name
            target.write_bytes(build(files))
            verify(target, files)
            print(target.name, sha256(target.read_bytes()).hexdigest())
