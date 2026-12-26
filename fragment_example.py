# SPDX-License-Identifier: MIT
"""Build or verify the standalone Field C example, with its real surrounding CT."""

from __future__ import annotations
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import tifffile
from fragment_source import ROOT, check, sha, stack
from sweep_kit import FILES, build

HERE = Path(__file__).resolve().parent
ZIP = ROOT / "example.zip"
CROP = np.s_[4352:4480, 1024:1152]
IMAGE = "82c1f6f25e93e3991d655be31e2d64271a83bf06d46b39dfe5f51e2644aa893f"


def encode(a):
    f = BytesIO()
    tifffile.imwrite(
        f, a, photometric="minisblack", byteorder="<", metadata=None, software=False
    )
    return f.getvalue()


def example(ctfile):
    if ctfile is not None:
        ct, _ = stack(ctfile)
        a = ct[:, 4224:4608, 896:1280]
    else:
        with ZipFile(ZIP) as z:
            check(
                z.getinfo("stack.tif").file_size < 3_200_000, "Unexpected example size"
            )
            a = tifffile.imread(BytesIO(z.read("stack.tif")))
    check(
        a.dtype == np.uint8 and a.shape == (21, 384, 384) and sha(a) == IMAGE,
        "Expected the full neighborhood of Field C",
    )
    return a


def materials(ctfile):
    files = {
        k: (HERE / k).read_bytes()
        for k in (*FILES, "check_fragment.py")
        if k != "SWEEP.md"
    }
    files["README.md"] = (HERE / "FRAGMENT_EXAMPLE.md").read_bytes()
    files["stack.tif"] = encode(example(ctfile))
    for name in ("center", "mirror", "full", "valid", "coverage"):
        a = tifffile.imread(ROOT / (name + ".tif"), maxworkers=1)[CROP]
        if name in ("valid", "coverage"):
            check(
                np.all(a == (255 if name == "valid" else 4)),
                "Missing context or support in crop",
            )
        else:
            files[name + ".tif"] = encode(a)
    with ZipFile(ROOT.parent / "p2/maps-fine.zip") as z:
        support = tifffile.imread(BytesIO(z.read("support.tif")), maxworkers=1)[CROP]
        marks = tifffile.imread(BytesIO(z.read("marks.tif")), maxworkers=1)[CROP]
        check(
            np.all(support) and np.count_nonzero(marks) == 9921,
            "Unexpected supervision",
        )
        files["marks.tif"] = encode(marks)
    files["SHA256SUMS"] = "".join(
        f"{sha(b)}  {k}\n" for k, b in sorted(files.items())
    ).encode("ascii")
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ct", type=Path, help="Complete .npy parent from fragment_source.py"
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and not a.ct:
        p.error("A new kit requires --ct")
    payload = materials(a.ct)
    if a.verify:
        with ZipFile(ZIP) as z:
            check(
                sorted(z.namelist()) == sorted(payload)
                and all(z.read(k) == v for k, v in payload.items()),
                "Different example contents",
            )
        print("Verified", len(payload), "files")
    else:
        data = build(payload)
        with a.out.open("xb") as f:
            f.write(data)
        print(len(data), sha(data))
