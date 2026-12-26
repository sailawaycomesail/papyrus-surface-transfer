# SPDX-License-Identifier: MIT
"""Build or check the portable paired-detector kit from the local release tree."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "results" / "p2" / "pair.zip"
CODE = (
    "pair.py",
    "test_pair.py",
    "p2_cpu.py",
    "continuous_cpu.py",
    "continuous_blend.py",
    "eight_data.py",
    "nine_overlap.py",
    "ink_reference.py",
    "layout.json",
    "PAIR.md",
    "DATA.md",
    "LICENSE",
)
IMAGES = {
    "fine": (
        "reference",
        "fff4c5ab0b870c286f07e521b6c94b4f0b227df4849a08585bb8a457216655a9",
    ),
    "donor": (
        "flipped",
        "9f387448a242377e0318c66068346330edbfc3a8fdf52da7c1278e4661ad83d2",
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def contents():
    files = {name: (HERE / name).read_bytes() for name in CODE}
    with np.load(
        HERE / "results" / "bridge" / "view-data" / "A-bicubic.npz", allow_pickle=False
    ) as data:
        for name, (key, sha) in IMAGES.items():
            a = data[key]
            if a.dtype != np.uint8 or a.shape != (21, 128, 128) or digest(a) != sha:
                raise ValueError("Unexpected PHerc0841 input: " + name)
            stream = BytesIO()
            tifffile.imwrite(
                stream,
                a,
                photometric="minisblack",
                byteorder="<",
                metadata=None,
                software=False,
            )
            files[f"examples/{name}.tif"] = stream.getvalue()
    files["SHA256SUMS"] = "".join(
        f"{digest(x)}  {k}\n" for k, x in sorted(files.items())
    ).encode("ascii")
    return files


def build(files):
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=DEFAULT, help="default results/p2/pair.zip"
    )
    p.add_argument(
        "--verify", action="store_true", help="compare archive contents without writing"
    )
    args = p.parse_args()
    files = contents()
    if args.verify:
        blob = args.out.read_bytes()
        with ZipFile(BytesIO(blob)) as z:
            if z.namelist() != sorted(files) or any(
                z.read(k) != v for k, v in files.items()
            ):
                p.error("Unexpected archive contents")
    else:
        blob = build(files)
        with args.out.open("xb") as f:
            f.write(blob)
    print(f"{len(files)} files  {len(blob)} bytes  sha256 {digest(blob)}")


if __name__ == "__main__":
    main()
