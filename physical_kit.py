# SPDX-License-Identifier: MIT
"""Build the small, local-only signed depth kit from checked project files."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import physical as ph

BASE = Path(__file__).resolve().parent
OUTPUT = "results/physical/layer-kit.zip"
GUIDE = """# Which way do the layers go?

All runs are local. Use this directory as the working directory and a new Python 3.14 environment. Install the two pinned packages with `python -m pip install -r requirements.txt`. Only NumPy is needed for sampling and NPY files. A TIFF or patch export needs tifffile too.

1. Run `python physical_recover.py --demo reversed`. Look for `+1.1995_-9.596`. The first number is the signed position of layer 10 in micrometers. The second is the signed step per layer. Try `--demo published` to see the same center with positive step. The `wrong-place` control should refuse.
2. Run `python physical.py --viewer depth.html`. Open that file offline, then click **Match depths**. The replay at layer 13, row 32, column 32 changes from 76 to 63. This is the same surface, sampled at a different distance.
3. Run `python physical.py --list`. For one of the 21 addresses, run `python physical.py --site 20250928235954-1 --compare my-stack.npy` with your own uint8 layer stack or patch export. The comparison is exact. `python physical_recover.py --site 20250928235954-1 --stack my-stack.npy` instead compares twelve possible depth sequences on the subset covered by the CT. A fitted sequence cannot validate a file or fix unrelated metadata.
4. See [the guide](PHYSICAL.md) for local CT, XYZ and normal arrays at other sites, the distinction between changing normals and reversing a stack, and full project dependencies for the independent checks. Test the kit with `python -m unittest discover -v`.

Keep exports private if the source is private. Preserve the source files. The CT and derived samples are from the Vesuvius Challenge and contributors, CC BY-NC 4.0. See DATA.md. OpenAI Codex prepared the software and measurements.
"""
FILES = [
    "LICENSE",
    "DATA.md",
    "PHYSICAL.md",
    "physical.py",
    "physical_view.py",
    "physical_view.html.in",
    "physical_import.py",
    "physical_recover.py",
    "physical_identify.py",
    "test_physical.py",
    "test_physical_import.py",
    "test_physical_identify.py",
    "results/physical/index.json",
    "results/physical/comparison.json",
    "results/physical/preview.png",
]


def contents():
    out = {
        "README.md": GUIDE.encode(),
        "requirements.txt": b"numpy==2.5.5\ntifffile==2026.12.12\n",
    }
    for path in FILES:
        buf = (BASE / path).read_bytes()
        out[path] = buf if path.endswith(".png") else buf.replace(b"\r\n", b"\n")
    for record in ph.catalog().values():
        raw = (ph.ROOT / record["file"]).read_bytes()
        ph.require(ph.digest(raw) == record["sha256"], "Unexpected example bytes.")
        out["results/physical/" + record["file"]] = raw
    out["SHA256SUMS"] = "".join(
        ph.digest(out[k]) + "  " + k + "\n" for k in sorted(out)
    ).encode()
    return out


def build():
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for name, body in sorted(contents().items()):
            info = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, body, compress_type=ZIP_DEFLATED, compresslevel=6)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    arg = parser.parse_args()
    kit = build()
    if arg.out:
        with arg.out.open("xb") as f:
            f.write(kit)
    else:
        ph.require(
            (BASE / OUTPUT).read_bytes() == kit,
            "Kit bytes differ. Check pins, Python and zlib versions.",
        )
    print(len(kit), ph.digest(kit))
