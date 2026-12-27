# SPDX-License-Identifier: MIT
"""Build a self-contained order repair kit with the original local TIFF consumer."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from depthink import example, require

BASE = Path(__file__).resolve().parent
OUTPUT = "results/depthink/order-kit.zip"
GUIDE = """# Check the page order before ink detection

Extract the ZIP into a new directory and work inside it. For a quick start use Python 3.14 and install NumPy and tifffile in an isolated environment. No model or internet is needed after installation.

```sh
python -m pip install -r requirements.txt
python depthink.py demo C example --tiff
python depthink.py restore example/received.tif example/order.json restored --tiff
python pair.py restored/ordered.tif --valid restored/valid.tif --plan
python -m unittest -v test_depthink test_depthink_geometry
```

Expect 21 reversed pages, 16,384 supported rays, one detector window and two planned passes. The plan is a dry run. For inference, use the separate Python 3.12 CPU environment, dependencies and pinned checkpoint in [PAIR.md](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.41.0/PAIR.md). The model is not included. Run `python pair.py restored/ordered.tif outputs --valid restored/valid.tif` in that environment. Supply new output paths.

## Your own files

Run `python depthink.py record known-good.npy card.json` before moving a trusted stack. Later run `python depthink.py restore received.npy card.json repaired`. Grayscale TIFF works too. Add `--tiff` on restore to write TIFF copies. These commands preserve decoded pixels, not the file headers. Files must contain the same unique pages. The card created by record contains no mask. Keep a separate registered validity mask if you have one.

Without a saved card, known CT geometry may reproduce the original samples. The [guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.41.0/DEPTHINK.md) describes `python depthink.py geometry region.npz card.json` and the supported arrays. The four demos verify these samples directly from their sparse CT crops before any page matching. Use the exported mask. Do not move pages to maximize a model score.

Keep the original. Cards can preserve a wrong order if the starting reference is wrong. A missing, changed or repeated page stops the repair. Order cards may reveal page identity, dimensions and the support footprint. Keep them private with your data. No program here uploads a file. Use trusted local inputs only.

PHerc0500P2, 20250825181859--1. Vesuvius Challenge and contributors supplied the scan, surface and marks. Data and derivatives retain CC BY-NC 4.0. See DATA.md for credits and terms. MIT code. OpenAI Codex agents prepared these files.
"""
FILES = [
    "LICENSE",
    "DATA.md",
    "depthink.py",
    "depthink_geometry.py",
    "physical.py",
    "test_depthink.py",
    "test_depthink_geometry.py",
    "pair.py",
    "p2_cpu.py",
    "continuous_cpu.py",
    "continuous_blend.py",
    "eight_data.py",
    "nine_overlap.py",
    "ink_reference.py",
    "layout.json",
    "results/depthink/reference/index.json",
    "results/depthink/consumer.json",
]


def contents():
    out = {
        "README.md": GUIDE.encode(),
        "requirements.txt": b"numpy==2.5.5\ntifffile==2026.12.12\n",
    }
    for k in FILES:
        out[k] = (BASE / k).read_bytes().replace(b"\r\n", b"\n")
    for name in "ABCD":
        example(name)
        for sub in ("", "reference/"):
            k = "results/depthink/" + sub + name + ".npz"
            out[k] = (BASE / k).read_bytes()
    out["SHA256SUMS"] = "".join(
        sha256(out[k]).hexdigest() + "  " + k + "\n" for k in sorted(out)
    ).encode()
    return out


def build():
    out = BytesIO()
    with ZipFile(out, "w") as z:
        for name, data in sorted(contents().items()):
            info = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = build()
    if a.out is None:
        require((BASE / OUTPUT).read_bytes() == data, "Kit differs from rebuild.")
    else:
        with a.out.open("xb") as f:
            f.write(data)
    print(len(data), sha256(data).hexdigest())
