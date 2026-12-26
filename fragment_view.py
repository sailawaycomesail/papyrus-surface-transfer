# SPDX-License-Identifier: MIT
"""Build the standalone PHerc0500P2 inspector from released TIFFs, offline.

No checkpoint, annotation cache or CT downloads are required. Use --verify
to compare against results/fragment/explore.html or --output NEW.html.
"""

from __future__ import annotations

import argparse
import json
import zlib
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "fragment"
SHAPE = (6190, 3470)
EDGE = 512
PIXELS = {
    "center": "f62286b2a31b9a70c98f23a15d38c663853d029f3d5bf4659dd98ea8a6711267",
    "mirror": "42474264a0ce16927738587f580795fa453acd5a355fed1c00b65e111e39226e",
    "full": "d645d202f0948a5ac7f1803551d7386485e700f84bd574076748dc12c8f27bc7",
    "valid": "52982deda2db13bd89e2075dc23565e7c04db3a3376d7c77197917fe12d54812",
    "coverage": "124a74d51ecb78ba319b57576e81abd22f41c56a340ab002ad3637cced912cd4",
}
PINS = {
    "support": "ede1119f427c92fbb1bb9cb82ae34b0ad20628c00c0a3560bce633a5e215a490",
    "marks": "34976ed4d76353dcb1f4476ed5f78d0a9e63ef6a969c52599f48078cc538e935",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plane(file):
    """Read exactly one upright plane. Ignore external metadata references."""
    with tifffile.TiffFile(file, is_ome=False) as f:
        p = f.pages[0]
        require(
            len(f.pages) == 1
            and p.shape == SHAPE
            and p.dtype == np.uint8
            and p.samplesperpixel == p.photometric == 1
            and p.tags.valueof("Orientation", 1) == 1
            and not p.subifds,
            "Unexpected raster convention",
        )
        return p.asarray(maxworkers=1)


def annotations(path):
    """Read only the two published binary overlays on the original fine canvas."""
    result = []
    with ZipFile(path) as z:
        for key, pin in PINS.items():
            blob = z.read(key + ".tif")
            require(sha256(blob).hexdigest() == pin, "Changed public overlay")
            result.append(plane(BytesIO(blob)))
    return tuple(result)


def flags(valid, coverage, support, marks):
    """Bits 0–3 count windows. Bit 4 means graded. Bit 5 is a positive mark."""
    for a in (valid, support, marks):
        require(
            a.shape == coverage.shape
            and a.dtype == np.uint8
            and not np.any((a != 0) & (a != 255)),
            "Invalid binary mask",
        )
    require(
        coverage.dtype == np.uint8
        and int(coverage.max()) <= 9
        and np.array_equal(coverage != 0, valid != 0)
        and not np.any(marks > support),
        "Inconsistent coverage or annotation support",
    )
    return coverage | ((support & valid) & 16) | ((marks & valid) & 32)


def residual(a):
    """Reversible median-edge predictor, resetting both neighbors at a tile edge."""
    p = np.pad(a.astype(np.int16), ((1, 0), (1, 0)))
    left, up, corner = p[1:, :-1], p[:-1, 1:], p[:-1, :-1]
    estimate = np.clip(left + up - corner, np.minimum(left, up), np.maximum(left, up))
    return (a - estimate).astype(np.uint8)


def tile_bytes(planes):
    """Lossless byte residuals in CT, Mirror, Full and flag order."""
    return zlib.compress(b"".join(residual(a).tobytes() for a in planes), 6)


def ungraded(flags):
    """A central, intact 256-square example chosen without using score values."""
    h, w = flags.shape
    candidates = []
    for r in range(0, h - 255, 128):
        for c in range(0, w - 255, 128):
            view = flags[r : r + 256, c : c + 256]
            if view.min() > 0 and view.max() < 16:
                y, x = r + 128, c + 128
                candidates.append(((2 * y - h) ** 2 + (2 * x - w) ** 2, y, x))
    return min(candidates)[1:] if candidates else None


def build(planes, examples):
    """Assemble a file with small independently decodable blocks, in row order."""
    ct, first, second, state = planes
    h, w = state.shape
    require(
        all(a.shape == (h, w) and a.dtype == np.uint8 for a in planes)
        and np.any(state)
        and not np.any((ct | first | second)[state == 0]),
        "Missing support or nonzero data outside the signal mask",
    )
    require(all(0 <= y < h and 0 <= x < w for y, x in examples), "Invalid preset")
    data = {
        "shape": [h, w],
        "edge": EDGE,
        "valid": int(np.count_nonzero(state)),
        "graded": int(np.count_nonzero(state & 16)),
        "positive": int(np.count_nonzero(state & 32)),
        "examples": examples,
        "outside": ungraded(state),
        "sha256": [sha256(np.ascontiguousarray(a)).hexdigest() for a in planes],
    }
    template = (HERE / "fragment_view.html.in").read_text(encoding="utf-8")
    js = (HERE / "fragment_view.js").read_text(encoding="utf-8")
    for token in ("__META__", "__BLOCKS__", "__SCRIPT__"):
        require(template.count(token) == 1, "Invalid viewer template")
    parts = []
    for r in range(0, h, EDGE):
        for c in range(0, w, EDGE):
            block = [a[r : r + EDGE, c : c + EDGE] for a in planes]
            b64 = b64encode(tile_bytes(block)).decode("ascii")
            parts.append(
                f'<script type="application/octet-stream" class="block">{b64}</script>'
            )
    return (
        template.replace("__SCRIPT__", js)
        .replace("__META__", json.dumps(data, separators=(",", ":")))
        .replace("__BLOCKS__", "\n".join(parts))
    ).encode("utf-8")


def release():
    support, marks = annotations(ROOT.parent / "p2" / "maps-fine.zip")
    a = [
        plane(ROOT / (key + ".tif"))
        for key in ("center", "mirror", "full", "valid", "coverage")
    ]
    for name, values in zip(PIXELS, a, strict=True):
        require(
            sha256(values).hexdigest() == PIXELS[name], "Different " + name + " image"
        )
    state = flags(*a[3:], support, marks)
    plan = json.loads((ROOT.parent / "p2" / "plan.json").read_bytes())
    examples = [(r + 64, c + 64) for r, c in plan["examples"]]
    require(
        examples == [(2240, 1344), (3136, 2368), (4416, 1088), (4800, 320)],
        "Different field presets",
    )
    return build((*a[:3], state), examples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="New self-contained HTML file")
    group.add_argument(
        "--verify", action="store_true", help="Rebuild and compare every byte"
    )
    args = p.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        p.error("Choose a new output file")
    try:
        page = release()
        if args.verify:
            require(page == (ROOT / "explore.html").read_bytes(), "Viewer differs")
        else:
            with args.output.open("xb") as f:
                f.write(page)
    except (KeyError, OSError, ValueError) as error:
        p.error(str(error))
    print("verified" if args.verify else "wrote", len(page), sha256(page).hexdigest())


if __name__ == "__main__":
    main()
