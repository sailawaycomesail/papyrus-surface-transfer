# SPDX-License-Identifier: MIT
"""Compare two registered PHerc0343P score maps at exactly the same addresses.

The labels and registration are external inputs. Only the explicit "fetch" command
uses the network. See CAMERA.md for credit, scope and the different upstream test.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from PIL import Image

SHAPE = (3440, 2060)
COMMIT = "7e96b969d3a1407504db4826543136573bda78b8"
REPO = "DomRusso2/ir-truth-9um"
LABELS = {
    "truth_ink.png": "e59ef573f32bb520b5f7ae167606ccac149cf20439e4135bbb596fd35fa9ae5e",
    "truth_noink.png": "52bb433693b609aa26e20edfd1c9e901b25d4230f3d35974e1125bb20807db1f",
    "valid.png": "2ad405459d0d2a5c2da22bd5c9ba15aef0a0851a0a38c715dee621b32b81e1fa",
}
CREDIT = (
    "IR photo and letter traces by the Vesuvius Challenge team. "
    "8.64 um registration and masks by Domenico Russo. CC BY-NC 4.0."
)
REFERENCE = {
    "repository": REPO,
    "commit": COMMIT,
    "canvas": list(SHAPE),
    "sha256": LABELS,
    "segment": "PHerc0343P/20250511003658",
    "credit": CREDIT,
}
OFFSETS = [(0, 0)] + [(dy, dx) for n in [4, -4, 9, -9] for dy, dx in [(n, 0), (0, n)]]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(folder):
    """Retrieve only fixed, size-bounded PNGs. Verify the full set before writing."""
    folder = Path(folder)
    check(not folder.exists(), "Choose a new directory for the reference.")
    payload = {}
    for name, digest in LABELS.items():
        url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/data/{name}"
        for delay in (0, 2, 5, 10):
            if delay:
                time.sleep(delay)
            try:
                with urlopen(url, timeout=30) as r:
                    check(r.geturl() == url, "Unexpected redirect.")
                    data = r.read(256 * 1024)
                break
            except (URLError, TimeoutError, ConnectionError):
                if delay == 10:
                    raise
        check(sha(data) == digest, f"Unexpected contents for {name}.")
        payload[name] = data
    folder.mkdir()
    for n, v in payload.items():
        with (folder / n).open("xb") as f:
            f.write(v)
    reference(folder)
    return REFERENCE


def reference(folder):
    arrays = []
    for name, digest in LABELS.items():
        with (Path(folder) / name).open("rb") as f:
            data = f.read(256 * 1024)
        check(sha(data) == digest, f"Expected the pinned {name} from {REPO}.")
        with Image.open(io.BytesIO(data)) as image:
            check(
                image.mode == "L" and image.size == SHAPE[::-1],
                "Expected native grayscale masks.",
            )
            arrays.append(np.asarray(image) > 0)
    ink, paper, valid = arrays
    check(
        [int(t.sum()) for t in arrays] == [227278, 1827547, 3850262],
        "Reference counts changed.",
    )
    check(
        not (ink & paper).any() and not ((ink | paper) & ~valid).any(),
        "Conflicting labels.",
    )
    return ink, paper, valid


def load_file(path, mask=False):
    """Decode a local scalar NPY or TIFF. Never permit pickles or extra planes."""
    path = Path(path)
    with path.open("rb") as f:
        data = f.read(80 * 1024**2 + 1)
    check(len(data) <= 80 * 1024**2, "One map exceeds 80 MiB.")
    buf = io.BytesIO(data)
    if path.suffix.lower() == ".npy":
        check(data.startswith(b"\x93NUMPY"), "Expected a single NPY array.")
        # Bound the shape before trusting the header for allocation.
        version = np.lib.format.read_magic(buf)
        check(version in {(1, 0), (2, 0)}, "Use a version 1 or 2 NPY.")
        read = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, _, dtype = read(buf)
        check(
            shape == SHAPE
            and dtype.kind in "buf"
            and dtype.itemsize <= 8
            and len(data) - buf.tell() == SHAPE[0] * SHAPE[1] * dtype.itemsize,
            "Expected one numeric 3440 by 2060 NPY without trailing data.",
        )
        buf.seek(0)
        a = np.load(buf, allow_pickle=False)
    else:
        check(path.suffix.lower() in {".tif", ".tiff"}, "Expected .npy or .tif.")
        import tifffile

        with tifffile.TiffFile(buf) as tf:
            check(len(tf.pages) == 1, "Expected a single-page scalar TIFF.")
            pg = tf.pages[0]
            check(
                pg.shape == SHAPE
                and pg.samplesperpixel == 1
                and pg.photometric == 1
                and pg.tags.valueof("Orientation", 1) == 1
                and pg.dtype.kind in "buf"
                and pg.dtype.itemsize <= 8,
                "Expected one native, top-left, black-is-zero 3440 by 2060 TIFF.",
            )
            a = pg.asarray(maxworkers=1)
    check(a.shape == SHAPE, "Wrong map shape.")
    if mask:
        check(
            a.dtype.kind in "bu" and np.isin(a, [0, 1, 255]).all(),
            "Use a boolean or unsigned 0/1 or 0/255 support mask.",
        )
        return a != 0, sha(data)
    check(
        a.dtype.kind == "f" and a.dtype.itemsize in (4, 8),
        "Use float32 or float64 raw probabilities. Do not use display images.",
    )
    check(
        not np.isinf(a).any() and not ((a < 0) | (a > 1)).any(),
        "Expected probabilities from 0 to 1, with NaN for missing positions.",
    )
    return a, sha(data)


def counts(pos, neg):
    p = int(np.count_nonzero(pos))
    q = int(np.count_nonzero(neg))
    return {"positive": p, "negative": q, "n": p + q}


def rank(pos, neg):
    """Mann–Whitney with half ties, and step AP grouped at each score."""
    p, n = len(pos), len(neg)
    if not p or not n:
        return {"auc": None, "ap": None}
    x, y = np.sort(pos), np.sort(neg)
    below = y.searchsorted(x, "left")
    le = y.searchsorted(x, "right")
    # Each positive contributes once, including each positive member of a tie.
    auc = (int(below.sum(dtype=np.int64)) + int(le.sum(dtype=np.int64))) / (2 * p * n)
    tp = p - x.searchsorted(x, "left")
    ap = float(np.mean(tp / (tp + n - below), dtype=np.float64))
    return {"auc": auc, "ap": ap}


def summary(a, b, pi, ni):
    p, n = len(pi[0]), len(ni[0])
    x = rank(a[pi], a[ni])
    y = rank(b[pi], b[ni])
    return {
        "positive": p,
        "negative": n,
        "n": p + n,
        "prevalence": p / (p + n) if p + n else None,
        "a": x,
        "b": y,
        "delta_auc": y["auc"] - x["auc"] if p * n else None,
        "delta_ap": y["ap"] - x["ap"] if p * n else None,
    }


def compare(a, b, ink, paper, *, mask_a=None, mask_b=None, details=False):
    check(
        a.shape == b.shape == ink.shape == paper.shape and a.ndim == 2,
        "Address mismatch.",
    )
    check(
        ink.dtype == paper.dtype == bool and not np.any(ink & paper),
        "Conflicting labels.",
    )
    support = []
    for x, mask in [(a, mask_a), (b, mask_b)]:
        check(
            x.dtype.kind == "f"
            and not np.isinf(x).any()
            and not ((x < 0) | (x > 1)).any(),
            "Invalid detector output.",
        )
        ok = np.isfinite(x)
        if mask is not None:
            check(mask.shape == x.shape and mask.dtype == bool, "Invalid support mask.")
            ok &= mask
        support.append(ok)
    left, right = support
    ok = left & right
    coverage = {"eligible": counts(ink, paper)}
    for key, region in [
        ("missing_a", ~left),
        ("missing_b", ~right),
        ("missing_both", ~(left | right)),
        ("excluded", ~ok),
    ]:
        coverage[key] = counts(ink & region, paper & region)
    pi = np.nonzero(ink & ok)
    ni = np.nonzero(paper & ok)
    check(
        len(pi[0]) and len(ni[0]), "Common support must contain marked and clean paper."
    )
    common = summary(a, b, pi, ni)
    report = {"common": common, "coverage": coverage}
    if details:
        report.update(diagnostics(a, b, pi, ni, ok))
    return report


def diagnostics(a, b, pi, ni, ok):
    h, w = ok.shape
    omissions = []
    for block in range(16):

        def omit(idx, block=block):
            y, x = idx
            sel = ((4 * y // h) * 4 + (4 * x // w)) != block
            return y[sel], x[sel]

        u, v = omit(pi), omit(ni)
        omitted = len(pi[0]) + len(ni[0]) - len(u[0]) - len(v[0])
        omissions.append(
            {"block": block, "dropped": omitted, "scores": summary(a, b, u, v)}
        )

    def joint(index):
        y, x = index
        for dy, dx in OFFSETS:
            inside = (y + dy >= 0) & (x + dx >= 0) & (y + dy < h) & (x + dx < w)
            y, x = y[inside], x[inside]
            hit = ok[y + dy, x + dx]
            y, x = y[hit], x[hit]
        return y, x

    (iy, ix), (ny, nx) = joint(pi), joint(ni)
    shifts = [
        {
            "dy": dy,
            "dx": dx,
            "scores": summary(a, b, (iy + dy, ix + dx), (ny + dy, nx + dx)),
        }
        for dy, dx in OFFSETS
    ]
    return {"omissions": omissions, "shift": shifts}


def demo():
    a = np.array([[1.0, 0.0, 0.5, 0.5], [1.0, 0.0, np.nan, 1.0]])
    b = np.array([[1.0, 0.5, 0.5, 0.0], [0.0, 1.0, 1.0, np.nan]])
    ink = np.array([[1, 0, 1, 0], [0, 0, 1, 0]], bool)
    paper = ~ink
    return {
        "kind": "synthetic",
        "example": "Two rows of four scores. One missing in each map.",
        **compare(a, b, ink, paper),
    }


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="command")
    subs.add_parser("demo", help="Check ranking on toy arrays, no files needed.")
    subs.add_parser(
        "fetch", help="Download three pinned reference masks."
    ).add_argument("folder", type=Path)
    subs.add_parser(
        "check", help="Check previously obtained reference files offline."
    ).add_argument("folder", type=Path)
    s = subs.add_parser(
        "compare", help="Compare raw probabilities at common labeled positions."
    )
    s.add_argument("folder", type=Path)
    s.add_argument("a", type=Path)
    s.add_argument("b", type=Path)
    s.add_argument("--mask-a", type=Path)
    s.add_argument("--mask-b", type=Path)
    s.add_argument(
        "--sensitivity",
        action="store_true",
        help="Also omit each of 16 blocks and test nine placements.",
    )
    args = parser.parse_args(argv)
    if args.command == "demo":
        return demo()
    if args.command == "fetch":
        return fetch(args.folder)
    ink, paper, valid = reference(args.folder)
    if args.command == "check":
        return dict(
            registration=REFERENCE, **counts(ink, paper), valid=int(valid.sum())
        )
    a, ha = load_file(args.a)
    b, hb = load_file(args.b)
    files = {"a": ha, "b": hb}
    masks = {}
    for key in ["mask_a", "mask_b"]:
        if getattr(args, key):
            masks[key], files[key] = load_file(getattr(args, key), True)
    return {
        "format": "camera-pair/1",
        "kind": "registered",
        "registration": REFERENCE,
        "files": files,
        "method": "Unquantized AUROC (half ties) and step AP. B minus A on jointly supported labels.",
        **compare(a, b, ink, paper, details=args.sensitivity, **masks),
    }


if __name__ == "__main__":
    try:
        print(json.dumps(run(), sort_keys=True, allow_nan=False, indent=2))
    except (ValueError, OSError, EOFError) as exc:
        sys.exit(f"Camera comparison failed: {exc}")
