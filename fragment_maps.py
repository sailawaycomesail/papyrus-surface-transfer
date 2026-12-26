# SPDX-License-Identifier: MIT
"""Export and verify full-frame byte maps of PHerc0500P2."""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import tempfile
import numpy as np
import tifffile
from continuous_blend import encode, windows
from fragment_source import ROOT, check, sha, stack

NAMES = ("center", "valid", "coverage", "mirror", "full")


def grid(valid):
    rows = windows(valid.shape, (0, 0), valid.shape)
    coverage = np.zeros(valid.shape, dtype=np.uint8)
    selected = []
    for y, x in rows:
        signal = valid[y : y + 128, x : x + 128]
        if signal.any():
            coverage[y : y + 128, x : x + 128] += signal
            selected.append((y, x))
    check(
        np.array_equal(coverage > 0, valid) and int(coverage.max()) <= 9,
        "Incomplete raster coverage",
    )
    return selected, coverage


def source_maps(ct, valid):
    rows, count = grid(valid)
    check(
        len(rows) == 3748
        and sha(count)
        == "124a74d51ecb78ba319b57576e81abd22f41c56a340ab002ad3637cced912cd4",
        "Wrong contributing window plan",
    )
    return {"center": ct[10], "valid": valid.astype("u1") * 255, "coverage": count}


def write_tif(path, a):
    check(a.dtype == np.uint8 and a.ndim == 2, "Expected unsigned 8-bit raster")
    with path.open("xb") as f:
        tifffile.imwrite(
            f,
            a,
            photometric="minisblack",
            byteorder="<",
            tile=(128, 128),
            compression="lzw",
            maxworkers=1,
            metadata=None,
            software=False,
        )
    check(np.array_equal(tifffile.imread(path, key=0), a), "TIFF readback mismatch")


def check_map(path, a, exact):
    with tifffile.TiffFile(path) as f:
        p = f.pages[0]
        check(
            len(f.pages) == 1
            and p.shape == a.shape
            and p.dtype == np.uint8
            and p.is_tiled
            and p.tilewidth == p.tilelength == 128
            and int(p.photometric) == 1
            and int(p.tags.valueof("Orientation", 1)) == 1
            and p.compression.name == "LZW",
            "Invalid reference TIFF",
        )
        d = np.abs(a.astype("i2") - p.asarray())
    high = int(d.max())
    rec = {
        "pixels_sha256": sha(a),
        "different_bytes": int(np.count_nonzero(d)),
        "max_difference": high,
        "more_than_one": int(np.sum(d > 1)),
    }
    if exact:
        check(not high, "Decoded pixels differ in " + path.name)
    return rec


def export(ctfile, scores, out, exact):
    from fragment_score import blended

    ct, valid = stack(ctfile)
    ims = source_maps(ct, valid)
    floats, run = blended(ct, valid, scores)
    ims.update({k: encode(v) for k, v in floats.items()})
    report = {"run": run, "maps": {}}
    check(
        out is None
        or (not out.exists() and not out.is_symlink() and out.parent.is_dir()),
        "Use a fresh output directory",
    )
    for k, v in ims.items():
        report["maps"][k] = check_map(
            ROOT / (k + ".tif"), v, exact or k in ("center", "valid", "coverage")
        )
    if out is not None:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "delivery"
            stage.mkdir()
            for name in NAMES:
                write_tif(stage / (name + ".tif"), ims[name])
            (stage / "comparison.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            stage.rename(out)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--verify",
        action="store_true",
        help="Require byte-identical decoded TIFF arrays",
    )
    g.add_argument(
        "--out",
        type=Path,
        help="Write local maps and a numerical comparison without requiring identical rounding",
    )
    a = p.parse_args()
    print(
        json.dumps(export(a.ct, a.scores, a.out, a.verify), indent=2, allow_nan=False)
    )
