# SPDX-License-Identifier: MIT
"""Compare two in-plane detector passes on a local 21-page uint8 CT TIFF."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from continuous_blend import SIDE, windows


def digest(a):
    """SHA-256 of decoded C-order bytes, little endian for multibyte numbers."""
    return hashlib.sha256(
        np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    ).hexdigest()


def read_tiff(path, *, mask=False):
    """Use physical IFD order only. Never follow external OME file references."""
    with tifffile.TiffFile(path, is_ome=False) as tf:
        n = 1 if mask else 21
        if len(tf.pages) != n:
            raise ValueError(f"Expected {n} grayscale TIFF page(s) in {path.name}")
        data = None
        for i, page in enumerate(tf.pages):
            if (
                page.axes != "YX"
                or page.photometric != tifffile.PHOTOMETRIC.MINISBLACK
                or page.tags.valueof("Orientation", 1) != 1
                or page.samplesperpixel != 1
                or page.dtype is None
                or (page.dtype.kind not in "bu" if mask else page.dtype != np.uint8)
                or page.subifds
            ):
                raise ValueError(
                    f"Unsupported page {i} in {path.name}. Use top-left, grayscale "
                    "min-is-black TIFFs, uint8 for CT and binary for support."
                )
            if data is None:
                if min(page.shape) < SIDE:
                    raise ValueError("Rows and columns must each be at least 128")
                data = np.empty((n, *page.shape), dtype=page.dtype)
            if page.shape != data.shape[1:] or page.dtype != data.dtype:
                raise ValueError("TIFF pages differ in shape or dtype")
            data[i] = page.asarray(maxworkers=1)
    if not mask:
        return data
    if not (np.all(data <= 1) or np.all((data == 0) | (data == 255))):
        raise ValueError("Use a binary mask, 0/1 or 0/255")
    return data[0] != 0


def support(stack, valid=None):
    """P2's central-depth signal test, intersected with optional user support."""
    if (
        stack.dtype != np.uint8
        or stack.ndim != 3
        or len(stack) != 21
        or min(stack.shape[1:]) < SIDE
    ):
        raise ValueError("Expected uint8 [21,H,W] with H,W >= 128")
    signal = np.any(stack[2:19], axis=0)
    if valid is None:
        return signal
    if valid.shape != signal.shape or valid.dtype != bool:
        raise ValueError("The support mask must match the CT page dimensions")
    return signal & valid


def schedule(ok):
    """Skip only windows containing no supported centers at all."""
    coords = windows(ok.shape, (0, 0), ok.shape)
    active = [(r, c) for r, c in coords if ok[r : r + SIDE, c : c + SIDE].any()]
    if not active:
        raise ValueError("No supported CT centers on planes 2 through 18")
    return active, len(coords) - len(active)


def prepare(stack, valid=None):
    ok = support(stack, valid)
    coords, skipped = schedule(ok)
    plan = {
        "shape_zyx": list(stack.shape),
        "stack": digest(stack),
        "mask": digest(valid) if valid is not None else None,
        "mask_excluded": int(valid.size - valid.sum()) if valid is not None else 0,
        "signal_excluded_inside_mask": int(
            (valid.sum() if valid is not None else ok.size) - ok.sum()
        ),
        "supported": int(ok.sum()),
        "window_size": SIDE,
        "stride": 64,
        "last_window": "flush to the bottom and right edges, no padding",
        "windows": len(coords),
        "blank_windows_skipped": skipped,
        "forward_passes": 2 * len(coords),
    }
    return ok, coords, plan


def combine(stack, ok, coords, taper, predict, *, progress=False):
    """Accumulate two probability maps one whole window at a time in row-major order."""
    if (
        taper.shape != (SIDE, SIDE)
        or taper.dtype != np.float32
        or not np.isfinite(taper).all()
        or taper.min() <= 0
    ):
        raise ValueError("Expected a positive finite float32 taper")
    accum = np.zeros((2, *ok.shape), np.float32)
    weight = np.zeros(ok.shape, np.float32)
    count = np.zeros(ok.shape, np.uint8)
    for i, (r, c) in enumerate(coords, 1):
        area = np.s_[r : r + SIDE, c : c + SIDE]
        tile = stack[(slice(None), *area)].copy()
        tile[:, ~ok[area]] = 0
        both = predict(tile[None])
        if (
            both.shape != (1, 2, SIDE, SIDE)
            or both.dtype != np.float32
            or not np.all((0 <= both) & (both <= 1))
        ):
            raise ValueError(f"Invalid detector probabilities at row {r}, column {c}")
        accum[(slice(None), *area)] += both[0] * taper
        weight[area] += taper
        count[area] += 1
        if progress and (i == len(coords) or i % 25 == 0):
            print(f"Scored {i}/{len(coords)} windows", file=sys.stderr, flush=True)
    if np.any((weight <= 0) & ok) or count.max() > 9:
        raise ValueError("Unexpected overlap coverage")
    # As in p2_cpu.blend, average the two *merged* maps in float32.
    np.divide(accum, weight, out=accum, where=ok)
    accum[:, ~ok] = np.nan
    count[~ok] = 0
    base, turn = accum
    return {
        "baseline": base,
        "turn": turn,
        "paired": (base + turn) * np.float32(0.5),
        "disagreement": np.abs(base - turn),
        "valid": ok.astype(np.uint8),
        "coverage": count,
    }


def output_path(path):
    if path.exists() or path.is_symlink():
        raise ValueError(
            "Choose a new output directory. Existing paths are never overwritten."
        )
    if not path.parent.is_dir():
        raise ValueError("The parent of the output directory must exist")


def save(out, arrays, report):
    output_path(out)
    files = {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        for key, a in arrays.items():
            path = stage / (key + ".tif")
            tifffile.imwrite(
                path,
                a,
                metadata=None,
                photometric="minisblack",
                byteorder="<",
                software=False,
            )
            files[path.name] = {"dtype": a.dtype.name, "array_sha256": digest(a)}
        report = {**report, "outputs": files}
        (stage / "pair.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        # mkdir is exclusive even if another process has started the same job.
        out.mkdir()
        for entry in sorted(stage.iterdir(), key=lambda p: p.suffix == ".json"):
            entry.rename(out / entry.name)
    return report


def run(stack_path, out, valid_path=None, checkpoint=None, *, progress=False):
    if out is not None:
        output_path(out)
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError(
                "Supply a local --checkpoint or set INK_REFERENCE_CHECKPOINT"
            )
    stack = read_tiff(stack_path)
    mask = read_tiff(valid_path, mask=True) if valid_path is not None else None
    ok, coords, plan = prepare(stack, mask)
    if out is None:
        return plan
    import torch

    from continuous_cpu import hann
    from ink_reference import LAYOUT_SHA256, WEIGHTS_SHA256
    from p2_cpu import predict

    torch.set_num_threads(1)
    taper = hann()
    arrays = combine(
        stack, ok, coords, taper, lambda x: predict(x, checkpoint), progress=progress
    )
    report = {
        **plan,
        "format": "paired-ct-1",
        "checkpoint": WEIGHTS_SHA256,
        "layout": LAYOUT_SHA256,
        "taper": digest(taper),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "tifffile": tifffile.__version__,
        },
        "axes": "Input page,row,column. All outputs row,column without a spatial transform.",
        "support": "Any nonzero CT on pages 2..18 inclusive AND optional mask. Invalid rays zeroed before scoring. Invalid outputs NaN, validity and coverage zero.",
        "blend": "Float32 per-window sigmoid probabilities, 128-point nonperiodic Hann outer product normalized to peak 1 and floored at 0.001. Weighted mean per orientation.",
        "paired": "Mean of baseline and spatially restored 180-degree XY pass. Depth order unchanged.",
        "disagreement": "Absolute difference of the two blended maps. No uncertainty calibration.",
        "scope": "Uncalibrated detector response. Respect the source CT license. See PAIR.md and DATA.md for example attribution.",
        "hashes": "SHA-256 of decoded arrays, C order, little endian. Optional mask normalized to 0/1 bytes.",
    }
    return save(out, arrays, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stack", type=Path, help="21 grayscale uint8 pages, at least 128 by 128"
    )
    p.add_argument(
        "output", type=Path, nargs="?", help="new directory for TIFFs and pair.json"
    )
    p.add_argument(
        "--valid", type=Path, help="optional single-page binary support TIFF"
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=os.getenv("INK_REFERENCE_CHECKPOINT"),
        help="pinned local step-075000.pth or set INK_REFERENCE_CHECKPOINT",
    )
    p.add_argument(
        "--plan",
        action="store_true",
        help="inspect inputs and count passes, without PyTorch or output",
    )
    a = p.parse_args()
    if (a.output is None) != a.plan:
        p.error(
            "Supply a new output directory for inference or use --plan without output"
        )
    try:
        report = run(a.stack, a.output, a.valid, a.checkpoint, progress=True)
    except (
        ValueError,
        OSError,
        ImportError,
        RuntimeError,
        KeyError,
        IndexError,
    ) as exc:
        p.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
