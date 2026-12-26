# SPDX-License-Identifier: MIT
"""Score a local 21-page CT TIFF, or an exact ROI of its full sliding-window map."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import tifffile

from continuous_blend import SIDE, windows
from pair import digest, output_path, read_tiff, support
from sweep_views import MODES, views


def _rectangle(shape, roi):
    if roi is None:
        return 0, 0, *shape
    if len(roi) != 4 or not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in roi
    ):
        raise ValueError("Expected four integer ROI coordinates")
    r, c, h, w = map(int, roi)
    if min(r, c) < 0 or min(h, w) < 1 or r + h > shape[0] or c + w > shape[1]:
        raise ValueError("ROI must be nonempty and inside the stack")
    return r, c, h, w


def _intersects(origin, roi):
    r, c = origin
    y, x, h, w = roi
    return r < y + h and r + SIDE > y and c < x + w and c + SIDE > x


def prepare(stack, mask=None, *, mode="full", roi=None, batch_size=1, device="cpu"):
    """Plan complete batches on the full canvas before filtering for an ROI."""
    if mode not in MODES or device not in ("cpu", "cuda"):
        raise ValueError("Unknown mode or device")
    if type(batch_size) is not int or batch_size not in (1, 2, 4):
        raise ValueError("batch_size must be 1, 2 or 4")
    ok = support(stack, mask)
    if not ok.any():
        raise ValueError("No supported CT centers on planes 2 through 18")
    roi = _rectangle(ok.shape, roi)
    top, left, h, w = roi
    local = np.s_[top : top + h, left : left + w]
    # Each group fills in row-major order. Keep the same batch companions and
    # batch slot as a whole-map call, even when only one member touches the ROI.
    coords = windows(ok.shape, (0, 0), ok.shape)
    rows = {r: i for i, r in enumerate(sorted({r for r, _ in coords}))}
    cols = {c: i for i, c in enumerate(sorted({c for _, c in coords}))}
    current = {}
    batches = []
    skipped = outside = used = 0
    for r, c in coords:
        if not ok[r : r + SIDE, c : c + SIDE].any():
            skipped += 1
            continue
        ids = views(mode, rows[r], cols[c])
        if ids not in current or len(current[ids]) == batch_size:
            current[ids] = []
            batches.append((ids, current[ids]))
        current[ids].append((r, c))
        if _intersects((r, c), roi):
            used += 1
        else:
            outside += 1
    batches = [
        (ids, group)
        for ids, group in batches
        if any(_intersects(q, roi) for q in group)
    ]
    evaluated = sum(len(group) for ids, group in batches)
    selected = int(ok[local].sum())
    allowed = h * w if mask is None else int(mask[local].sum())
    plan = {
        "format": "ink-sweep-1",
        "shape_zyx": list(stack.shape),
        "roi": list(roi),
        "mode": mode,
        "device": device,
        "batch_size": batch_size,
        "view_groups": [list(item) for item in MODES[mode]],
        "stack": digest(stack),
        "mask": digest(mask) if mask is not None else None,
        "supported": selected,
        "mask_excluded": h * w - allowed,
        "signal_excluded_inside_mask": allowed - selected,
        "window_size": SIDE,
        "stride": 64,
        "global_grid_rc": [len(rows), len(cols)],
        "global_windows": len(coords),
        "global_blank_windows_skipped": skipped,
        "global_active_outside_roi": outside,
        "windows": used,
        "batch_companions": evaluated - used,
        "evaluated_windows": evaluated,
        "forward_passes": sum(len(ids) * len(group) for ids, group in batches),
        "batched_calls": sum(len(ids) for ids, _ in batches),
    }
    return ok, batches, plan


def combine(stack, ok, batches, roi, taper, detector, sigmoid, *, progress=False):
    """Predict by view group, restoring row-major order before float32 addition."""
    y, x, h, w = roi
    valid = ok[y : y + h, x : x + w]
    numerator = np.zeros((h, w), np.float32)
    weight = np.zeros_like(numerator)
    count = np.zeros((h, w), np.uint8)
    ordered = iter(
        sorted(q for _, group in batches for q in group if _intersects(q, roi))
    )
    head = next(ordered, None)
    waiting = {}
    for i, (ids, group) in enumerate(batches, 1):
        batch = np.empty((len(group), 21, SIDE, SIDE), np.uint8)
        for tile, (r, c) in zip(batch, group, strict=True):
            src = np.s_[r : r + SIDE, c : c + SIDE]
            tile[:] = stack[(slice(None), *src)]
            tile[:, ~ok[src]] = 0
        logits = detector.logits(batch, views=ids)
        if (
            logits.shape != (len(group), len(ids), SIDE, SIDE)
            or logits.dtype != np.float32
            or not np.isfinite(logits).all()
        ):
            raise ValueError("Unexpected detector output")
        means = sigmoid(logits).mean(axis=1, dtype=np.float32)
        if not np.all((0 <= means) & (means <= 1)):
            raise ValueError("Invalid window probability")
        for q, value in zip(group, means, strict=True):
            if _intersects(q, roi):
                waiting[q] = value
        while head in waiting:
            r, c = head
            a, b = max(y, r), max(x, c)
            end_r, end_c = min(y + h, r + SIDE), min(x + w, c + SIDE)
            src = np.s_[a - r : end_r - r, b - c : end_c - c]
            dst = np.s_[a - y : end_r - y, b - x : end_c - x]
            numerator[dst] += waiting.pop(head)[src] * taper[src]
            weight[dst] += taper[src]
            count[dst] += 1
            head = next(ordered, None)
        if progress and (i == len(batches) or i % 25 == 0):
            print(f"Scored {i}/{len(batches)} batches", file=sys.stderr, flush=True)
    if waiting or head is not None or np.any((weight <= 0) & valid) or count.max() > 9:
        raise ValueError("Unexpected overlap coverage")
    np.divide(numerator, weight, out=numerator, where=valid)
    numerator[~valid] = np.nan
    count[~valid] = 0
    return {"score": numerator, "valid": valid.astype(np.uint8), "coverage": count}


def save(out, arrays, report):
    output_path(out)
    files = {}
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        for key, a in arrays.items():
            p = stage / (key + ".tif")
            tifffile.imwrite(
                p,
                a,
                metadata=None,
                photometric="minisblack",
                byteorder="<",
                software=False,
            )
            files[p.name] = {"dtype": a.dtype.name, "array_sha256": digest(a)}
        report = {**report, "outputs": files}
        (stage / "sweep.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        out.mkdir()
        for entry in sorted(stage.iterdir(), key=lambda p: p.suffix == ".json"):
            entry.rename(out / entry.name)
    return report


def run(
    stack_path,
    out=None,
    valid_path=None,
    checkpoint=None,
    *,
    mode="full",
    roi=None,
    device="cpu",
    batch_size=1,
    progress=False,
):
    """Plan with out=None, otherwise write a new directory of TIFFs and sweep.json."""
    start = perf_counter()
    if out is not None:
        out = Path(out)
        output_path(out)
        if not checkpoint or not Path(checkpoint).is_file():
            raise ValueError(
                "Supply a local --checkpoint or set INK_REFERENCE_CHECKPOINT"
            )
    stack = read_tiff(Path(stack_path))
    mask = read_tiff(Path(valid_path), mask=True) if valid_path is not None else None
    ok, batches, plan = prepare(
        stack, mask, mode=mode, roi=roi, batch_size=batch_size, device=device
    )
    if out is None:
        return plan
    prepared = perf_counter()
    import torch

    from continuous_cpu import hann, sigmoid
    from ink_orient import Detector
    from ink_reference import LAYOUT_SHA256, WEIGHTS_SHA256

    if progress:
        print(
            f"{plan['windows']} contributing windows, {plan['batch_companions']} companions, {plan['forward_passes']} view evaluations",
            file=sys.stderr,
            flush=True,
        )
    detector = Detector(checkpoint, device=device, batch_size=batch_size)
    taper = hann()
    loaded = perf_counter()
    arrays = combine(
        stack, ok, batches, plan["roi"], taper, detector, sigmoid, progress=progress
    )
    finished = perf_counter()
    report = {
        **plan,
        "checkpoint": WEIGHTS_SHA256,
        "layout": LAYOUT_SHA256,
        "taper": digest(taper),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "tifffile": tifffile.__version__,
            "torch": str(torch.__version__),
        },
        "seconds": {
            "input_and_plan": prepared - start,
            "model_setup": loaded - prepared,
            "inference_and_blend": finished - loaded,
            "total_before_export": finished - start,
        },
        "axes": "ROI is top,left,height,width in input pixels. Output row,column zero maps to top,left.",
        "support": "Any nonzero CT on zero-based pages 2..18 AND optional mask. Unsupported columns zeroed before scoring, float outputs NaN, valid and coverage zero.",
        "placement": "Stride 64, last window flush to each edge. Zero-based global window ordinals before blank removal. Retain whole inference batches touching the ROI.",
        "blend": "Mean of sigmoid probabilities within each window, then float32 row-major Hann blend, peak-normalized and floored at 0.001.",
        "hashes": "SHA-256 of decoded C-order bytes, little endian. Optional mask normalized to 0/1 bytes.",
        "scope": "Uncalibrated detector response. Respect the license and attribution of the source CT.",
    }
    if device == "cuda":
        report["versions"].update(
            cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()
        )
        report["gpu"] = torch.cuda.get_device_name()
    return save(out, arrays, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stack", type=Path, help="local 21-page grayscale uint8 TIFF")
    p.add_argument("output", nargs="?", type=Path, help="new output directory")
    p.add_argument(
        "--plan",
        action="store_true",
        help="count windows and passes without PyTorch or output",
    )
    p.add_argument(
        "--valid", type=Path, help="optional single-page binary support TIFF"
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=os.getenv("INK_REFERENCE_CHECKPOINT"),
        help="local pinned step-075000.pth or set INK_REFERENCE_CHECKPOINT",
    )
    p.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"),
        help="zero-based output rectangle, preserving full input context",
    )
    p.add_argument("--mode", choices=tuple(MODES), default="full")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    a = p.parse_args()
    if (a.output is None) != a.plan:
        p.error(
            "Supply a new output directory for inference or use --plan without output"
        )
    try:
        report = run(
            a.stack,
            a.output,
            a.valid,
            a.checkpoint,
            mode=a.mode,
            roi=a.roi,
            device=a.device,
            batch_size=a.batch_size,
            progress=True,
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        IndexError,
    ) as exc:
        p.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
