# SPDX-License-Identifier: MIT
"""Score complete ink windows, then reuse them when more CT arrives.

Local files only. The input is a depth_check render directory or a 21-page
grayscale CT TIFF with an explicit validity TIFF. Only pages 2 through 18
enter the pinned model. Inspect the plan before running on expensive inputs.
"""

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
from sweep_views import MODES, views

VERSION = "ink-resume-1"
MAX_AREA = 2048 * 2048
MIB = 2**20
SOURCES = (
    "ink_resume.py",
    "ink_orient.py",
    "continuous_cpu.py",
    "continuous_blend.py",
    "sweep_views.py",
    "ink_reference.py",
    "layout.json",
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_ok(p, limit):
    need(
        p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= limit,
        f"Missing, linked or oversized file: {p.name}",
    )
    return p


def digest(p):
    with file_ok(p, 512 * MIB).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(p):
    data = json.loads(file_ok(p, 8 * MIB).read_bytes())
    need(type(data) is dict, "Expected a JSON object")
    return data


def read_planes(p, mask=False):
    with tifffile.TiffFile(file_ok(p, 512 * MIB), is_ome=False) as tf:
        count = len(tf.pages)
        need(
            count in ((1, 21) if mask else (21,)),
            "Need 21 CT pages and 1 or 21 validity pages",
        )
        result = None
        for i, page in enumerate(tf.pages):
            need(
                page.axes == "YX"
                and page.samplesperpixel == 1
                and page.photometric == 1
                and page.tags.valueof("Orientation", 1) == 1
                and not page.subifds,
                "Use top-left min-is-black grayscale TIFF pages without pyramids",
            )
            dt = page.dtype
            need(
                dt is not None
                and (
                    dt.kind in "bu" and dt.itemsize == 1
                    if mask
                    else (dt == np.uint8 or dt == np.float32)
                ),
                "Expected uint8 or float32 CT and binary byte masks",
            )
            if result is None:
                h, w = page.shape
                need(
                    min(h, w) >= SIDE and h * w <= MAX_AREA,
                    "Each side must be at least 128, with at most 4,194,304 pixels per layer",
                )
                result = np.empty((count, h, w), dt)
            need(
                dt == result.dtype and page.shape == result.shape[1:],
                "Inconsistent TIFF planes",
            )
            result[i] = page.asarray(maxworkers=1)
    if mask:
        need(
            np.all(result <= 1) or np.all((result == 0) | (result == 255)),
            "Mask values must be 0/1 or 0/255",
        )
        return result != 0
    return result


def load(source, valid=None):
    source = Path(source)
    offsets = None
    if source.is_dir():
        need(valid is None, "A render directory uses its own valid.tif")
        data = read_json(source / "report.json")
        pins = data.get("sha256")
        need(
            data.get("rendered") is True and type(pins) is dict,
            "Expected a depth_check render",
        )
        for name in ("depth.tif", "valid.tif"):
            need(
                digest(source / name) == pins.get(name),
                "The render and its report do not match",
            )
        layers = data.get("layers")
        need(
            type(layers) is list
            and len(layers) == 21
            and all(
                type(d) is dict and type(d.get("offset")) in (float, int)
                for d in layers
            ),
            "Expected 21 numeric layer offsets",
        )
        offsets = [d["offset"] for d in layers]
        delta = np.diff(np.asarray(offsets, dtype=np.float64))
        need(
            np.isfinite(delta).all()
            and (np.all(delta > 0) or np.all(delta < 0))
            and np.allclose(delta, delta[0], rtol=1e-5, atol=1e-8),
            "Use 21 evenly spaced offsets in depth order",
        )
        valid = source / "valid.tif"
        source = source / "depth.tif"
    else:
        need(
            valid is not None,
            "Pass --valid with a stack or supply a depth_check render directory",
        )
        valid = Path(valid)
    ct = read_planes(source)
    mask = read_planes(valid, True)
    need(mask.shape[1:] == ct.shape[1:], "Mask dimensions do not match CT")
    usable = np.broadcast_to(mask, ct.shape)
    stack = np.zeros(ct.shape, "u1")
    for layer, ok, out in zip(ct, usable, stack, strict=True):
        if layer.dtype == np.float32:
            need(
                not np.isinf(layer).any() and not np.any(np.isnan(layer) & ok),
                "Nonfinite CT at a supported sample or infinite input",
            )
            need(
                not np.any(((layer < 0) | (layer > 255)) & ok),
                "CT must already be in 8-bit intensity units",
            )
            out[ok] = np.rint(layer[ok]).astype("u1")
        else:
            out[ok] = layer[ok]
    return (
        stack,
        usable,
        {
            "ct_sha256": digest(source),
            "valid_sha256": digest(valid),
            "valid_pages": len(mask),
            "ct_type": ct.dtype.name,
            "render_offsets_voxels": offsets,
        },
    )


def grid(stack, usable, mode):
    """Always keep the global grid, including the original view assignment."""
    need(mode in MODES, "Unknown view mode")
    present = usable[2:19].all(0)
    signal = stack[2:19].any(0)
    shape = signal.shape
    coords = windows(shape, (0, 0), shape)
    rows = {r: i for i, r in enumerate(sorted({p[0] for p in coords}))}
    cols = {c: i for i, c in enumerate(sorted({p[1] for p in coords}))}
    blocked = np.zeros(shape, bool)
    jobs = []
    counts = {"blocked": 0, "blank": 0, "ready": 0}
    for r, c in coords:
        a = np.s_[r : r + SIDE, c : c + SIDE]
        if not present[a].all():
            blocked[a] = True
            kind = "blocked"
        elif not signal[a].any():
            kind = "blank"
        else:
            kind = "ready"
        counts[kind] += 1
        jobs.append((r, c, views(mode, rows[r], cols[c]), kind))
    # An incomplete window may change every score it overlaps, including
    # positions also covered by another, complete window. Never renormalize
    # the remaining windows and present their values as the original blend.
    keep = signal & ~blocked
    reason = np.zeros(shape, "u1")
    reason[~signal] = 1
    reason[blocked] = 2
    reason[~present] = 3
    report = {
        "format": VERSION,
        "mode": mode,
        "shape_zyx": list(stack.shape),
        "windows": counts,
        "view_evaluations_if_uncached": sum(
            len(v) for _, _, v, k in jobs if k == "ready"
        ),
        "missing_rays": int((~present).sum()),
        "complete_rays_waiting_for_context": int((present & blocked).sum()),
        "unsupported_signal_only": int((~blocked & ~signal).sum()),
        "retained": int(keep.sum()),
        "reason_codes": {
            "0": "reportable",
            "1": "no central signal",
            "2": "complete ray, incomplete window",
            "3": "ray missing a model input",
        },
        "blocked_origins_rc": [[r, c] for r, c, _, k in jobs if k == "blocked"],
        "ready_origins_rc": [[r, c] for r, c, _, k in jobs if k == "ready"],
    }
    return jobs, reason, report


def runtime(mode, checkpoint):
    import torch
    from continuous_cpu import hann, sigmoid
    from ink_orient import Detector
    from ink_reference import WEIGHTS_SHA256

    need(
        checkpoint and digest(Path(checkpoint)) == WEIGHTS_SHA256,
        "Supply the pinned local checkpoint using --checkpoint or INK_REFERENCE_CHECKPOINT",
    )
    detector = Detector(checkpoint, device="cpu", batch_size=1)

    def predict(tile, ids):
        logits = detector.logits(tile[None], views=ids)
        return sigmoid(logits).mean(axis=1, dtype=np.float32)[0]

    path = Path(__file__).resolve().parent
    identity = {
        "format": VERSION,
        "mode": mode,
        "checkpoint_sha256": WEIGHTS_SHA256,
        "source": {p: digest(path / p) for p in SOURCES},
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_build": sha(torch.__config__.show().encode()),
        "threads": torch.get_num_threads(),
    }
    return hann(), predict, identity


def read_cache(folder, identity):
    if folder is None:
        return {}
    folder = Path(folder)
    need(
        folder.is_dir() and not folder.is_symlink(),
        "Expected a trusted local score directory",
    )
    report = read_json(folder / "resume.json")
    need(
        report.get("runtime") == identity and report.get("format") == VERSION,
        "Cache runtime, model, code or mode differs. Omit --reuse for a clean run.",
    )
    table = report.get("tiles")
    need(
        type(table) is dict and all(type(v) is dict for v in table.values()),
        "Invalid tile index",
    )
    return table


def infer(stack, jobs, reason, taper, predict, old, stage):
    shape = reason.shape
    total = np.zeros(shape, "<f4")
    weight = np.zeros_like(total)
    count = np.zeros(shape, "u1")
    tiles = {}
    reused = 0
    (stage / "tiles").mkdir()
    need(
        taper.shape == (SIDE, SIDE)
        and taper.dtype == np.float32
        and np.isfinite(taper).all()
        and taper.min() > 0,
        "Bad blend weights",
    )
    for r, c, ids, kind in jobs:
        if kind != "ready":
            continue
        a = np.s_[r : r + SIDE, c : c + SIDE]
        patch = stack[(slice(None), *a)].copy()
        key = f"{r}_{c}"
        source = sha(bytes(ids) + patch[2:19].tobytes())
        name = key + ".f32"
        previous = old[1].get(key, {})
        if previous.get("input") == source:
            folder = old[0] / "tiles"
            need(not folder.is_symlink(), "Linked tile directory")
            raw = file_ok(folder / name, 4 * SIDE * SIDE).read_bytes()
            need(
                len(raw) == 4 * SIDE * SIDE and sha(raw) == previous.get("score"),
                "Damaged score cache. Retry without --reuse.",
            )
            value = np.frombuffer(raw, "<f4").reshape(SIDE, SIDE)
            reused += 1
        else:
            value = predict(patch, ids)
        need(
            value.shape == (SIDE, SIDE)
            and value.dtype == np.float32
            and np.all((0 <= value) & (value <= 1)),
            "Invalid tile score",
        )
        raw = value.astype("<f4", copy=False).tobytes()
        (stage / "tiles" / name).write_bytes(raw)
        tiles[key] = {"input": source, "score": sha(raw)}
        total[a] += value * taper
        weight[a] += taper
        count[a] += 1
    ok = reason == 0
    need(np.all(weight[ok] > 0), "Missing blend contribution")
    np.divide(total, weight, out=total, where=ok)
    total[~ok] = np.nan
    count[~ok] = 0
    return (
        {"score": total, "valid": ok.astype("u1"), "coverage": count, "reason": reason},
        tiles,
        reused,
    )


def run(source, out=None, *, valid=None, mode="single", reuse=None, checkpoint=None):
    """With no output path, inspect the mask and report counts without PyTorch."""
    if out is not None:
        out = Path(out)
        need(
            out.parent.is_dir() and not out.exists() and not out.is_symlink(),
            "Use a new output directory under an existing parent",
        )
    else:
        need(reuse is None, "Planning does not inspect score caches")
    stack, usable, inputs = load(source, valid)
    jobs, reason, report = grid(stack, usable, mode)
    report["inputs"] = inputs
    if out is None:
        return report
    taper, predict, identity = runtime(mode, checkpoint)
    old = (Path(reuse) if reuse is not None else None, read_cache(reuse, identity))
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        images, tiles, reused = infer(stack, jobs, reason, taper, predict, old, stage)
        files = {}
        for name, data in images.items():
            p = stage / (name + ".tif")
            tifffile.imwrite(
                p,
                data,
                metadata=None,
                photometric="minisblack",
                byteorder="<",
                software=False,
            )
            files[p.name] = digest(p)
        report.update(
            tiles=tiles,
            reused=reused,
            evaluated=len(tiles) - reused,
            runtime=identity,
            outputs=files,
        )
        (stage / "resume.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        out.mkdir()
        for p in sorted(stage.iterdir(), key=lambda p: p.name == "resume.json"):
            p.rename(out / p.name)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="depth_check folder or 21-page uint8/float32 TIFF"
    )
    p.add_argument("output", type=Path, nargs="?", help="new directory")
    p.add_argument(
        "--valid",
        type=Path,
        help="one or 21 matching binary TIFF pages for direct TIFF input",
    )
    p.add_argument(
        "--plan", action="store_true", help="counts only, no weights or PyTorch needed"
    )
    p.add_argument("--mode", choices=sorted(MODES), default="single")
    p.add_argument(
        "--reuse",
        type=Path,
        help="trusted output directory of a prior run on this machine",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    a = p.parse_args()
    if a.plan != (a.output is None):
        p.error("Use --plan alone or supply a new output directory for scoring")
    try:
        report = run(
            a.source,
            a.output,
            valid=a.valid,
            mode=a.mode,
            reuse=a.reuse,
            checkpoint=a.checkpoint,
        )
    except (
        ValueError,
        TypeError,
        OSError,
        ImportError,
        RuntimeError,
        KeyError,
        IndexError,
    ) as exc:
        p.error(str(exc))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in (
                    "tiles",
                    "runtime",
                    "outputs",
                    "inputs",
                    "reason_codes",
                    "ready_origins_rc",
                    "blocked_origins_rc",
                )
            },
            indent=2,
        )
    )
    if report["retained"] == 0:
        print(
            "No score can be reported. Check missing CT, blank rays and blocked windows.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
