# SPDX-License-Identifier: MIT
"""Compute mirror and eight-view maps together, with restartable per-batch results.

Use a fresh directory per run. Resume only your own trusted local cache.
No model or data files are downloaded by this step.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from itertools import batched
import numpy as np

from continuous_blend import windows
from fragment_source import CT, check, sha, stack
from sweep_views import AXES

MODEL = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
TAPER = "4733c824a2daffd50af0cbcc91a203de0412f2335c49eb7191900b8c352e366f"
NAMES = ("mirror", "full")


def active(valid):
    return [
        (y, x)
        for y, x in windows(valid.shape, (0, 0), valid.shape)
        if valid[y : y + 128, x : x + 128].any()
    ]


def extract(ct, coords):
    return np.stack([ct[:, y : y + 128, x : x + 128] for y, x in coords])


def average(probs):
    check(
        probs.dtype == np.float32
        and probs.ndim == 4
        and len(probs) > 0
        and probs.shape[1:] == (8, 128, 128)
        and np.all((probs >= 0) & (probs <= 1)),
        "Expected eight aligned probability maps",
    )
    return np.stack([np.stack([p[list(AXES)].mean(0), p.mean(0)]) for p in probs])


def fixed(rows, batch_size):
    check(
        type(batch_size) is int and batch_size in (1, 2, 4), "Use batch size 1, 2 or 4"
    )
    return {
        "schema": "fragment-1",
        "ct": CT,
        "weights": MODEL,
        "stride": 64,
        "window": 128,
        "orientations": [list(AXES), list(range(8))],
        "taper": TAPER,
        "active": len(rows),
        "coordinates": sha(np.asarray(rows, dtype="<i4")),
        "batch_size": batch_size,
    }


def meta(rows, engine, batch_size):
    import torch

    return {
        **fixed(rows, batch_size),
        "device": engine,
        "gpu": torch.cuda.get_device_name() if engine == "cuda" else None,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }


def header(folder, rows):
    p = folder / "run.json"
    check(
        p.is_file() and not p.is_symlink() and p.stat().st_size < 4096,
        "Unknown run directory",
    )
    desc = json.loads(p.read_bytes())
    keys = fixed(rows, desc.get("batch_size"))
    check(
        all(desc[k] == v for k, v in keys.items())
        and set(desc) == set(keys) | {"device", "gpu", "torch", "numpy"}
        and desc["device"] in ("cpu", "cuda"),
        "Incompatible run",
    )
    return desc


def install(path, **data):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        item = Path(tmp) / "batch.npz"
        with item.open("xb") as f:
            np.savez(f, **data)
        os.link(item, path)


def prepare(folder, description, taper):
    check(not folder.is_symlink(), "Use a regular output directory")
    check(
        taper.dtype == np.float32 and taper.shape == (128, 128) and sha(taper) == TAPER,
        "Changed blend weights",
    )
    if not folder.exists():
        check(folder.parent.is_dir(), "Missing parent directory")
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            d = Path(tmp) / "initial"
            d.mkdir()
            (d / "run.json").write_text(
                json.dumps(description, sort_keys=True, indent=2) + "\n"
            )
            np.save(d / "hann.npy", taper, allow_pickle=False)
            d.rename(folder)
    check(
        not (folder / "run.json").is_symlink()
        and json.loads((folder / "run.json").read_bytes()) == description,
        "Run settings differ. Use a new directory or the original device, versions and batch size.",
    )
    weights(folder)


def weights(folder):
    t = folder / "hann.npy"
    check(
        t.is_file() and not t.is_symlink() and t.stat().st_size < 70000,
        "Missing blend weights",
    )
    a = np.load(t, allow_pickle=False)
    check(
        a.shape == (128, 128) and a.dtype == np.float32 and sha(a) == TAPER,
        "Invalid taper",
    )
    return a


def batches(folder, rows, bs):
    for i, coords in enumerate(batched(rows, bs)):
        yield folder / f"batch-{i:04d}.npz", coords


def put(path, coords, data, a):
    check(
        a.shape == (len(coords), 2, 128, 128)
        and a.dtype == np.float32
        and np.all((a >= 0) & (a <= 1)),
        "Invalid predictions",
    )
    install(
        path,
        coords=np.asarray(coords, dtype="<i4"),
        source=sha(data),
        scores=a,
        digest=sha(a),
    )


def get(path, coords, data):
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size < 600000,
        "Missing or invalid batch " + path.name,
    )
    with np.load(path, allow_pickle=False) as z:
        check(
            sorted(z.files) == ["coords", "digest", "scores", "source"]
            and np.array_equal(z["coords"], coords)
            and str(z["source"]) == sha(data),
            "Mismatched CT or coordinates in " + path.name,
        )
        a = z["scores"]
        check(
            a.shape == (len(coords), 2, 128, 128)
            and a.dtype == np.float32
            and np.all((a >= 0) & (a <= 1))
            and str(z["digest"]) == sha(a),
            "Invalid prediction in " + path.name,
        )
        return a


def infer(ctfile, folder, checkpoint, device, bs, delay):
    from continuous_cpu import hann, sigmoid
    from ink_orient import Detector

    ct, valid = stack(ctfile)
    rows = active(valid)
    check(len(rows) == 3748 and 0 <= delay <= 60, "Invalid plan or delay")
    model = Detector(checkpoint, device=device, batch_size=bs)
    description = meta(rows, device, bs)
    prepare(folder, description, hann())
    new = 0
    for i, (path, coords) in enumerate(batches(folder, rows, bs)):
        x = extract(ct, coords)
        if not path.exists():
            pred = average(sigmoid(model.logits(x)))
            put(path, coords, x, pred)
            new += len(coords)
            if delay:
                time.sleep(delay)
        get(path, coords, x)
        if i % 32 == 0 or (i + 1) * bs >= len(rows):
            print(
                min(len(rows), (i + 1) * bs),
                "of",
                len(rows),
                "checked,",
                new,
                "new",
                flush=True,
            )
    return description


def merge(shape, valid, source, taper):
    """Blend once in parent row-major order. Never score unobserved positions."""
    weight = np.zeros(shape, dtype="f4")
    nums = np.zeros((2, *shape), dtype="f4")
    for coords, values in source:
        for (y, x), pair in zip(coords, values, strict=True):
            dst = np.s_[y : y + 128, x : x + 128]
            weight[dst] += taper
            nums[(slice(None), *dst)] += pair * taper
    check(not np.any(valid & (weight <= 0)), "Uncovered signal")
    np.divide(nums, weight, out=nums, where=valid)
    nums[:, ~valid] = np.nan
    return dict(zip(NAMES, nums, strict=True))


def blended(ct, valid, folder):
    rows = active(valid)
    desc = header(folder, rows)

    def verified():
        for path, coords in batches(folder, rows, desc["batch_size"]):
            yield coords, get(path, coords, extract(ct, coords))

    return merge(valid.shape, valid, verified(), weights(folder)), desc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument(
        "--scores",
        type=Path,
        required=True,
        help="New directory or matching previous run of this command",
    )
    p.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    p.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional pause of up to 60 seconds after each new batch",
    )
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Set INK_REFERENCE_CHECKPOINT or pass --checkpoint")
    infer(a.ct, a.scores, a.checkpoint, a.device, a.batch_size, a.delay)
