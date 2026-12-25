"""Exploratory overlap replay using only complete contexts from the 78 released fields."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import batched, product
from pathlib import Path

import numpy as np

from continuous_blend import merge

ROOT = Path(__file__).resolve().parent / "results" / "nine"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def windows(origins):
    """Address each 64-square quadrant by the unique 128-square parent owning it."""
    require(
        all(
            len(pair) == 2
            and all(
                isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
                for i in pair
            )
            for pair in origins
        )
        and len(origins) == len(set(map(tuple, origins))) > 0
        and all(
            int(a) % 128 == int(b) % 128 == 0 and min(a, b) >= 0 for a, b in origins
        ),
        "Use distinct field origins on the 128 lattice",
    )
    origins = [tuple(map(int, t)) for t in origins]
    quadrants = {
        (r + i, c + j): (k, i, j)
        for k, (r, c) in enumerate(origins)
        for i, j in product([0, 64], repeat=2)
    }
    out = {}
    for r, c in sorted(quadrants):
        keys = [(r + i, c + j) for i, j in product([0, 64], repeat=2)]
        if all(k in quadrants for k in keys):
            out[r, c] = [quadrants[k] for k in keys]
    return out


def assemble(ct, parts):
    block = np.empty_like(ct[0])
    for (i, j), (k, y, x) in zip(product([0, 64], repeat=2), parts, strict=True):
        block[..., i : i + 64, j : j + 64] = ct[k][..., y : y + 64, x : x + 64]
    return block


def predict(job):
    import torch

    from continuous_cpu import sigmoid
    from ink_reference import score

    torch.set_num_threads(1)
    coord, block, checkpoint = job
    seen = {}
    views = []
    for x in block:
        key = x.tobytes()
        if key not in seen:
            seen[key] = sigmoid(score(x, checkpoint=checkpoint, d4=False, batch_size=1))
        views.append(seen[key])
    return coord, np.stack(views)


def combine(origins, valid, values, taper):
    require(
        valid.dtype == bool
        and valid.ndim == 4
        and valid.shape[2:] == (128, 128)
        and len(origins) == len(valid)
        and valid.shape[1] > 0,
        "Invalid support tensor",
    )
    require(set(values) == set(windows(origins)), "Missing or unexpected contexts")
    require(
        all(
            v.shape == valid.shape[1:] and v.dtype == np.float32
            for v in values.values()
        ),
        "Incompatible context maps",
    )
    origins = [tuple(map(int, t)) for t in origins]
    out = np.empty(valid.shape, dtype="<f4")
    counts = np.empty((len(valid), 128, 128), "u1")
    for i, (r, c) in enumerate(origins):
        subset = sorted(
            (y, x) for y, x in values if abs(r - y) < 128 and abs(c - x) < 128
        )
        maps = np.stack([values[k] for k in subset])
        for j, gate in enumerate(valid[i]):
            combined = merge((r, c), gate, subset, maps[:, j], taper)
            require(np.array_equal(combined["count"] > 0, gate), "Coverage changed")
            if j == 0:
                require(gate.all(), "Missing reference")
                counts[i] = combined["count"]
            require(
                np.array_equal(combined["count"], gate * counts[i]),
                "Unexpected context count",
            )
            out[i, j] = np.where(gate, combined["score"], 0)
    return out, counts


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def run(checkpoint, out, workers):
    import torch

    from continuous_cpu import hann

    torch.set_num_threads(1)
    for name in ("predictions", "freeze"):
        for key, h in json.loads((ROOT / (name + ".json")).read_bytes()).items():
            require(
                sha256((ROOT.parents[1] / key).read_bytes()).hexdigest() == h,
                "Changed trial input",
            )
    data = json.loads((ROOT / "study.json").read_bytes())
    origins = [tuple(a["origin"]) for a in data["fields"]]
    roster = windows(origins)
    ct, valid = [], []
    for item in data["fields"]:
        with np.load(ROOT / item["file"], allow_pickle=False) as arr:
            ct.append(arr["ct"])
            valid.append(arr["valid"])
    with np.load(ROOT / "scores.npz", allow_pickle=False) as arr:
        initial = arr["scores"]
    values = dict(zip(origins, initial, strict=True))
    for k in origins:
        require(
            np.array_equal(assemble(ct, roster[k]), ct[origins.index(k)]),
            "Original tiling differs",
        )
    new = [k for k in roster if k not in values]
    tasks = ((k, assemble(ct, roster[k]), checkpoint) for k in new)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, pred) in enumerate(
            v for batch in batched(tasks, 12) for v in pool.map(predict, batch)
        ):
            require(np.isfinite(pred).all(), "Unexpected empty view")
            values[key] = pred
            if i % 10 == 0:
                print(i + 1, "of", len(new), flush=True)
    taper = hann()
    blended, counts = combine(origins, np.stack(valid), values, taper)
    report = {
        "scope": "Exploratory reuse of 64-stride Hann pooling after the primary study",
        "order": data["order"],
        "stride": 64,
        "taper": digest(taper),
        "scores": digest(blended),
        "count": digest(counts),
        "windows": [
            {"origin": list(k), "scores": digest(values[k]), "reused": k in origins}
            for k in roster
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "overlap.npz").open("xb") as f:
        np.savez_compressed(f, scores=blended, count=counts)
    with (out / "overlap.json").open("x") as f:
        print(json.dumps(report, sort_keys=True, indent=2), file=f)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=[1, 2], default=1)
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--replay", type=Path, required=True)
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Supply --checkpoint or INK_REFERENCE_CHECKPOINT")
    result = run(a.checkpoint, a.replay, a.workers)
    expected = ROOT / "overlap.json"
    if expected.exists():
        require(
            result == json.loads(expected.read_bytes()),
            "Overlapping predictions differ",
        )
        print("Verified every overlapping window and mosaic")
    else:
        print("Recorded", len(result["windows"]), "windows")
