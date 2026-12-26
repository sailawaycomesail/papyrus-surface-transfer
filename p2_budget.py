"""Post hoc comparison of one, two, four and eight passes on the coarse scan."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from eight_data import digest, pin, read, require, write
from nine_overlap import assemble, windows
from p2_cpu import ROOT, blend, field


def views(args):
    import torch

    from continuous_cpu import sigmoid
    from ink_reference import score

    torch.set_num_threads(1)
    key, x, weights = args
    require(x.shape == (21, 128, 128) and x[2:19].any(), "Empty context")
    logits = []
    for mirrored in (False, True):
        src = x[:, :, ::-1] if mirrored else x
        for turns in (0, 2, 1, 3):
            a = np.ascontiguousarray(np.rot90(src, turns, axes=(1, 2)))
            y = score(a, checkpoint=weights, d4=False, batch_size=1)
            back = np.rot90(y, -turns)
            logits.append(back[:, ::-1] if mirrored else back)
    l = np.stack(logits)
    p = sigmoid(l)
    pair = p[:2].mean(axis=0)
    results = np.stack([p[0], p[1], p[:4].mean(axis=0), p.mean(axis=0)])
    require(
        np.isfinite(results).all()
        and np.array_equal(pair, (p[0] + p[1]) * np.float32(0.5)),
        "Invalid scores",
    )
    return key, results.reshape(2, 2, 128, 128)


def predict(ct, out, checkpoint, workers):
    import torch

    from continuous_cpu import hann
    from ink_reference import WEIGHTS_SHA256

    torch.set_num_threads(1)
    require(pin(checkpoint) == WEIGHTS_SHA256, "Unknown model")
    proto = read(ROOT / "study.json")
    require(proto == read(ct / "study.json"), "Different study")
    pos = proto["order"].index("coarse")
    inputs = []
    masks = []
    origins = []
    for i, item in enumerate(proto["fields"]):
        x, v = field(ct, i, item)
        inputs.append(x[pos].copy())
        masks.append(v[pos].copy())
        origins.append(tuple(item["origin"]))
    roster = windows(origins)
    require(len(roster) == 842, "Missing contexts")
    scores = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo = (
            (key, assemble(inputs, parts), checkpoint) for key, parts in roster.items()
        )
        for batch in batched(todo, 12):
            for key, y in pool.map(views, batch):
                scores[key] = y
            print(len(scores), "of", len(roster), flush=True)
    both = np.repeat(np.stack(masks)[:, None], 2, axis=1)
    maps, count = blend(origins, both, scores, hann())
    with out.open("xb") as f:
        np.savez(
            f,
            base=maps["base"][:, 0],
            turn=maps["turn"][:, 0],
            four=maps["base"][:, 1],
            eight=maps["turn"][:, 1],
            valid=both[:, 0],
            count=count,
        )


def evaluate(outputs, scores, labels):
    from p2_eval import audit_scores, table, targets

    plan, arrays, valid, count = audit_scores(scores)
    pos = plan["order"].index("coarse")
    with np.load(outputs, allow_pickle=False) as f:
        side = {k: f[k] for k in ("four", "eight")}
        for k, original in (
            ("base", arrays["base"][:, pos]),
            ("turn", arrays["turn"][:, pos]),
            ("valid", valid[:, pos]),
            ("count", count),
        ):
            require(
                np.array_equal(f[k], original), "Changed two-pass inputs or predictions"
            )
    all_maps = {
        "base": arrays["base"][:, pos],
        "paired": arrays["paired"][:, pos],
        **side,
    }
    for a in side.values():
        require(
            a.dtype == np.float32
            and a.shape == count.shape
            and np.all((0 <= a) & (a <= 1))
            and not a[~valid[:, pos]].any(),
            "Invalid budget map",
        )
    y, m, _ = targets(labels, plan)
    eligible = m & valid[:, pos]
    ids = np.array([r["region"] for r in plan["fields"]])[:, None, None]
    r = {
        "passes": {"base": 1, "paired": 2, "four": 4, "eight": 8},
        "windows": 842,
        "sha256": {name: digest(a) for name, a in all_maps.items()},
        "pooled": table(y, all_maps, eligible),
        "regions": [table(y, all_maps, eligible & (ids == i)) for i in range(1, 5)],
    }
    primary = read(ROOT / "metrics.json")["primary"]
    for full, old in zip(
        [r["pooled"], *r["regions"]],
        [primary["pooled"], *primary["regions"]],
        strict=True,
    ):
        require(
            all(full[k] == old[k] for k in ("base", "paired", "n", "positives")),
            "Different baseline",
        )
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    a = subs.add_parser("predict")
    a.add_argument("--ct", type=Path, required=True)
    a.add_argument(
        "--checkpoint", type=Path, default=os.getenv("INK_REFERENCE_CHECKPOINT")
    )
    a.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    a.add_argument("--out", type=Path, required=True)
    b = subs.add_parser("evaluate")
    b.add_argument("--inputs", type=Path, required=True)
    b.add_argument("--scores", type=Path, required=True)
    b.add_argument("--label-cache", type=Path, required=True)
    b.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.mode == "predict":
        if args.out.exists() or not args.checkpoint:
            p.error("Supply a new output file and a checkpoint")
        predict(args.ct, args.out, args.checkpoint, args.workers)
    else:
        result = evaluate(args.inputs, args.scores, args.label_cache)
        if args.out:
            write(args.out, result)
        else:
            require(result == read(ROOT / "budget.json"), "Different cost comparison")
        print(result["pooled"])
