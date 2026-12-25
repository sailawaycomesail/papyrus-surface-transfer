"""Replay the geometric study and the separate, previously monitored ink check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from continuous_blend import region
from continuous_metrics import annotated, engineering, filtered
from continuous_region import ROOT, digest, maps, prepare, read, run_cpu
from ink_split import lock_or_compare

MONITORED = [
    {
        "id": "w016-left",
        "case": "w016",
        "origin_rc": [4864, 1792],
        "shape_rc": [512, 384],
    },
    {
        "id": "w016-right",
        "case": "w016",
        "origin_rc": [4864, 3584],
        "shape_rc": [640, 384],
    },
    {
        "id": "46527-known",
        "case": "46527",
        "origin_rc": [1536, 256],
        "shape_rc": [512, 640],
    },
]
DEMO = ("ct", "isolated", "blended", "spread", "support")


def inputs(row):
    return row["case"], row["origin_rc"], row["shape_rc"]


def render(row, folder, workers):
    check = "group" in row
    receipt = prepare(
        *inputs(row),
        folder,
        workers,
        shift=check,
        context=row.get("context_rc"),
        allowed=row.get("chunks_zyx"),
    )
    if check and (
        [list(c) for c in receipt["chunks_zyx"]] != row["chunks_zyx"]
        or receipt["valid_context"] != int(np.prod(row["context_rc"][2:]))
    ):
        raise ValueError("Region changed after selection")
    lock_or_compare(folder / "inputs.json", receipt)
    return receipt


def combine(row, folder):
    check = "group" in row
    data = maps(*inputs(row), folder, shift=check)
    if not check:
        # Reuse the identical unaugmented predictions for the flat-weight comparator.
        from continuous_blend import merge
        from continuous_region import schedules, union

        roster = schedules(*inputs(row))
        lookup = {rc: j for j, rc in enumerate(union(roster))}
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            seq = roster["blended"]
            data["uniform"] = merge(
                row["origin_rc"],
                data["geometry"],
                seq,
                z["probabilities"][[lookup[p] for p in seq]],
                np.ones((128, 128), "f4"),
            )["score"]
    data["blur"] = filtered(data["isolated"])
    with (folder / "maps.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    receipt = {
        "id": row["id"],
        "inputs": read(folder / "inputs.json"),
        "outputs": {k: digest(a) for k, a in data.items()},
    }
    if check:
        receipt["engineering"] = engineering(data, row["origin_rc"])
        with (folder / "display.npz").open("xb") as f:
            np.savez_compressed(f, **{k: data[k] for k in DEMO})
    lock_or_compare(folder / "report.json", receipt)
    return receipt


def known(case, base, labels):
    panel = "cross" if case == "w016" else "replica"
    locations = read(ROOT.parent / panel / "origins.json")
    with np.load(labels, allow_pickle=False) as z:
        y = z["truth"]
        if (
            z["origin_rc"].tolist() != locations
            or digest(y)
            != read(ROOT.parent / panel / "counts.json")["array_sha256"]["truth"]
        ):
            raise ValueError("Wrong annotation case or data")
    keys = ["isolated", "blended", "uniform", "blur"]
    values = {}
    for row in MONITORED:
        if row["case"] != case:
            continue
        folder = base / row["id"]
        top = row["origin_rc"]
        with np.load(folder / "maps.npz", allow_pickle=False) as z:
            data = {k: z[k] for k in keys}
        for i, p in enumerate(locations):
            if not all(
                0 <= v - o <= n - 128
                for v, o, n in zip(p, top, row["shape_rc"], strict=True)
            ):
                continue
            if i in values:
                raise ValueError("Duplicate validation tile")
            sl = region(top, p, (128, 128))
            values[i] = {k: data[k][sl] for k in keys}
    pred = {k: np.stack([values[i][k] for i in range(len(locations))]) for k in keys}
    return annotated(y, pred)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--id", help="Process one case region by id")
    p.add_argument(
        "--step", choices=["render", "predict", "combine", "full"], default="full"
    )
    p.add_argument("--workers", type=int, choices=[1, 2, 3, 4], default=2)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--python", type=Path)
    p.add_argument("--labels", nargs=2, metavar=("W016_NPZ", "46527_NPZ"), type=Path)
    a = p.parse_args()
    if a.labels:
        results = {
            c: known(c, a.base, label)
            for c, label in zip(("w016", "46527"), a.labels, strict=True)
        }
        lock_or_compare(a.base / "known.json", results)
        print(json.dumps(results, allow_nan=False))
        return
    rows = read(ROOT / "plan.json")["rows"] + MONITORED
    if a.id is not None:
        rows = [r for r in rows if r["id"] == a.id]
        if not rows:
            p.error("Unknown region")
    if a.step in ("full", "predict") and not a.checkpoint:
        p.error("Prediction needs --checkpoint")
    for row in rows:
        folder = a.base / row["id"]
        print(row["id"], flush=True)
        if a.step in ("full", "render"):
            print("CT", render(row, folder, a.workers)["windows"], flush=True)
        if a.step in ("full", "predict"):
            run_cpu(folder, a.checkpoint, a.python)
        if a.step in ("full", "combine"):
            receipt = combine(row, folder)
            print("completed", receipt["id"], flush=True)


if __name__ == "__main__":
    main()
