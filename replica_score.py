"""Apply the same single public ink detector and compare six registered views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cross_predict import VIEWS, sha

ROOT = Path(__file__).resolve().parent / "results" / "replica"


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def load(path, pins):
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    if pins is not None and {m: sha(a) for m, a in data.items()} != pins:
        raise ValueError("Changed arrays")
    return data


def predict(checkpoint, destination, inputs):
    import torch

    from ink_reference import score

    torch.set_num_threads(1)
    data = load(inputs, read("validation")["arrays"])
    result = {"origin_rc": data["origin_rc"]}
    for m in VIEWS:
        result[m] = score(data[m], checkpoint=checkpoint, d4=True, batch_size=1)
        print(m, len(result[m]), "tiles", flush=True)
    with destination.open("xb") as f:
        np.savez_compressed(f, **result)
    if (ROOT / "scores.npz").exists() and (ROOT / "scores.json").exists():
        original = load(ROOT / "scores.npz", read("scores"))
        diff = 0.0
        for m in VIEWS:
            np.testing.assert_allclose(
                result[m], original[m], rtol=0, atol=1e-4, equal_nan=True
            )
            diff = max(diff, float(np.nanmax(np.abs(result[m] - original[m]))))
        print("Maximum absolute logit difference", diff)


def groups(labels, support):
    y = labels["truth"]
    strict = labels["strict_truth"]
    if (
        y.shape != support.shape
        or strict.shape != y.shape
        or np.any((y >= 0) & ~support)
        or np.any((strict >= 0) & (strict != y))
        or np.sum(y >= 0) != 161051
        or np.sum(strict >= 0) != 77225
    ):
        raise ValueError("Missing validation coverage or wrong mask")
    complete = support.all((1, 2))[:, None, None]
    return {
        "all": y,
        "distant": strict,
        "complete": np.where(complete, y, -1),
        "edge": np.where(complete, -1, y),
        "complete_distant": np.where(complete, strict, -1),
    }


def panel(y, scores):
    from cross_benchmark import metrics
    from cross_sensitivity import compare, pooled, sensitivity

    cases = {}
    for shift in [0, 64]:
        table = {}
        for m in VIEWS:
            z = np.roll(scores[m], (shift, shift), axis=(1, 2))
            record = metrics(y, z)
            if not record["n_missing"]:
                compare(pooled(y, z), record)
            table[m] = record
        cases["shifted" if shift else "original"] = table
    base = cases["original"]
    if all(t["ap"] is not None for t in base.values()):
        cases["sensitivity"] = sensitivity(y, scores, base)
    return cases


def evaluate(labels_path):
    from ink_split import lock_or_compare

    scores = load(ROOT / "scores.npz", read("scores"))
    data = load(ROOT / "validation.npz", read("validation")["arrays"])
    labels = load(labels_path, read("counts")["array_sha256"])
    if not all(
        d["origin_rc"].tolist() == read("origins") for d in [scores, data, labels]
    ):
        raise ValueError("Tile ordering differs")
    results = {k: panel(y, scores) for k, y in groups(labels, data["support"]).items()}
    for k, r in results.items():
        first = r["original"]["previous"]
        print(k, first["n_supervised"], first["n_positive"], first["two_class_tiles"])
        for m, vals in r["original"].items():
            print(
                m,
                *[
                    round(x, 5) if x is not None else None
                    for x in [
                        vals["ap"],
                        vals["auroc"],
                        vals["within_tile_auroc"],
                        r["shifted"][m]["ap"],
                    ]
                ],
            )
    lock_or_compare(ROOT / "metrics.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("predict")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--inputs", type=Path, default=ROOT / "validation.npz")
    e = sub.add_parser("evaluate")
    e.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.action == "predict":
        if args.destination.exists():
            parser.error("Use a new output archive")
        predict(args.checkpoint, args.destination, args.inputs)
    else:
        evaluate(args.labels)
