"""Paired texture and label agreement on the fixed w016 online-validation sites."""

import argparse
from pathlib import Path

import numpy as np

from cross_predict import ROOT, VIEWS, load, sha, validate
from cross_survey import correlation, summarize
from ink_metrics import binary_metrics
from ink_split import lock_or_compare, read


def metrics(y, s):
    pooled = binary_metrics(y, s)
    tile = [binary_metrics(a, b) for a, b in zip(y, s, strict=True)]
    auc = [r["auroc"] for r in tile if r["status"] == "ok"]
    pooled["two_class_tiles"] = sum(
        r["n_positive"] > 0 and r["n_negative"] > 0 for r in tile
    )
    pooled["within_tile_auroc"] = (
        float(np.mean(auc)) if auc and not pooled["n_missing"] else None
    )
    pooled["tiles"] = tile
    return pooled


def subsets(masks, rows):
    y = masks["truth"]
    tight = masks["strict_truth"]
    if masks["origin_rc"].tolist() != [row["origin_rc"] for row in rows]:
        raise ValueError("The annotation order changed")
    if any(
        a.shape != (len(rows), 128, 128)
        or a.dtype != np.int8
        or not np.isin(a, [-1, 0, 1]).all()
        for a in [y, tight]
    ):
        raise ValueError("Bad annotation codes or shape")
    if (tight[tight >= 0] != y[tight >= 0]).any():
        raise ValueError("The conservative mask changed class values")
    fresh = np.array([r["fresh"] for r in rows])[:, None, None]
    left = masks["origin_rc"][:, 1, None, None] < 3000
    return {
        "all": y,
        "distant": tight,
        "fresh": np.where(fresh, y, -1),
        "fresh_distant": np.where(fresh, tight, -1),
        "left": np.where(left, y, -1),
        "right": np.where(~left, y, -1),
    }


def evaluate(stacks, scores, masks, rows):
    groups = subsets(masks, rows)
    report = {}
    for name, y in groups.items():
        report[name] = {
            "original": {m: metrics(y, scores[m]) for m in VIEWS},
            "shifted": {
                m: metrics(y, np.roll(scores[m], (64, 64), axis=(1, 2))) for m in VIEWS
            },
        }
    sites = []
    for i, row in enumerate(rows):
        site = {"origin_rc": row["origin_rc"], "fresh": row["fresh"]}
        for method, source in [("ncc", stacks), ("logits", scores)]:
            site[method] = {}
            for ref in ["pooled", "previous"]:
                site[method][ref] = {
                    m: correlation(source[ref][i], source[m][i])
                    if np.isfinite(source[ref][i]).all()
                    and np.isfinite(source[m][i]).all()
                    else None
                    for m in VIEWS
                }
        sites.append(site)
    return {
        "metrics": report,
        "sites": sites,
        "ct": summarize(sites),
        "fresh_ct": summarize([r for r in sites if r["fresh"]]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "labels",
        type=Path,
        help="Original masked crops reconstructed by cross_labels.py",
    )
    args = p.parse_args()
    stacks = load(ROOT / "stacks.npz")
    validate(stacks, read(ROOT / "stacks.json")["arrays"])
    scores = load(ROOT / "scores.npz")
    validate(scores, read(ROOT / "scores.json"), True)
    with np.load(args.labels, allow_pickle=False) as z:
        masks = dict(z)
    if {k: sha(a) for k, a in masks.items()} != read(ROOT / "mask-hashes.json"):
        raise ValueError("Rebuild the masks from their original pins")
    report = evaluate(stacks, scores, masks, read(ROOT / "plan.json"))
    lock_or_compare(ROOT / "results.json", report)
    for group, values in report["metrics"].items():
        print(group, values["original"]["previous"]["n_supervised"])
        for m, row in values["original"].items():
            print(
                m,
                *[
                    round(row[k], 5) if row[k] is not None else None
                    for k in ("ap", "auroc", "within_tile_auroc")
                ],
                "shifted AP",
                values["shifted"][m]["ap"],
            )
    print("CT", report["ct"])


if __name__ == "__main__":
    main()
