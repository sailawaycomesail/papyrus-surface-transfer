"""Post hoc mark counts for shortlists of positions, plus local extremes."""

import argparse
from pathlib import Path

import numpy as np
from eight_data import read, require, write
from w029_eval import load, targets
from w029_support import ROOT


def shortlist(labels, scores, percent):
    """Floor the review budget and break ties by the original field raster order."""
    require(
        labels.dtype == bool
        and labels.ndim == 1
        and labels.shape == scores.shape
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and 0 < percent < 100,
        "Bad shortlist input",
    )
    n = len(labels) * percent // 100
    require(n > 0, "Empty shortlist")
    order = np.argsort(-scores, kind="stable")
    threshold = scores[order[n - 1]]
    above = scores > threshold
    tied = scores == threshold
    actual = int(labels[order[:n]].sum())
    definite = int(labels[above].sum())
    slots = n - int(above.sum())
    low = definite + max(0, slots - int((tied & ~labels).sum()))
    high = definite + min(slots, int((tied & labels).sum()))
    require(low <= actual <= high, "Tie count disagreement")
    return {"positions": n, "marked": actual, "min_if_tied": low, "max_if_tied": high}


def local(metrics):
    out = {}
    for name in ("weave", "diagonal", "full"):
        rows = []
        for r in metrics["fields"]:
            if r["status"] == "ok":
                rows.append(
                    {k: r[k] for k in ("origin", "positives", "n")}
                    | {
                        "delta": r[name]["ap"] - r["mirror"]["ap"],
                        "score": r[name]["ap"],
                        "mirror": r["mirror"]["ap"],
                    }
                )
        out[name] = {
            "mixed": len(rows),
            "wins": sum(r["delta"] > 0 for r in rows),
            "losses": sum(r["delta"] < 0 for r in rows),
            "best": max(rows, key=lambda r: r["delta"]),
            "worst": min(rows, key=lambda r: r["delta"]),
        }
    return out


def summarize(folder, cache):
    origins, v, maps, _ = load(folder)
    y, keep, _, _ = targets(cache, origins, v)
    metrics = read(ROOT / "metrics.json")
    require(int(y[keep].sum()) == metrics["pooled"]["positives"], "Different marks")
    return {
        "selection": "After seeing the pooled results. Positions ordered by score within each method. Ties follow field, then row and column order.",
        "budgets": {
            str(q): {k: shortlist(y[keep], x[keep], q) for k, x in maps.items()}
            for q in (5, 10, 25)
        },
        "fields": local(metrics),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    data = summarize(a.predictions, a.labels)
    if a.out:
        write(a.out, data)
    else:
        require(data == read(ROOT / "review.json"), "Different review results")
    print(data["fields"]["weave"])
