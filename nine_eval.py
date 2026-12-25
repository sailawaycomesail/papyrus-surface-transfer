"""Evaluate frozen PHerc0009B probability maps at the released validation addresses."""

import argparse
from pathlib import Path

import numpy as np

from nine_classes import classes
from nine_labels import masks
from nine_metrics import METHODS, _influence, _row, ablation, evaluate
from nine_plan import roster, tiles
from nine_render import NAMES, ORDER, ROOT, digest, require
from nine_study import check, pinned, read, verify


def blocks(scores, labels, keep, origins):
    """Group entire fields before deleting each occupied 512-pixel square."""
    rc = np.asarray(origins) // 512 * 512
    ids = np.lexsort((rc[:, 1], rc[:, 0]))
    points, counts = np.unique(rc[ids], axis=0, return_counts=True)
    groups = []
    for pt, n in zip(points, counts, strict=True):
        chosen = (rc == pt).all(axis=1)
        groups.append(
            {
                "origin_rc": pt.tolist(),
                "n_fields": int(n),
                **_row(scores, labels, keep & chosen[:, None, None]),
            }
        )
    ranks = _influence(
        {k: v[ids] for k, v in scores.items()}, labels[ids], keep[ids], groups
    )
    return {"blocks": groups, "leave_one_block_out": ranks}


def arrays(directory, fetch):
    check("predictions.json")
    valid = verify()
    study = read(ROOT / "study.json")
    origins = [r["origin"] for r in study["fields"]]
    v, s = masks(directory, fetch)
    require(roster(v, s) == origins, "Roster differs from masks")
    mask = tiles(v, origins)
    for row, m in zip(read(ROOT / "plan.json")["fields"], mask, strict=True):
        require(digest(m) == row["mask"], "Validation support differs")
    info = read(ROOT / "scores.json")
    require(
        info["study"] == pinned(ROOT / "study.json")
        and info["order"] == list(ORDER)
        and METHODS == NAMES,
        "Mismatched score receipt",
    )
    with np.load(ROOT / "scores.npz", allow_pickle=False) as data:
        probs = data["scores"]
    require(
        probs.shape == valid.shape
        and probs.dtype == "<f4"
        and digest(probs) == info["scores"],
        "Wrong predictions",
    )
    selected = {k: probs[:, i] for i, k in enumerate(NAMES)}
    gates = {k: valid[:, i] & np.isfinite(selected[k]) for i, k in enumerate(NAMES)}
    # The class reader runs only after the study, support and prediction checks.
    y = tiles(classes(directory, fetch), origins)
    return probs[:, -1], selected, gates, y, mask, origins


def run(directory, fetch=False):
    raw, scores, gates, y, mask, origins = arrays(directory, fetch)
    main = evaluate(scores, gates, y, mask, origins)
    extra = ablation(raw, scores, gates, y, mask, origins)
    regions = blocks(
        scores, y, mask & np.logical_and.reduce(list(gates.values())), origins
    )
    risk = np.array(
        [
            r["validation_omitted"]["native"] > 0
            for r in read(ROOT / "plan.json")["fields"]
        ]
    )
    regions["strata"] = {}
    for name, subset in (("native_excludes", risk), ("native_complete", ~risk)):
        chosen = mask & subset[:, None, None]
        regions["strata"][name] = {
            "n_fields": int(subset.sum()),
            "common": _row(
                scores, y, chosen & np.logical_and.reduce(list(gates.values()))
            ),
            "guard_accepted": _row(
                {"guard": scores["guard"], "raw": raw},
                y,
                chosen & gates["guard"] & np.isfinite(raw),
            ),
        }
    return {"metrics": main, "ablation": extra, "blocks": regions}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    for name, data in run(a.cache, a.fetch).items():
        require(data == read(ROOT / (name + ".json")), "Changed result " + name)
        print("Verified", name)
