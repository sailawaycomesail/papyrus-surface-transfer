"""Recheck frozen w016 label metrics and describe tile influence using only NumPy.

Post hoc, descriptive comparisons. No detector, image inputs, CT data or network.
Requires the locally reconstructed private label NPZ and the public cross results.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "cross"
VIEWS = ("pooled", "previous", "unchanged", "axial", "affine", "smooth")
RIVALS = ("unchanged", "axial")
EPS = 1e-12


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unpack(path, pins, keys):
    with np.load(path, allow_pickle=False) as z:
        check(sorted(z.files) == sorted(keys), "Unexpected array list")
        arrays = dict(z)
    actual = {
        k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
        for k, v in arrays.items()
    }
    check(actual == pins, "Array SHA-256 mismatch")
    return arrays


def ranks(y, score):
    """At each positive, count all equal-or-higher scores and all negative ties."""
    pos = np.sort(score[y == 1])
    neg = np.sort(score[y == 0])
    p, n = len(pos), len(neg)
    check(
        np.isfinite(pos).all() and np.isfinite(neg).all(),
        "Missing supervised prediction",
    )
    result = {
        "n_pixels": y.size,
        "n_positive": p,
        "n_negative": n,
        "n_supervised": p + n,
        "n_ignored": y.size - p - n,
        "n_missing": 0,
        "n_scored": p + n,
        "prevalence": p / (p + n) if p + n else None,
        "status": "ok" if p * n else "single_class" if p + n else "no_supervision",
        "ap": None,
        "auroc": None,
        "distinct_scores": None,
        "cross_class_tie_fraction": None,
    }
    if p * n:
        tp = p - np.searchsorted(pos, pos, side="left")
        below = np.searchsorted(neg, pos, side="left")
        equal = np.searchsorted(neg, pos, side="right") - below
        # Every positive in a tie receives the same precision at the end of the tie.
        result.update(
            ap=float(np.mean(tp / (tp + n - below))),
            auroc=int((2 * below + equal).sum()) / (2 * p * n),
            cross_class_tie_fraction=int(equal.sum()) / (p * n),
            distinct_scores=int(np.unique(np.concatenate([pos, neg])).size),
        )
    return result


def pooled(y, score):
    row = ranks(y, score)
    tiles = [ranks(a, b) for a, b in zip(y, score, strict=True)]
    auc = [t["auroc"] for t in tiles if t["auroc"] is not None]
    row.update(
        tiles=tiles,
        two_class_tiles=len(auc),
        within_tile_auroc=float(np.mean(auc)) if auc else None,
    )
    return row


def compare(result, reference, path="metrics"):
    if isinstance(result, dict):
        check(result.keys() == reference.keys(), f"Different fields in {path}")
        return max(compare(v, reference[k], f"{path}.{k}") for k, v in result.items())
    if isinstance(result, list):
        check(len(result) == len(reference), f"Different lengths in {path}")
        return max(
            compare(v, reference[i], f"{path}[{i}]") for i, v in enumerate(result)
        )
    if isinstance(result, float):
        check(
            isinstance(reference, (int, float)) and abs(result - reference) <= EPS,
            f"Metric mismatch in {path}",
        )
        return abs(result - reference)
    check(result == reference, f"Different value in {path}")
    return 0.0


def rounded(x):
    return round(float(x), 10)


def sign_summary(values):
    a = np.array([v for v in values if v is not None])
    return {
        "count": len(a),
        "undefined": len(values) - len(a),
        "higher": int(np.sum(a > EPS)),
        "lower": int(np.sum(a < -EPS)),
        "tied": int(np.sum(np.abs(a) <= EPS)),
        "min_median_max": list(map(rounded, np.percentile(a, [0, 50, 100])))
        if len(a)
        else None,
    }


def sensitivity(y, scores, original):
    """Re-pool retained labels after omitting one nonempty tile, including single-class tiles."""
    present = np.flatnonzero((y >= 0).any((1, 2)))
    excluded = []
    for i in present:
        keep = present[present != i]
        excluded.append(
            {k: ranks(y[keep], scores[k][keep])["ap"] for k in ("smooth", *RIVALS)}
        )
    report = {}
    for key in RIVALS:
        a, b = original["smooth"], original[key]
        paired = [
            x["ap"] - z["ap"]
            for x, z in zip(a["tiles"], b["tiles"], strict=True)
            if x["ap"] is not None and z["ap"] is not None
        ]
        dropped = [
            None if r["smooth"] is None or r[key] is None else r["smooth"] - r[key]
            for r in excluded
        ]
        report[key] = {
            "pooled_ap_delta": rounded(a["ap"] - b["ap"]),
            "two_class_tile_ap_delta": sign_summary(paired),
            "omit_one_nonempty_tile_pooled_ap_delta": sign_summary(dropped),
        }
    return report


def audit(labels, root=ROOT):
    labels, root = Path(labels), Path(root)
    masks = unpack(
        labels, read(root / "mask-hashes.json"), ["truth", "strict_truth", "origin_rc"]
    )
    scores = unpack(
        root / "scores.npz", read(root / "scores.json"), [*VIEWS, "origin_rc"]
    )
    published = read(root / "results.json")
    plan = read(root / "plan.json")
    rc = masks["origin_rc"]
    check(
        rc.dtype == np.int32
        and rc.shape == (23, 2)
        and np.array_equal(rc, scores["origin_rc"])
        and rc.tolist()
        == [r["origin_rc"] for r in plan]
        == [r["origin_rc"] for r in published["sites"]],
        "Different tile roster",
    )
    y, strict = masks["truth"], masks["strict_truth"]
    for a in (y, strict):
        check(
            a.shape == (23, 128, 128)
            and a.dtype == np.int8
            and np.isin(a, [-1, 0, 1]).all(),
            "Invalid labels",
        )
    check(np.all((strict == -1) | (strict == y)), "Invalid distance subset")
    for m in VIEWS:
        a = scores[m]
        check(
            a.shape == y.shape and a.dtype == np.float32 and np.isfinite(a).all(),
            "Expected complete finite logits",
        )
    fresh = np.array([not r["prior_chunks"] and r["prior_boxes"] == 0 for r in plan])
    check(
        fresh.tolist()
        == [r["fresh"] for r in plan]
        == [r["fresh"] for r in published["sites"]],
        "Different pre-run exclusions",
    )
    left = rc[:, 1] + 127 < 3000
    right = rc[:, 1] >= 3000
    check(np.all(left ^ right), "A tile straddles the two neighborhoods")
    groups = {
        "all": y,
        "distant": strict,
        "fresh": np.where(fresh[:, None, None], y, -1),
        "fresh_distant": np.where(fresh[:, None, None], strict, -1),
        "left": np.where(left[:, None, None], y, -1),
        "right": np.where(right[:, None, None], y, -1),
    }
    # Flipping the most significant bit of a 7-bit coordinate shifts it by half a tile.
    ix = np.arange(128) ^ 64
    shifted = {m: scores[m][:, ix, :][:, :, ix] for m in VIEWS}
    computed = {}
    for name, truth in groups.items():
        computed[name] = {
            kind: {m: pooled(truth, s[m]) for m in VIEWS}
            for kind, s in [("original", scores), ("shifted", shifted)]
        }
    worst = compare(computed, published["metrics"])
    n = len(groups) * len(VIEWS) * 2
    effects = {
        name: sensitivity(truth, scores, computed[name]["original"])
        for name, truth in groups.items()
    }
    neighborhoods = {
        f"omit_{omit}": {k: effects[keep][k]["pooled_ap_delta"] for k in RIVALS}
        for omit, keep in [("left", "right"), ("right", "left")]
    }
    return {
        "scope": "Post hoc paired AP differences, smooth minus the named comparator. No independence assumption or inferential tests.",
        "checked": {
            "pooled_records": n,
            "tile_records": n * len(rc),
            "absolute_tolerance": EPS,
            "max_abs_error_below_1e_14": bool(worst < 1e-14),
        },
        "omit_one_neighborhood": neighborhoods,
        "by_group": effects,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Directory containing scores.npz and results.json",
    )
    p.add_argument(
        "--check",
        type=Path,
        help="Compare the aggregate receipt with an existing JSON file",
    )
    args = p.parse_args()
    try:
        out = audit(args.labels, args.root)
        if args.check:
            check(read(args.check) == out, "Different sensitivity report")
        print(json.dumps(out, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
