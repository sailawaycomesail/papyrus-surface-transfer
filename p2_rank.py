"""Offline independent check of PHerc0500P2 rank metrics on frozen outputs.

Input validation and alignment use p2_eval. All rankings, support counts,
context coverage, region assignments and change decisions are recomputed here.
"""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.ndimage import label

VIEWS = ("fine", "mid", "coarse", "point")
VARIANTS = ("isolated", "base", "turn", "paired")
TOLERANCE = 2e-14


def require(condition, what):
    if not condition:
        raise ValueError(what)


def rank(y, scores):
    """Non-interpolated AP and Mann–Whitney AUC, sorted separately by class.

    Each distinct positive score contributes once. Its precision includes
    the entire tied block. Lower and upper negative insertion offsets give
    the positive block's average rank, including half credit for each tie.
    """
    require(
        y.dtype == bool
        and y.ndim == 1
        and y.shape == scores.shape
        and scores.dtype == np.float32
        and np.isfinite(scores).all(),
        "Expected finite float32 scores with aligned Boolean targets",
    )
    p = int(np.count_nonzero(y))
    n = len(y) - p
    if not p or not n:
        return {"ap": None, "auroc": None}
    pos = np.sort(scores[y])
    neg = np.sort(scores[~y])
    starts = np.r_[0, np.flatnonzero(pos[1:] > pos[:-1]) + 1]
    at = pos[starts]
    size = np.diff(starts, append=p)
    low = np.searchsorted(neg, at, side="left")
    high = np.searchsorted(neg, at, side="right")
    tp = p - starts
    ap = math.fsum(size * (tp / (tp + n - low))) / p
    # Twice the one-based mean rank of each positive block in the merged list.
    # At this canvas size the complete sum fits easily in signed int64.
    twice_rank = 2 * starts + size + 1 + low + high
    u2 = int(np.dot(size, twice_rank)) - p * (p + 1)
    return {"ap": ap, "auroc": u2 / (2 * p * n)}


def layout(plan, mask, counts):
    """Relabel the stitched support and count complete half-stride windows."""
    rows = plan["fields"]
    side = mask.shape[-1]
    require(
        mask.shape == (len(rows), side, side) and side > 0 and side % 2 == 0,
        "Expected square fields with even side length",
    )
    origins = [tuple(r["origin"]) for r in rows]
    require(
        len(origins) == len(set(origins)) > 0
        and all(
            len(pt) == 2
            and all(
                type(x) is int and 0 <= x <= 6190 - side and x % side == 0 for x in pt
            )
            for pt in origins
        ),
        "Bad or duplicate field origin",
    )
    shape = tuple(max(a) + side for a in zip(*origins, strict=True))
    canvas = np.zeros(shape, bool)
    half = side // 2
    used = np.zeros(tuple(n // half for n in shape), bool)
    for (r, c), field, row in zip(origins, mask, rows, strict=True):
        require(
            0 < row["n"] == int(field.sum())
            and row["mask"] == sha256(field.tobytes()).hexdigest(),
            "Field mask changed",
        )
        canvas[r : r + side, c : c + side] = field
        used[r // half : r // half + 2, c // half : c // half + 2] = True
    regions, n = label(canvas)
    require(n == 4, "Expected four connected regions")
    complete = used[:-1, :-1] & used[1:, :-1] & used[:-1, 1:] & used[1:, 1:]
    require(int(complete.sum()) == plan["windows"], "Window total changed")
    coverage = np.zeros_like(used, dtype=np.uint8)
    for i, j in np.ndindex(2, 2):
        coverage[i : i + complete.shape[0], j : j + complete.shape[1]] += complete
    for k, (r, c) in enumerate(origins):
        region = regions[r : r + side, c : c + side][mask[k]]
        require(np.all(region == rows[k]["region"]), "Wrong field region")
        blocks = coverage[r // half : r // half + 2, c // half : c // half + 2]
        require(
            np.array_equal(counts[k], blocks.repeat(half, 0).repeat(half, 1)),
            "Per-pixel context counts differ",
        )


def changes(result):
    """Classify increases, decreases and exact ties only on mixed populations."""
    out = {}
    for metric in ("ap", "auroc"):
        left, right = (result[k][metric] for k in ("base", "paired"))
        out[metric] = None if left is None else right - left
    return out


def decision(delta):
    return (
        None
        if delta is None
        else ("up" if delta > 0 else "down" if delta < 0 else "same")
    )


def within(fields):
    out = {}
    for metric in ("ap", "auroc"):
        d = [x[metric] for x in fields if x[metric] is not None]
        out[metric] = {
            "up": sum(v > 0 for v in d),
            "down": sum(v < 0 for v in d),
            "same": d.count(0),
            "mixed": len(d),
            "mean_change": math.fsum(d) / len(d) if d else None,
        }
    return out


def audit(plan, maps, valid, count, y, mask, metrics):
    """Check supplied in-memory arrays and the full primary and common reports."""
    require(
        tuple(plan["order"]) == VIEWS and set(maps) == set(VARIANTS),
        "Unexpected view or variant",
    )
    require(
        y.ndim == 3
        and y.shape == mask.shape == count.shape
        and y.dtype == mask.dtype == valid.dtype == bool
        and count.dtype == np.uint8
        and valid.shape == (len(y), 4, *mask.shape[1:]),
        "Misaligned fields",
    )
    layout(plan, mask, count)
    for a in maps.values():
        require(
            a.dtype == np.float32
            and a.shape == valid.shape
            and ((a >= 0) & (a <= 1)).all()
            and not a[~valid].any(),
            "Bad score map",
        )
    for b, t, a in zip(maps["base"], maps["turn"], maps["paired"], strict=True):
        require(np.array_equal((b + t) / np.float32(2), a), "Incorrect score pairing")

    rows = plan["fields"]
    region = np.array([x["region"] for x in rows])
    common = mask.copy()
    coverage = {}
    for j, name in enumerate(VIEWS):
        kept = mask & valid[:, j]
        common &= kept
        coverage[name] = {
            "kept": int(kept.sum()),
            "omitted": int(mask.sum() - kept.sum()),
            "marks": int(np.count_nonzero(y & kept)),
        }
    population = {
        "eligible": int(np.count_nonzero(mask)),
        "positive": int(np.count_nonzero(y & mask)),
        "shared": int(common.sum()),
        "shared_positive": int(np.count_nonzero(y & common)),
        "contexts": np.bincount(count[mask], minlength=5)[1:].tolist(),
        "coverage": coverage,
    }
    require(
        all(metrics[k] == v for k, v in population.items()),
        "Different eligibility or coverage",
    )
    require(set(metrics["common"]) == set(VIEWS), "Common panel set changed")
    receipt = {
        "approach": "Positive score thresholds and ascending midranks",
        "absolute_tolerance": TOLERANCE,
        "population": population,
        "tables": 0,
        "mixed_tables": 0,
        "numeric_ranks": 0,
        "null_ranks": 0,
        "max_abs_rank_error": 0.0,
        "panels": {},
    }

    def compare(actual, expected, path):
        if actual is None:
            require(expected is None, "Undefined value changed at " + path)
        else:
            require(
                type(expected) in (float, int)
                and math.isfinite(expected)
                and abs(actual - expected) <= TOLERANCE,
                "Metric changed at " + path,
            )

    def verify_panel(key, gate, j, reference):
        # Flatten the eligible field sequence exactly once. Running offsets give
        # independent slices for each field, even when a field lost all support.
        target = y[gate]
        scores = {k: v[:, j][gate] for k, v in maps.items()}
        sizes = np.count_nonzero(gate, axis=(1, 2))
        bounds = np.cumsum(np.r_[0, sizes])
        tags = np.repeat(region, sizes)

        def check(where, idx, expected):
            actual = target[idx]
            path = key + "/" + where
            require(
                (len(actual), int(actual.sum()))
                == (expected["n"], expected["positives"]),
                "Count changed at " + path,
            )
            ranked = {k: rank(actual, scores[k][idx]) for k in VARIANTS}
            receipt["tables"] += 1
            receipt["mixed_tables"] += int(ranked["base"]["ap"] is not None)
            for k, row in ranked.items():
                for metric, x in row.items():
                    original = expected[k][metric]
                    compare(x, original, path + "/" + k + "/" + metric)
                    if x is None:
                        receipt["null_ranks"] += 1
                    else:
                        receipt["numeric_ranks"] += 1
                        receipt["max_abs_rank_error"] = max(
                            receipt["max_abs_rank_error"], abs(x - original)
                        )
            delta = changes(ranked)
            for metric, v in changes(expected).items():
                require(
                    decision(v) == decision(delta[metric]),
                    "Changed direction at " + path,
                )
            return delta

        pooled = check("pooled", slice(None), reference["pooled"])
        omit = []
        for name in ("regions", "omitting"):
            require(len(reference[name]) == 4, "Incorrect region count")
            for i, reference_row in enumerate(reference[name], 1):
                pick = tags == i if name == "regions" else tags != i
                d = check(f"{name}/{i}", pick, reference_row)
                if name == "omitting":
                    omit.append(decision(d["ap"]))
        deltas = []
        for i, (row, record) in enumerate(zip(rows, reference["fields"], strict=True)):
            require(
                row["origin"] == record["origin"] and row["region"] == record["region"],
                "Field identity changed",
            )
            deltas.append(check(f"fields/{i}", slice(bounds[i], bounds[i + 1]), record))
        stats = within(deltas)
        for metric, report in stats.items():
            expected = reference["within"][metric]
            for k in ("up", "down", "same", "mixed"):
                require(report[k] == expected[k], "Incorrect decision count at " + key)
            compare(
                report["mean_change"], expected["mean_change"], key + "/mean_" + metric
            )
        return {
            "fields": len(rows),
            "empty": int(np.count_nonzero(sizes == 0)),
            "single_class": int(np.count_nonzero(sizes)) - stats["ap"]["mixed"],
            "pooled_paired_minus_base": pooled,
            "omitting_ap_direction": omit,
            "within": stats,
        }

    j = VIEWS.index("coarse")
    receipt["panels"]["primary"] = verify_panel(
        "primary", mask & valid[:, j], j, metrics["primary"]
    )
    for j, name in enumerate(VIEWS):
        receipt["panels"]["common_" + name] = verify_panel(
            "common/" + name, common, j, metrics["common"][name]
        )
    return receipt


def run(scores, label_cache):
    """Require released prediction and mark receipts. Never fetch or fit anything."""
    import p2_eval

    root = p2_eval.ROOT
    paths = (
        "plan.json",
        "predictions.json",
        "scores.json",
        "classes.json",
        "metrics.json",
    )
    sources = {k: sha256((root / k).read_bytes()).hexdigest() for k in paths}
    plan, maps, valid, count = p2_eval.audit_scores(Path(scores))
    y, mask, stamp = p2_eval.targets(Path(label_cache), plan, fetch=False)
    require(
        stamp == json.loads((root / "classes.json").read_bytes()),
        "Class receipt differs",
    )
    metrics = json.loads((root / "metrics.json").read_bytes())
    result = audit(plan, maps, valid, count, y, mask, metrics)
    result["source_sha256"] = sources
    return result


def main():
    import p2_eval

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scores", required=True, type=Path, help="Replayed prediction directory"
    )
    p.add_argument(
        "--label-cache",
        required=True,
        type=Path,
        help="Previously verified offline annotations",
    )
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="New JSON receipt")
    action.add_argument(
        "--verify", action="store_true", help="Check results/p2/rank.json"
    )
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("Output already exists")
    try:
        data = run(args.scores, args.label_cache)
        if args.out:
            with args.out.open("x") as f:
                json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
                f.write("\n")
        else:
            require(
                data == json.loads((p2_eval.ROOT / "rank.json").read_bytes()),
                "Rank receipt changed",
            )
        print(
            data["tables"],
            "tables,",
            data["numeric_ranks"],
            "defined and",
            data["null_ranks"],
            "null AP/AUROC checks",
        )
    except (KeyError, OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
