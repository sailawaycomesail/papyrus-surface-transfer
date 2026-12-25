"""Offline, segment-balanced ranking metrics for fixed held-out ink predictions.

Call evaluate() with arrays, or score a local NPZ using the command-line entry
point. No estimator, threshold search, network access or project imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from statistics import median
from zipfile import BadZipFile, is_zipfile

import numpy as np

METRICS = ("ap", "auroc", "within_tile_auroc")
SIDE = 128


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _ident(value):
    _check(
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:+-]{0,95}", value),
        "Use short public IDs containing only letters, digits, dot, colon, plus, minus or underscore",
    )
    return str(value)


def _ids(sequence):
    _check(not isinstance(sequence, (str, bytes)), "Expected a sequence of IDs")
    names = [_ident(value) for value in sequence]
    _check(len(set(names)) == len(names), "Duplicate IDs")
    return names


def _tile_id(raw):
    if isinstance(raw, str):
        return _ident(raw)
    if (
        isinstance(raw, (int, np.integer))
        and not isinstance(raw, (bool, np.bool_))
        and raw >= 0
    ):
        return int(raw)
    if (
        isinstance(raw, (list, tuple, np.ndarray))
        and np.shape(raw) == (2,)
        and all(
            isinstance(i, (int, np.integer))
            and not isinstance(i, (bool, np.bool_))
            and i >= 0
            for i in raw
        )
    ):
        return [int(i) for i in raw]
    raise ValueError(
        "Tile IDs must be public IDs, nonnegative integers or integer row-column pairs"
    )


def _digest(array):
    """Hash shape, canonical little-endian dtype and all bytes in C order."""
    a = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    header = json.dumps([a.dtype.str, list(a.shape)], separators=(",", ":")).encode()
    h = hashlib.sha256(header + b"\n")
    h.update(a)
    return h.hexdigest()


def _mean(values):
    return math.fsum(values) / len(values) if values else None


def _ranking(y, s, positives, negatives):
    # One threshold per distinct float32 value. Equality includes ±0.
    order = np.argsort(s, kind="stable")[::-1]
    desc = s[order]
    ends = np.r_[np.flatnonzero(desc[:-1] != desc[1:]), len(desc) - 1]
    tp = np.cumsum(y[order], dtype=np.int64)[ends]
    fp = (ends + 1) - tp
    gained = np.diff(tp, prepend=0).astype(np.float64)
    tied_negatives = np.diff(fp, prepend=0)
    # Sum complete recall steps. For AUC count positive-negative pairs directly.
    ap = math.fsum(gained * (tp / (ends + 1))) / positives
    concordant = math.fsum(gained * (negatives - fp + 0.5 * tied_negatives))
    pairs = positives * negatives
    tie_mass = math.fsum(gained * tied_negatives) / pairs
    return {
        "ap": ap,
        "auroc": concordant / pairs,
        "distinct_scores": len(ends),
        "cross_class_tie_fraction": tie_mass,
    }


def _truth(array):
    _check(not np.ma.isMaskedArray(array), "Encode ignored truth explicitly as -1")
    y = np.asarray(array)
    _check(y.dtype == np.int8, "Truth must be int8")
    _check(y.size == 0 or (y.min() >= -1 and y.max() <= 1), "Truth must be -1, 0 or 1")
    return y


def _scores(array, shape):
    _check(not np.ma.isMaskedArray(array), "Encode missing scores explicitly as NaN")
    s = np.asarray(array)
    _check(s.shape == shape, "Truth and score shapes differ")
    _check(s.dtype.kind == "f" and s.dtype.itemsize == 4, "Scores must be float32")
    return s


def binary_metrics(truth, scores):
    """Pool one aligned array. Both classes and all supervised scores are required.

    Higher scores rank as more likely ink. Missing arrays (None), nonfinite
    supervised pixels and single-class truth produce explicit null metrics.
    """
    y = _truth(truth)
    s = None if scores is None else _scores(scores, y.shape)
    keep = y != -1
    count = int(np.count_nonzero(keep))
    positives = int(np.count_nonzero(y == 1))
    negatives = count - positives
    missing = count if s is None else int(np.count_nonzero(keep & ~np.isfinite(s)))
    out = {
        "n_pixels": int(y.size),
        "n_supervised": count,
        "n_ignored": int(y.size) - count,
        "n_positive": positives,
        "n_negative": negatives,
        "n_missing": missing,
        "n_scored": count - missing,
        "prevalence": positives / count if count else None,
        "ap": None,
        "auroc": None,
        "distinct_scores": None,
        "cross_class_tie_fraction": None,
    }
    if count == 0:
        status = "no_supervision"
    elif missing:
        status = "missing_scores" if missing == count else "partial_scores"
    elif not positives or not negatives:
        status = "single_class"
    else:
        status = "ok"
        out.update(_ranking(y[keep], s[keep], positives, negatives))
    out["status"] = status
    return out


def _segment(y, s, ids):
    result = binary_metrics(y, s)
    tiles = [
        dict(tile_id=tile_id, **binary_metrics(y[k], None if s is None else s[k]))
        for k, tile_id in enumerate(ids)
    ]
    valid = [t["auroc"] for t in tiles if t["status"] == "ok"]
    result.update(
        tiles=tiles,
        n_tiles=len(tiles),
        n_two_class_tiles=sum(
            t["n_positive"] > 0 and t["n_negative"] > 0 for t in tiles
        ),
        n_scored_two_class_tiles=len(valid),
        within_tile_auroc=_mean(valid) if not result["n_missing"] else None,
    )
    return result


def _summarize(rows, *, paired=False):
    """Keep incomplete panels visible without silently changing the macro target."""
    macro = {"n_segments": len(rows), "available_only": {}}
    for metric in METRICS:
        values = {seg: r[metric] for seg, r in rows.items() if r[metric] is not None}
        data = list(values.values())
        avg = _mean(data)
        macro[metric] = avg if len(data) == len(rows) else None
        summary = {
            "n": len(data),
            "mean": avg,
            "excluded": [s for s in rows if s not in values],
        }
        if paired:
            summary.update(
                wins=sum(v > 0 for v in data),
                losses=sum(v < 0 for v in data),
                ties=sum(v == 0 for v in data),
                median=median(data) if data else None,
                minimum=min(data, default=None),
                maximum=max(data, default=None),
                leave_one_segment_out={
                    s: _mean([v for t, v in values.items() if t != s]) for s in values
                },
            )
        macro["available_only"][metric] = summary
    return macro


def _delta(a, b, keys):
    return {
        key: a[key] - b[key] if a[key] is not None and b[key] is not None else None
        for key in keys
    }


def _compare(candidate, base):
    pairs = {}
    for seg, row in candidate.items():
        ref = base[seg]
        tiles = [
            dict(tile_id=t["tile_id"], **_delta(t, other, ("ap", "auroc")))
            for t, other in zip(row["tiles"], ref["tiles"], strict=True)
        ]
        pairs[seg] = dict(**_delta(row, ref, METRICS), tiles=tiles)
    return {"segments": pairs, "macro": _summarize(pairs, paired=True)}


def _folds(training_segments, expected):
    if training_segments is None:
        return None
    _check(
        isinstance(training_segments, Mapping)
        and set(training_segments) == set(expected),
        "Each expected test segment needs a declared training set",
    )
    folds = {}
    for test in expected:
        train = sorted(_ids(training_segments[test]))
        _check(
            train and test not in train and set(train) <= set(expected),
            "Empty, unknown or held-out segment in declared training set",
        )
        folds[test] = train
    return folds


def evaluate(
    truth,
    predictions,
    *,
    baseline=None,
    tile_ids=None,
    expected_segments=None,
    training_segments=None,
):
    """Score fixed held-out arrays for each method and compare to the baseline.

    truth[segment] has shape (n,128,128) and dtype int8. predictions[method][segment]
    is float32 with the same shape and order. Missing segments may be omitted.
    tile_ids[segment] optionally gives a stable ID or (row, column) per tile.
    training_segments, when supplied, declares test -> training segment IDs.
    This checks declarations only. It cannot inspect model provenance.
    """
    _check(
        isinstance(truth, Mapping) and isinstance(predictions, Mapping) and predictions,
        "Expected a truth mapping and at least one method",
    )
    supplied = sorted(_ids(truth))
    methods = _ids(predictions)
    expected = (
        sorted(_ids(expected_segments)) if expected_segments is not None else supplied
    )
    _check(
        expected and set(supplied) <= set(expected),
        "Supply an explicit, nonempty expected segment roster",
    )
    baseline = methods[0] if baseline is None else _ident(baseline)
    _check(baseline in methods, "Unknown baseline")
    if tile_ids is not None:
        _check(
            isinstance(tile_ids, Mapping) and set(tile_ids) == set(supplied),
            "Tile IDs must cover exactly the supplied truth segments",
        )
    for name, scores in predictions.items():
        _check(
            isinstance(scores, Mapping) and set(scores) <= set(supplied),
            f"Predictions for {name} must refer to supplied truth segments",
        )
    report = {
        "format_version": 1,
        "baseline": baseline,
        "expected_segments": expected,
        "declared_training_segments": _folds(training_segments, expected),
        "missing_truth_segments": sorted(set(expected) - set(supplied)),
        "protocol": {
            "ranking": "Higher means ink. AP uses complete tied thresholds. AUROC grants ties half credit.",
            "macro": "Equal segment weight. Missing or single-class segments give null. Available-only summaries disclose exclusions.",
            "within_tile_auroc": "Equal weight across two-class tiles within each segment, then equal segment weight.",
            "effect": "Method minus baseline on the same segment. Omission means describe influence without refitting.",
            "scope": "Fixed predictions only. No independence, training provenance or generalisation claim.",
        },
        "totals": {
            "n_segments": len(supplied),
            "n_tiles": 0,
            "n_supervised": 0,
            "n_positive": 0,
            "n_negative": 0,
            "n_ignored": 0,
        },
        "inputs": {},
        "methods": {},
        "comparisons": {},
    }
    rows = {m: {} for m in sorted(methods)}
    for seg in expected:
        if seg not in truth:
            for per_method in rows.values():
                per_method[seg] = {
                    "status": "missing_truth",
                    "tiles": [],
                    "ap": None,
                    "auroc": None,
                    "within_tile_auroc": None,
                }
            continue
        y = _truth(truth[seg])
        _check(
            y.ndim == 3 and y.shape[1:] == (SIDE, SIDE),
            "Expected truth shaped [tiles,128,128]",
        )
        supplied_ids = range(len(y)) if tile_ids is None else tile_ids[seg]
        _check(
            not isinstance(supplied_ids, (str, bytes)),
            "Expected a sequence of tile IDs",
        )
        ids = [_tile_id(t) for t in supplied_ids]
        _check(
            len(ids) == len(y) and len({json.dumps(t) for t in ids}) == len(ids),
            "Mismatched or duplicate tile IDs within a segment",
        )
        pins = {"truth_sha256": _digest(y), "score_sha256": {}, "tile_ids": ids}
        for method, per_method in rows.items():
            raw = predictions[method].get(seg)
            scores = None if raw is None else _scores(raw, y.shape)
            per_method[seg] = _segment(y, scores, ids)
            pins["score_sha256"][method] = None if scores is None else _digest(scores)
        report["inputs"][seg] = pins
        for key in ("n_tiles", "n_supervised", "n_positive", "n_negative", "n_ignored"):
            report["totals"][key] += rows[baseline][seg][key]
    for name, per_method in rows.items():
        report["methods"][name] = {
            "segments": per_method,
            "macro": _summarize(per_method),
            "status_counts": dict(Counter(r["status"] for r in per_method.values())),
            "n_missing": sum(r.get("n_missing", 0) for r in per_method.values()),
        }
        if name != baseline:
            report["comparisons"][name] = _compare(per_method, rows[baseline])
    return report


def load_npz(path, *, legacy_255=False):
    """Read a trusted local archive without pickle. Score keys match the method vector."""
    _check(is_zipfile(path), "Expected a local NPZ file")
    with np.load(path, allow_pickle=False) as z:
        _check(len(z.files) == len(set(z.files)), "Duplicate NPZ members")
        seg = np.asarray(z["segment"])
        methods = np.asarray(z["method"])
        _check(
            seg.ndim == methods.ndim == 1
            and seg.dtype.kind == methods.dtype.kind == "U",
            "Segment and method must be Unicode vectors",
        )
        names = _ids(methods)
        _check(
            not set(names) & {"labels", "truth", "tile_rc", "method", "segment"},
            "Reserved method name",
        )
        ids = sorted({_ident(s) for s in seg})
        rc = z["tile_rc"]
        _check(
            rc.shape == (len(seg), 2) and rc.dtype.kind in "iu",
            "Expected integer tile_rc shaped [tiles,2]",
        )
        if legacy_255:
            y = z["labels"]
            _check(
                "truth" not in z.files
                and y.dtype == np.uint8
                and np.isin(y, [0, 1, 255]).all(),
                "Expected legacy labels coded 0, 1, 255",
            )
            y = np.where(y == 255, -1, y.astype(np.int8)).astype(np.int8)
        else:
            _check(
                "labels" not in z.files,
                "Use --legacy-255 only for the older uint8 labels archive",
            )
            y = _truth(z["truth"])
        _check(
            y.shape == (len(seg), SIDE, SIDE),
            "Archive truth shape differs from tile roster",
        )
        groups = {k: np.flatnonzero(seg == k) for k in ids}
        pred = {}
        for name in names:
            score = _scores(z[name], y.shape)
            pred[name] = {k: score[i] for k, i in groups.items()}
        return (
            {k: y[i] for k, i in groups.items()},
            pred,
            {k: rc[i] for k, i in groups.items()},
        )


def report_bytes(report):
    return (
        json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--expected-segment", action="append", dest="expected_segments")
    parser.add_argument("--legacy-255", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify an existing byte-exact report without writing",
    )
    a = parser.parse_args()
    try:
        truth, pred, ids = load_npz(a.archive, legacy_255=a.legacy_255)
        result = evaluate(
            truth,
            pred,
            baseline=a.baseline,
            tile_ids=ids,
            expected_segments=a.expected_segments,
        )
        raw = report_bytes(result)
        if a.verify:
            _check(
                a.report.read_bytes() == raw,
                "Report differs from recomputed metrics or input digests",
            )
        else:
            with a.report.open("xb") as f:
                f.write(raw)
    except (KeyError, ValueError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    print("report_sha256", hashlib.sha256(raw).hexdigest())
    for method, row in result["methods"].items():
        print(
            method, json.dumps({k: row["macro"][k] for k in METRICS}, allow_nan=False)
        )
    return (
        0
        if all(r["macro"]["ap"] is not None for r in result["methods"].values())
        else 3
    )


if __name__ == "__main__":
    raise SystemExit(main())
