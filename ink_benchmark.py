"""Recompute all label, location and texture checks from the released arrays offline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ink import digest
from ink_eval import score as ridge
from ink_metrics import evaluate
from ink_split import METHODS, OUT, SEGMENTS, freeze, lock_or_compare, read, sha


def part(folder, s):
    with np.load(folder / (s + ".npz"), allow_pickle=False) as f:
        return dict(f)


def arrays(s, folder):
    data = part(OUT / "test", s)
    pins = read(OUT / "testing.json")[s]
    if {k: digest(a) for k, a in data.items()} != pins:
        raise ValueError("Test bytes differ")
    scores = part(folder, s)
    rows = [x for x in read(OUT / "test.json") if x["segment"] == s]
    if data["origin_rc"].tolist() != [x["origin_rc"] for x in rows]:
        raise ValueError("Incorrect plan order")
    for key in ("origin_rc", "truth"):
        if not np.array_equal(data[key], scores[key]):
            raise ValueError("Misaligned scores")
    if not np.array_equal(
        (data["truth"] >= 0).sum(axis=(1, 2)), [x["n_supervised"] for x in rows]
    ):
        raise ValueError("Incorrect supervision count")
    for m in METHODS:
        if data[m].dtype != np.uint8 or data[m].shape != (len(rows), 21, 128, 128):
            raise ValueError("Invalid stack")
        visual = np.rint(data[m][:, 9:12].mean(axis=1)).astype("u1")
        if not np.array_equal(visual, scores["display_" + m]):
            raise ValueError("Incorrect display image")
        if not np.isfinite(scores[m]).all():
            raise ValueError("Nonfinite prediction")
    return data, scores


def check_replay(folder, atol=1e-4):
    maximum = 0
    for s in SEGMENTS:
        _, a = arrays(s, folder)
        reference = part(OUT / "scores", s)
        for m in METHODS:
            np.testing.assert_allclose(a[m], reference[m], rtol=0, atol=atol)
            maximum = max(maximum, float(abs(a[m] - reference[m]).max()))
    return maximum


def correlations(x, y, valid=None):
    stats = []
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        if valid is not None:
            a, b = a[valid[i]], b[valid[i]]
        a, b = a.ravel().astype(float), b.ravel().astype(float)
        a -= a.mean()
        b -= b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        stats.append(float((a * b).sum() / den) if den else None)
    return stats


def summarise(values):
    defined = [v for v in values if v is not None]
    return dict(
        tiles=values,
        measured=len(defined),
        median=float(np.median(defined)) if defined else None,
    )


def paired_descriptives(report, include):
    result = {}
    for a, b in [("smooth", "identity"), ("smooth", "axial"), ("smooth", "affine")]:
        left = report["methods"][a]["segments"]
        right = report["methods"][b]["segments"]
        diffs = {}
        for field in ("ap", "auroc", "within_tile_auroc"):
            changes = {
                s: left[s][field] - right[s][field]
                if left[s][field] is not None and right[s][field] is not None
                else None
                for s in include
            }
            vals = [x for x in changes.values() if x is not None]
            diffs[field] = dict(
                segments=changes,
                mean=float(np.mean(vals)) if len(vals) == len(include) else None,
                wins=sum(v > 0 for v in vals),
                losses=sum(v < 0 for v in vals),
            )
        result[a + "_minus_" + b] = diffs
    return result


def report(folder=OUT / "scores", use_ridge=True):
    freeze()
    truth = {}
    origins = {}
    outputs = {"cnn": {m: {} for m in METHODS}, "shifted": {m: {} for m in METHODS}}
    if use_ridge:
        outputs["ridge"] = {m: {} for m in METHODS}
    corr = {m: {} for m in METHODS}
    for s in SEGMENTS:
        data, scores = arrays(s, folder)
        truth[s] = data["truth"]
        origins[s] = data["origin_rc"].tolist()
        for m in METHODS:
            outputs["cnn"][m][s] = scores[m]
            outputs["shifted"][m][s] = np.roll(scores[m], (64, 64), axis=(-2, -1))
            if use_ridge:
                outputs["ridge"][m][s] = np.stack(
                    [ridge(x, "native", s) for x in data[m]]
                )
            corr[m][s] = dict(
                ct=correlations(data["native"], data[m]),
                score=correlations(scores["native"], scores[m], truth[s] >= 0),
            )
    folds = {s: [j for j in SEGMENTS if s != j] for s in SEGMENTS}
    panel = {
        k: evaluate(
            truth,
            v,
            baseline="identity",
            tile_ids=origins,
            expected_segments=SEGMENTS,
            training_segments=folds,
        )
        for k, v in outputs.items()
    }
    larger = [s for s in SEGMENTS if len(origins[s]) >= 8]
    return dict(
        freeze_sha256=sha(OUT / "freeze.json"),
        panels=panel,
        full=paired_descriptives(panel["cnn"], SEGMENTS),
        eight_or_more=paired_descriptives(panel["cnn"], larger),
        tile_correlations=corr,
        against_source={
            m: {
                k: summarise([v for s in SEGMENTS for v in corr[m][s][k]])
                for k in ("ct", "score")
            }
            for m in METHODS
        },
    )


def print_report(result):
    print("Test cases", result["panels"]["cnn"]["totals"])
    for name, panel in result["panels"].items():
        print(name, "macro AP, ROC AUC, within-tile ROC AUC")
        for m in METHODS:
            stats = panel["methods"][m]["macro"]
            v = [stats[key] for key in ["ap", "auroc", "within_tile_auroc"]]
            print(m, *[round(q, 5) if q is not None else "undefined" for q in v])
    for m in METHODS:
        print(
            "Median CT and score correlation",
            m,
            *[result["against_source"][m][k]["median"] for k in ("ct", "score")],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare",
        type=Path,
        help="Validate an independent CPU replay against the archived logits.",
    )
    parser.add_argument(
        "--save", action="store_true", help="Write only if summary.json is absent."
    )
    args = parser.parse_args()
    if args.compare:
        print("Maximum absolute score difference", check_replay(args.compare))
    else:
        output = report()
        print_report(output)
        dest = OUT / "summary.json"
        if args.save:
            lock_or_compare(dest, output)
        else:
            expected = read(dest)

            def check(x, y):
                if isinstance(x, dict):
                    if x.keys() != y.keys():
                        raise ValueError("Report keys differ")
                    for k in x:
                        check(x[k], y[k])
                elif isinstance(x, list):
                    for p, q in zip(x, y, strict=True):
                        check(p, q)
                elif isinstance(x, float):
                    if abs(x - y) > 1e-7:
                        raise ValueError("Metric changed")
                elif x != y:
                    raise ValueError("Output changed")

            check(output, expected)
