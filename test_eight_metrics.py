"""Independent ranking oracle and synthetic tests. No file access or fitting."""

from __future__ import annotations

import itertools
import json
import math
from fractions import Fraction
from unittest import TestCase, main

import numpy as np
from scipy.ndimage import label

from eight_metrics import evaluate

NAMES = ("reference", "raw", "native", "wide", "smooth", "guard")
SOURCES = {
    "primary": ("guard",),
    "raw_guard": ("raw", "guard"),
    "common": NAMES,
    "lost": ("raw", "native"),
    "restored": ("raw", "guard"),
    "edge": ("guard",),
    "interior": ("guard",),
}
CONTEXTS = ("fixed", "overlap")


def oracle(y, x):
    """Use a separate sorted list for each class. Query every positive score."""
    a, b = np.sort(x[y]), np.sort(x[~y])
    if not len(a) or not len(b) or not np.isfinite(x).all():
        return None, None
    tp = len(a) - np.searchsorted(a, a, side="left")
    below = np.searchsorted(b, a, side="left")
    at_most = np.searchsorted(b, a, side="right")
    ap = np.mean(tp / (tp + len(b) - below))
    auc = np.mean((below + at_most) / (2.0 * len(b)))
    return float(ap), float(auc)


def _components(case):
    # Place whole tiles before labeling so a seam requires no special logic.
    rc = np.asarray(case["origins"], np.int64)
    offset = rc.min(0)
    size = rc.max(0) + 128 - offset
    if math.prod(size.tolist()) > 100_000_000:
        raise ValueError("Oracle expects a compact canvas per segment")
    whole = np.zeros(size, bool)
    for (r, c), tile in zip(rc - offset, case["mask"], strict=True):
        whole[r : r + 128, c : c + 128] = tile
    ids, n = label(whole)
    crop = np.stack([ids[r : r + 128, c : c + 128] for r, c in rc - offset])
    starts = [
        list(map(int, np.unravel_index(np.argmax(ids == i), size) + offset))
        for i in range(1, n + 1)
    ]
    return crop[case["mask"]], starts


def _equal(actual, expected):
    if expected is None:
        if actual is not None:
            raise AssertionError(f"Expected null, got {actual}")
    elif actual is None or not math.isclose(actual, expected, rel_tol=0, abs_tol=2e-14):
        raise AssertionError(f"Expected {expected}, got {actual}")


def _pair(record, pair):
    for key, value in zip(("ap", "auroc"), pair, strict=True):
        _equal(record[key], value)


def _diff(a, b):
    return tuple(
        x - y if x is not None and y is not None else None
        for x, y in zip(a, b, strict=True)
    )


def _contrasts(row, expected, methods):
    for context in CONTEXTS:
        for a, b in [("guard", m) for m in NAMES[:-1]] + [("native", "raw")]:
            if a in methods and b in methods:
                _pair(
                    row[context][a + "_minus_" + b],
                    _diff(expected[context, a], expected[context, b]),
                )
    for m in methods:
        _pair(
            row["overlap_minus_fixed"][m],
            _diff(expected["overlap", m], expected["fixed", m]),
        )


def verify(cases, report):
    """Recheck supplied results in memory. The caller owns all real inputs."""
    ids = sorted(cases)
    parts = [cases[s] for s in ids]

    def gather(key, method=None):
        arrays = [c[key] if method is None else c[key][method] for c in parts]
        return np.concatenate(
            [a[c["mask"]] for a, c in zip(arrays, parts, strict=True)]
        )

    y = gather("labels")
    membership = np.repeat(np.arange(len(parts)), [int(c["mask"].sum()) for c in parts])
    area_codes, area_names, edge_parts = [], [], []
    for s in ids:
        case = cases[s]
        code, starts = _components(case)
        area_codes.append(code + len(area_names))
        for n, rc in enumerate(starts, 1):
            k = f"{s}/{n}"
            if report["area_index"][k] != {"segment": s, "first_rc": rc}:
                raise AssertionError("Area addressing mismatch")
            area_names.append(k)
        _, u, v = np.nonzero(case["mask"])
        edge_parts.append(np.minimum.reduce((u, v, 127 - u, 127 - v)) <= 7)
    if set(report["area_index"]) != set(area_names):
        raise AssertionError("Unexpected areas")
    code = np.concatenate(area_codes)
    edge = np.concatenate(edge_parts)
    groups = [
        ("pooled", None, np.ones_like(y)),
        *(("segments", s, membership == i) for i, s in enumerate(ids)),
        *(("leave_one_out", s, membership != i) for i, s in enumerate(ids)),
        *(("areas", k, code == i) for i, k in enumerate(area_names, 1)),
    ]
    valid = {m: gather("valid", m) for m in NAMES}
    values = {(c, m): gather(c, m) for c in CONTEXTS for m in NAMES}
    g, n = valid["guard"], valid["native"]
    regions = {
        "primary": g,
        "raw_guard": g & valid["raw"],
        "common": np.stack(list(valid.values())).all(0),
        "lost": n & ~g,
        "restored": g & ~n,
        "edge": edge & g,
        "interior": ~edge & g,
    }
    checks = 0
    for key, methods in SOURCES.items():
        by_segment = []
        for kind, name, which in groups:
            row = report[key][kind] if name is None else report[key][kind][name]
            take = regions[key] & which
            target = y[take]
            p = int(target.sum())
            for k, v in {
                "n_supervised": len(target),
                "n_positive": p,
                "n_negative": len(target) - p,
                "n_omitted": int(which.sum()) - len(target),
                "n_positive_omitted": int(np.count_nonzero(y & which)) - p,
                "prevalence": p / len(target) if len(target) else None,
            }.items():
                _equal(row[k], v)
            expected = {}
            for context, m in itertools.product(CONTEXTS, methods):
                x = values[context, m][take]
                missing = ~np.isfinite(x) | ~valid[m][take]
                result = (None, None) if missing.any() else oracle(target, x)
                observed = row[context][m]
                _equal(observed["n_missing"], int(missing.sum()))
                _equal(
                    observed["n_positive_missing"],
                    int(np.count_nonzero(missing & target)),
                )
                _pair(observed, result)
                expected[context, m] = result
                checks += 2
            _contrasts(row, expected, methods)
            if kind == "segments":
                by_segment.append(expected)
        macro = {}
        for c, m in itertools.product(CONTEXTS, methods):
            pairs = [r[c, m] for r in by_segment]
            count = sum(a is not None for a, _ in pairs)
            mean = tuple(np.mean(pairs, axis=0)) if count == len(ids) else (None, None)
            _equal(report[key]["macro"][c][m]["n_defined"], count)
            _pair(report[key]["macro"][c][m], mean)
            macro[c, m] = mean
            checks += 2
        _contrasts(report[key]["macro"], macro, methods)
    return checks


def fixture(origins, seed=123):
    shape = (len(origins), 128, 128)
    rng = np.random.default_rng(seed)
    return {
        "origins": origins,
        "labels": np.zeros(shape, bool),
        "mask": np.zeros(shape, bool),
        "valid": {m: np.ones(shape, bool) for m in NAMES},
        **{
            c: {
                m: rng.integers(0, 5, shape).astype("f4") / np.float32(4) for m in NAMES
            }
            for c in CONTEXTS
        },
    }


class TestEightMetrics(TestCase):
    def test_oracle_against_rational_enumeration(self):
        for bits in itertools.product((False, True), repeat=4):
            if len(set(bits)) < 2:
                continue
            y = np.array(bits)
            for scores in itertools.product((0, 0.5, 1), repeat=4):
                x = np.array(scores, dtype="f4")
                a, b = x[y].tolist(), x[~y].tolist()
                exact = sum(
                    Fraction(sum(v >= t for v in a), sum(v >= t for v in scores))
                    for t in a
                ) / len(a)
                credit = sum(2 * (t > v) + (t == v) for t in a for v in b)
                ap, auc = oracle(y, x)
                self.assertAlmostEqual(ap, float(exact), places=15)
                self.assertAlmostEqual(auc, credit / (2 * len(a) * len(b)), places=15)

    def test_every_region_context_and_deletion(self):
        cases = {}
        for j, k in enumerate(("b", "c", "a")):
            c = fixture([[128, 128], [0, 128], [0, 0]], seed=j)
            cases[k] = c
            c["mask"][:, 5:21, 6:17] = True
            c["mask"][0, 0:6, 9] = True
            c["mask"][1, 20:, 9] = True
            c["mask"][2, 6, 16:] = True
            c["mask"][1, 6, :6] = True
            c["mask"][0, 45, 56:70] = True
            c["labels"][:, :, ::3] = True
            c["valid"]["native"][:, 8:15, 9:12] = False
            c["valid"]["guard"][:, 10:16, 12:16] = False
            c["valid"]["smooth"][:, 11:14, 8:10] = False
            c["fixed"]["raw"][~c["mask"]] = np.nan
        cases["a"]["mask"][2, 50, 51] = True
        report = evaluate(cases)
        self.assertEqual(len(report["area_index"]), 7)
        self.assertEqual(report["area_index"]["a/1"]["first_rc"], [5, 6])
        self.assertGreater(verify(cases, report), 500)
        json.dumps(report, allow_nan=False)
        for c in cases.values():
            c["labels"][~c["mask"]] ^= True
        self.assertEqual(report, evaluate(cases))
        report["common"]["areas"]["b/1"]["fixed"]["wide"]["ap"] = 0.12345678
        with self.assertRaises(AssertionError):
            verify(cases, report)

    def test_single_class_diagonal_and_missing(self):
        c = fixture([[128, 128], [0, 0]])
        c["mask"][0, :2, 0] = True
        c["mask"][1, -2:, -1] = True
        c["labels"][0, 0, 0] = True
        c["overlap"]["guard"][0, 0, 0] = np.nan
        cases = {"empty": fixture([[0, 0]]), "labels": c}
        r = evaluate(cases)
        verify(cases, r)
        self.assertEqual(len(r["area_index"]), 2)
        self.assertEqual(r["primary"]["areas"]["labels/1"]["status"], "single_class")
        self.assertEqual(r["common"]["segments"]["empty"]["status"], "no_supervision")
        self.assertEqual(
            r["primary"]["pooled"]["overlap"]["guard"]["status"], "missing_scores"
        )
        self.assertIsNone(r["primary"]["macro"]["fixed"]["guard"]["ap"])
        self.assertIsNone(r["primary"]["pooled"]["overlap_minus_fixed"]["guard"]["ap"])
        self.assertIsNotNone(r["common"]["pooled"]["overlap"]["wide"]["auroc"])
        self.assertEqual(
            r["primary"]["pooled"]["overlap"]["guard"]["n_positive_missing"], 1
        )
        self.assertEqual(r["primary"]["pooled"]["n_supervised"], 4)

    def test_edges_and_equal_segment_weight(self):
        cases = {}
        for i in range(3):
            c = fixture([[128, 0]])
            cases[str(i)] = c
            c["mask"][0, 7:121, 7:121] = True
            c["labels"][0, ::2] = True
            c["fixed"]["guard"][:] = 0.5
            c["overlap"]["guard"][:] = c["labels"] if i else ~c["labels"]
            if i == 0:
                c["mask"][0, 9:119, 9:119] = False
        r = evaluate(cases)
        self.assertEqual(r["edge"]["pooled"]["n_supervised"], 3 * (114**2 - 112**2))
        self.assertEqual(r["primary"]["pooled"]["fixed"]["guard"]["auroc"], 0.5)
        self.assertAlmostEqual(
            r["primary"]["macro"]["overlap_minus_fixed"]["guard"]["auroc"], 1 / 6
        )
        self.assertEqual(
            r["primary"]["leave_one_out"]["0"]["overlap"]["guard"]["auroc"], 1
        )
        self.assertEqual(r["coverage"]["pooled"]["n_fields"], 3)
        verify(cases, r)

    def test_reject_bad_shapes_scores_and_addresses(self):
        for origins in ([[0, 0], [0, 0]], [[0, 0], [0, 1]], [[0.0, 0.0]], [[0, -1]]):
            with self.assertRaises(ValueError):
                evaluate({"x": fixture(origins)})
        for bad in ("prob", "score_type", "mask", "keys"):
            c = fixture([[0, 0]])
            c["mask"][0, 2, 3] = True
            if bad == "prob":
                c["fixed"]["guard"][0, 2, 3] = 1.1
            elif bad == "score_type":
                c["fixed"]["guard"] = c["fixed"]["guard"].astype("f8")
            elif bad == "mask":
                c["mask"] = c["mask"][0]
            else:
                del c["valid"]["raw"]
            with self.assertRaises(ValueError):
                evaluate({"x": c})


if __name__ == "__main__":
    main()
