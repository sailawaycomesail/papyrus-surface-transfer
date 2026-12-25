"""Independent offline references and regression tests. Run with unittest."""

from __future__ import annotations

import io
import itertools
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import ink_metrics as m
import numpy as np
from scipy.stats import rankdata


def reference(y, s):
    """Direct rational AP per positive threshold and pairwise concordance."""
    cases = [float(score) for label, score in zip(y, s, strict=True) if label == 1]
    controls = [float(score) for label, score in zip(y, s, strict=True) if label == 0]
    precision = [
        Fraction(sum(v >= t for v in cases), sum(v >= t for v in cases + controls))
        for t in cases
    ]
    credit = sum(2 * (a > b) + (a == b) for a in cases for b in controls)
    return float(sum(precision) / len(cases)), float(
        Fraction(credit, 2 * len(cases) * len(controls))
    )


def fixture(n=1):
    y = np.full((n, 128, 128), -1, np.int8)
    y[:, 0, :2] = [1, 0]
    s = np.full(y.shape, np.nan, np.float32)
    s[:, 0, :2] = [1, 0]
    return y, s


class TestRanking(TestCase):
    def test_all_short_orderings_including_ties(self):
        for labels in itertools.product((0, 1), repeat=4):
            if len(set(labels)) < 2:
                continue
            y = np.asarray(labels, np.int8)
            for scores in itertools.product((-1, 0, 1), repeat=4):
                s = np.asarray(scores, np.float32)
                result = m.binary_metrics(y, s)
                ap, auc = reference(labels, scores)
                self.assertAlmostEqual(result["ap"], ap, places=15)
                self.assertAlmostEqual(result["auroc"], auc, places=15)

    def test_scipy_midranks_and_independent_positive_thresholds(self):
        rng = np.random.default_rng(3286)
        for n in [15, 57, 166, 403]:
            for k in range(12):
                y = rng.integers(-1, 2, n, dtype=np.int8)
                y[:2] = [1, 0]
                s = rng.normal(size=n).round(k % 5).astype(np.float32)
                s[y < 0] = np.nan
                result = m.binary_metrics(y, s)
                keep = y >= 0
                pos = y[keep] == 1
                p = int(pos.sum())
                neg = len(pos) - p
                auc = (
                    rankdata(s[keep], method="average")[pos].sum() - p * (p + 1) / 2
                ) / (p * neg)
                self.assertAlmostEqual(result["auroc"], auc, places=15)
                self.assertAlmostEqual(result["ap"], reference(y, s)[0], places=15)
                i = rng.permutation(len(s))
                self.assertEqual(result, m.binary_metrics(y[i], s[i]))

    def test_tie_mass_ignored_pixels_and_extremes(self):
        y = np.array([1, 0, 1, -1], np.int8)
        tied = np.array([0, -0.0, 0, np.inf], np.float32)
        r = m.binary_metrics(y, tied)
        self.assertEqual((r["ap"], r["auroc"], r["distinct_scores"]), (2 / 3, 0.5, 1))
        self.assertEqual(
            (r["cross_class_tie_fraction"], r["n_ignored"], r["n_missing"]), (1.0, 1, 0)
        )
        top = np.finfo(np.float32).max
        with np.errstate(all="raise"):
            a = m.binary_metrics(y, np.asarray([top, -top, top, np.nan], np.float32))
        self.assertEqual(
            (a["auroc"], a["ap"], a["cross_class_tie_fraction"]), (1, 1, 0)
        )

    def test_degenerate_or_missing(self):
        for labels, status in [
            ([], "no_supervision"),
            ([-1], "no_supervision"),
            ([0, 0], "single_class"),
            ([1], "single_class"),
        ]:
            y = np.asarray(labels, np.int8)
            r = m.binary_metrics(y, np.ones(y.shape, np.float32))
            self.assertEqual(r["status"], status)
            self.assertIsNone(r["ap"])
            self.assertIsNone(r["auroc"])
        y, s = fixture()
        for bad in (np.nan, np.inf, -np.inf):
            s[0, 0, 0] = bad
            r = m.binary_metrics(y, s)
            self.assertEqual(
                (r["status"], r["n_missing"], r["n_scored"]), ("partial_scores", 1, 1)
            )
            self.assertIsNone(r["ap"])
        self.assertEqual(m.binary_metrics(y, None)["n_missing"], 2)

    def test_shape_type_and_coding_are_enforced(self):
        y, s = fixture()
        for t, p in (
            (y, s[:, :10]),
            (y, s.astype(float)),
            (y.astype(np.uint8), s),
            (np.int8(y + 1), s),
            (np.ma.array(y, mask=y < 0), s),
            (y, np.ma.array(s, mask=y < 0)),
        ):
            with self.assertRaises(ValueError):
                m.binary_metrics(t, p)
        with self.assertRaises(ValueError):
            m.evaluate({"s": y[0]}, {"m": {"s": s[0]}})


class TestStudy(TestCase):
    def test_segment_weighting_and_paired_influence(self):
        y1, s1 = fixture()
        y3, s3 = fixture(3)
        y = {"a": y1, "b": y3, "c": y1}
        pred = {
            "base": {"a": s1, "b": -s3, "c": s1 * 0},
            "new": {"a": -s1, "b": s3, "c": s1 * 0},
        }
        report = m.evaluate(y, pred, baseline="base")
        self.assertEqual(report["totals"]["n_supervised"], 10)
        self.assertEqual(report["totals"]["n_tiles"], 5)
        for name in pred:
            scores = report["methods"][name]["macro"]
            self.assertAlmostEqual(scores["ap"], 2 / 3)
            self.assertAlmostEqual(scores["auroc"], 0.5)
            self.assertAlmostEqual(scores["within_tile_auroc"], 0.5)
        effect = report["comparisons"]["new"]
        self.assertEqual(effect["macro"]["ap"], 0)
        self.assertEqual(effect["segments"]["a"]["ap"], -0.5)
        summary = effect["macro"]["available_only"]["auroc"]
        self.assertEqual(
            (summary["wins"], summary["ties"], summary["losses"]), (1, 1, 1)
        )
        self.assertEqual(
            summary["leave_one_segment_out"], {"a": 0.5, "b": -0.5, "c": 0}
        )
        self.assertEqual(effect["segments"]["b"]["tiles"][2]["auroc"], 1.0)

    def test_within_tile_auroc_resists_between_tile_shifts(self):
        y, s = fixture(2)
        raised = s.copy()
        raised[1] += 100
        report = m.evaluate({"x": y}, {"a": {"x": s}, "b": {"x": raised}})
        b = report["methods"]["b"]["segments"]["x"]
        self.assertEqual(b["auroc"], 0.75)
        self.assertEqual(b["within_tile_auroc"], 1)
        self.assertEqual(report["comparisons"]["b"]["macro"]["within_tile_auroc"], 0)

    def test_pure_tiles_can_still_make_mixed_segment(self):
        y, s = fixture(2)
        y[0, 0, :2] = 0
        y[1, 0, :2] = 1
        report = m.evaluate({"x": y}, {"m": {"x": s}})
        summary = report["methods"]["m"]["macro"]
        self.assertEqual(summary["ap"], 0.5)
        self.assertIsNone(summary["within_tile_auroc"])
        self.assertEqual(
            summary["available_only"]["within_tile_auroc"]["excluded"], ["x"]
        )

    def test_missing_segments_do_not_shrink_the_target_silently(self):
        y, s = fixture()
        partial = s.copy()
        partial[0, 0, 0] = np.nan
        report = m.evaluate(
            {"a": y, "b": y, "c": y},
            {"a": {"a": s, "b": s, "c": s}, "b": {"a": -s, "c": partial}},
            expected_segments=["d", "b", "c", "a"],
        )
        self.assertEqual(report["missing_truth_segments"], ["d"])
        new = report["methods"]["b"]
        self.assertEqual(new["n_missing"], 3)
        self.assertEqual(
            new["status_counts"],
            {"ok": 1, "partial_scores": 1, "missing_scores": 1, "missing_truth": 1},
        )
        macro = report["comparisons"]["b"]["macro"]
        self.assertIsNone(macro["auroc"])
        paired = macro["available_only"]["auroc"]
        self.assertEqual(
            (paired["n"], paired["mean"], paired["excluded"]), (1, -1, ["b", "c", "d"])
        )
        self.assertEqual(paired["leave_one_segment_out"], {"a": None})
        self.assertEqual(json.loads(m.report_bytes(report)), report)

    def test_empty_and_all_ignored(self):
        y, s = fixture()
        y[:] = -1
        report = m.evaluate({"a": y, "b": y[:0]}, {"m": {"a": s, "b": s[:0]}})
        self.assertEqual(report["methods"]["m"]["status_counts"], {"no_supervision": 2})
        self.assertIsNone(report["methods"]["m"]["macro"]["ap"])
        self.assertEqual(report["totals"]["n_supervised"], 0)

    def test_leakage_and_identifier_checks(self):
        y, s = fixture(2)
        truth = {"a": y, "b": y}
        pred = {"m": {"a": s, "b": s}}
        folds = {"a": ["b"], "b": ["a"]}
        ids = {"a": [(1, 1), (1, 2)], "b": ["tileA", "tileB"]}
        valid = m.evaluate(truth, pred, tile_ids=ids, training_segments=folds)
        self.assertEqual(valid["declared_training_segments"], folds)
        self.assertEqual(valid["inputs"]["a"]["tile_ids"], [[1, 1], [1, 2]])
        for opts in [
            {"training_segments": {"a": ["a"], "b": ["a"]}},
            {"training_segments": {"a": ["z"], "b": ["a"]}},
            {"training_segments": {"a": ["b"]}},
            {"expected_segments": ["a", "a", "b"]},
            {"expected_segments": ["a"]},
            {"baseline": "unknown"},
            {"tile_ids": dict(ids, a=[(1, 1), (1, 1)])},
            {"tile_ids": dict(ids, a=[0])},
            {"tile_ids": dict(ids, a=["person@example.invalid", "other"])},
        ]:
            with self.assertRaises(ValueError):
                m.evaluate(truth, pred, **opts)
        with self.assertRaises(ValueError):
            m.evaluate(truth, {"m": {"unexpected": s}})

    def test_stable_report_includes_all_bytes_and_preserves_inputs(self):
        y, s = fixture()
        y.flags.writeable = s.flags.writeable = False
        first = m.evaluate({"a": y}, {"u": {"a": s}, "v": {"a": s}}, baseline="u")
        second = m.evaluate(
            {"a": np.asfortranarray(y)},
            {"v": {"a": s.astype(">f4")}, "u": {"a": np.asfortranarray(s)}},
            baseline="u",
        )
        self.assertEqual(m.report_bytes(first), m.report_bytes(second))
        alt = s.copy()
        alt[0, 0, 3] = 44
        third = m.evaluate({"a": y}, {"u": {"a": alt}, "v": {"a": s}}, baseline="u")
        self.assertEqual(first["methods"], third["methods"])
        self.assertNotEqual(m.report_bytes(first), m.report_bytes(third))


class TestArchive(TestCase):
    def test_cli_round_trip_interleaved_tiles_and_no_overwrite(self):
        y, s = fixture(3)
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "input.npz"
            dst = Path(tmp) / "metrics.json"
            np.savez(
                src,
                segment=["a", "b", "a"],
                method=["first", "second"],
                tile_rc=[[8, 3], [6, 1], [7, 2]],
                truth=y,
                first=s,
                second=-s,
            )

            def run(*flags):
                args = [
                    "ink_metrics",
                    str(src),
                    str(dst),
                    "--baseline",
                    "first",
                    *flags,
                ]
                with (
                    patch.object(sys, "argv", args),
                    redirect_stdout(io.StringIO()),
                    redirect_stderr(io.StringIO()),
                ):
                    return m.main()

            self.assertEqual(run(), 0)
            self.assertEqual(run("--verify"), 0)
            original = dst.read_bytes()
            self.assertEqual(
                json.loads(original)["inputs"]["a"]["tile_ids"], [[8, 3], [7, 2]]
            )
            with self.assertRaises(SystemExit):
                run()
            self.assertEqual(dst.read_bytes(), original)
            dst.write_bytes(original + b" ")
            with self.assertRaises(SystemExit):
                run("--verify")
            self.assertEqual(dst.read_bytes(), original + b" ")

    def test_legacy_requires_opt_in_and_disallows_object_arrays(self):
        y, s = fixture()
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "archive.npz"
            np.savez(
                src,
                segment=["a"],
                method=["first"],
                tile_rc=[[0, 0]],
                labels=y.astype(np.uint8),
                first=s,
            )
            with self.assertRaises(ValueError):
                m.load_npz(src)
            truth, pred, _ = m.load_npz(src, legacy_255=True)
            np.testing.assert_array_equal(truth["a"], y)
            np.testing.assert_array_equal(pred["first"]["a"], s)
            np.savez(
                src,
                segment=["a"],
                method=["first"],
                tile_rc=[[0, 0]],
                truth=y,
                first=s.astype(object),
            )
            with self.assertRaises(ValueError):
                m.load_npz(src)


if __name__ == "__main__":
    main()
