"""Synthetic-only checks of the PHerc0009B paired ranking protocol."""

import json
from fractions import Fraction
from unittest import TestCase, main

import numpy as np

import nine_metrics as nm


def fixture(n=4):
    shape = (n, 128, 128)
    rng = np.random.default_rng(197)
    x = {m: rng.integers(0, 7, shape).astype("f4") / np.float32(6) for m in nm.METHODS}
    v = {m: np.ones(shape, bool) for m in nm.METHODS}
    y = np.zeros(shape, bool)
    mask = np.zeros(shape, bool)
    rc = np.array([[819 + i * 128, 5] for i in range(n)], dtype="i4")
    return x, v, y, mask, rc


def oracle(y, x):
    """Per-positive precision at its threshold and direct positive-negative pairs."""
    a = x[y].tolist()
    b = x[~y].tolist()
    if not a or not b:
        return {"ap": None, "auroc": None}
    ap, credit = Fraction(), 0
    for t in a:
        tp = sum(s >= t for s in a)
        ap += Fraction(tp, tp + sum(s >= t for s in b))
        credit += sum(2 * (t > s) + (t == s) for s in b)
    return {
        "ap": float(ap / len(a)),
        "auroc": float(Fraction(credit, 2 * len(a) * len(b))),
    }


class TestNineMetrics(TestCase):
    def check_row(self, row, y, scores, use):
        truth = y[use]
        self.assertEqual(row["n_supervised"], len(truth))
        self.assertEqual(row["n_positive"], int(truth.sum()))
        self.assertEqual(row["n_negative"], int((~truth).sum()))
        self.assertEqual(
            row["prevalence"], truth.sum() / len(truth) if len(truth) else None
        )
        self.assertEqual(set(row["methods"]), set(scores))
        expected = {m: oracle(truth, x[use]) for m, x in scores.items()}
        for m, values in expected.items():
            for k, value in values.items():
                self.assertAlmostEqual(row["methods"][m][k], value, places=14)
        for key, values in row["differences"].items():
            candidate, baseline = key.split("_minus_")
            for k, value in values.items():
                a, b = expected[candidate][k], expected[baseline][k]
                self.assertAlmostEqual(value, None if a is None else a - b, places=14)

    def test_paired_support_macro_and_exact_deletions(self):
        x, v, y, mask, rc = fixture()
        mask[:3, 21, :21] = True
        y[0, 21, :8] = True
        y[1, 21, 1:18:2] = True
        y[2] = True  # One single-class field and one completely unlabeled field.
        v["axial"][0, 21, :4] = False
        v["native"][1, 21, 4:8] = False
        v["guard"][1, 21, 7:12] = False
        x["axial"][~v["axial"]] = np.nan
        x["reference"][:] = np.float32(0.5)
        x["smooth"][0, 21, :21] = np.linspace(0, 1, 21, dtype="f4")
        report = nm.evaluate(x, v, y, mask, rc)
        json.dumps(report, allow_nan=False)
        coverage = report["coverage"]["pooled"]
        self.assertEqual(coverage["n_supervised"], 63)
        self.assertEqual(coverage["by_support"]["common"]["n_omitted"], 12)
        self.assertEqual(coverage["by_support"]["native_guard"]["n_omitted"], 8)
        self.assertEqual(coverage["by_support"]["axial"]["n_positive_omitted"], 4)
        for name, methods in [
            ("common", list(x)),
            ("native_guard", ["guard", "native"]),
        ]:
            table = report[name]
            use = mask.copy()
            for m in methods:
                use &= v[m]
            scores = {m: x[m] for m in methods}
            self.check_row(table["pooled"], y, scores, use)
            self.assertEqual(table["macro"]["n_mixed_fields"], 2)
            for i, field in enumerate(table["fields"]):
                self.assertEqual(field["origin_rc"], rc[i].tolist())
                self.check_row(
                    field, y[i], {m: s[i] for m, s in scores.items()}, use[i]
                )
                without = use.copy()
                without[i] = False
                loo = table["leave_one_out"][i]
                self.assertEqual(loo["omitted_rc"], rc[i].tolist())
                self.check_row(loo, y, scores, without)
            for m in methods:
                for k in ["ap", "auroc"]:
                    expected = sum(r["methods"][m][k] for r in table["fields"][:2]) / 2
                    self.assertAlmostEqual(table["macro"]["methods"][m][k], expected)
        self.assertEqual(
            report["common"]["pooled"]["methods"]["reference"]["auroc"], 0.5
        )
        # Unsupervised truth and invalid fillers have no effect, even in shifted probes.
        y[~mask] ^= True
        x["axial"][~v["axial"]] = -100
        self.assertEqual(nm.evaluate(x, v, y, mask, rc), report)

    def test_distinct_scores_and_singleton_ties_in_deletions(self):
        x, v, y, mask, rc = fixture(6)
        rng = np.random.default_rng(481)
        y[:] = rng.random(y.shape) < 0.36
        mask[:, 50, 20:32] = True
        for i, m in enumerate(x):
            x[m][:, 50, 20:32] = rng.random((6, 12), dtype="f4").round(i)
        x["guard"][:, 50, 20:32] = 0
        x["guard"][0, 50, 20] = 1
        y[0, 50, 20] = True  # Dropping this field removes the only top threshold.
        result = nm.evaluate(x, v, y, mask, rc)
        for i, row in enumerate(result["common"]["leave_one_out"]):
            use = mask.copy()
            use[i] = False
            self.check_row(row, y, x, use)

    def test_fixed_shift_interior_without_wrapping_or_moving_truth(self):
        x, v, y, mask, rc = fixture(1)
        # Include all four legal extremes, plus supervised border pixels.
        points = [(8, 8), (119, 119), (8, 119), (119, 8), (73, 25)]
        for n, (i, j) in enumerate(points + [(7, 52), (120, 52), (50, 7), (50, 120)]):
            mask[0, i, j] = True
            y[0, i, j] = n % 2 == 0
        v["reference"][0, 73, 17] = False  # Only the column-minus probe fails.
        x["reference"][0, 73, 17] = np.nan
        for i, j in points[:4]:
            x["guard"][0, i, j] = 0.5
            x["guard"][0, i + 8, j] = y[0, i, j]
        report = nm.evaluate(x, v, y, mask, rc)
        self.assertEqual(report["common"]["pooled"]["n_supervised"], 9)
        truth = np.array([y[0, i, j] for i, j in points[:4]])
        shifts = report["shift"]
        self.assertEqual(
            {tuple(r["offset_rc"]) for r in shifts.values()},
            {(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)},
        )
        for panel in shifts.values():
            dr, dc = panel["offset_rc"]
            sampled = {
                m: np.array([s[0, i + dr, j + dc] for i, j in points[:4]])
                for m, s in x.items()
            }
            self.check_row(panel["pooled"], truth, sampled, np.ones(4, bool))
        self.assertEqual(shifts["row_plus8"]["pooled_minus_center"]["guard"]["ap"], 0.5)

    def test_undefined_and_no_mixed_fields(self):
        x, v, y, mask, rc = fixture(2)
        mask[:, 0, :4] = True
        y[0, 0, :4] = True
        r = nm.evaluate(x, v, y, mask, rc)
        self.assertEqual(r["common"]["pooled"]["status"], "ok")
        self.assertIsNone(r["common"]["macro"]["methods"]["guard"]["ap"])
        self.assertEqual(r["common"]["macro"]["n_mixed_fields"], 0)
        for row in r["common"]["leave_one_out"]:
            self.assertEqual(row["status"], "single_class")
            self.assertIsNone(row["differences"]["guard_minus_native"]["auroc"])
        mask[:] = False
        empty = nm.evaluate(x, v, y, mask, rc)
        self.assertEqual(empty["common"]["pooled"]["status"], "no_supervision")
        self.assertIsNone(empty["common"]["pooled"]["prevalence"])
        json.dumps(empty, allow_nan=False)

    def test_raw_nonfinite_and_restoration(self):
        x, v, y, mask, rc = fixture(2)
        mask[:, 15, 20:36] = True
        y[:, 15, 20:36:2] = True
        v["native"][0, 15, 20:28] = False
        v["guard"][0, 15, 26:30] = False
        v["wide"][0, 15, 31] = False
        raw = x["native"].copy()
        raw[1] = np.nan  # Entire field absent.
        raw[0, 15, 21] = np.inf
        raw[0, 15, 24] = np.nan
        result = nm.ablation(raw, x, v, y, mask, rc)
        json.dumps(result, allow_nan=False)
        coverage = result["coverage"]["pooled"]
        self.assertEqual(coverage["n_nonfinite_raw"], 128**2 + 2)
        self.assertEqual(coverage["n_omitted_nonfinite"], 18)
        self.assertEqual(coverage["n_positive_omitted_nonfinite"], 9)
        self.assertEqual(coverage["by_region"]["guard_restored"]["n_supervised"], 6)
        self.assertEqual(
            coverage["by_region"]["guard_restored"]["n_omitted_nonfinite"], 2
        )
        for region, runs, cols in [
            ("raw_all", (), list(range(20, 36))),
            ("guard_rejected", (), [26, 27, 28, 29]),
            ("guard_accepted", ("guard",), [20, 22, 23, 25, 30, 31, 32, 33, 34, 35]),
            ("guard_restored", ("guard",), [20, 22, 23, 25]),
            ("common", ("guard", "native"), [30, 32, 33, 34, 35]),
            ("triple", ("guard", "native"), [30, 31, 32, 33, 34, 35]),
        ]:
            use = np.zeros_like(mask)
            use[0, 15, cols] = True
            use[0, 15, [21, 24]] = False
            scores = {"raw": raw, **{m: x[m] for m in runs}}
            self.check_row(result[region]["pooled"], y, scores, use)
            self.assertEqual(result[region]["fields"][1]["status"], "no_supervision")

    def test_bad_inputs(self):
        x, v, y, mask, rc = fixture(2)
        for origins in (
            [[0, 0], [127, 127]],
            [[0, 0], [0, 0]],
            [[-1, 0], [128, 0]],
            rc.astype(float),
            rc[:, :1],
            rc[:1],
            [],
        ):
            with self.assertRaises(ValueError):
                nm.evaluate(x, v, y, mask, origins)
        for bad in [np.nan, np.inf, -0.2, 1.01]:
            bad_x = x["guard"].copy()
            bad_x[1, 0, 0] = bad
            with self.assertRaises(ValueError):
                nm.evaluate({**x, "guard": bad_x}, v, y, mask, rc)
            if np.isfinite(bad):
                with self.assertRaises(ValueError):
                    nm.ablation(bad_x, x, v, y, mask, rc)
        for args in [
            ({**x, "extra": x["native"]}, v, y, mask),
            (x, {}, y, mask),
            (x, v, y.astype("u1"), mask),
            (x, v, y, np.ma.masked_array(mask)),
            ({**x, "native": x["native"].astype(float)}, v, y, mask),
            (x, {**v, "native": v["native"][:, 2:]}, y, mask),
        ]:
            with self.assertRaises(ValueError):
                nm.evaluate(*args, rc)


if __name__ == "__main__":
    main()
