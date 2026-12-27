"""Offline checks for the depth-only PHerc0500P2 perturbation. No model needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import p2_order as order
from eight_data import digest, read


class DepthOrder(unittest.TestCase):
    def test_reverse_depth_only(self):
        rng = np.random.default_rng(8719)
        a = rng.integers(256, size=(4, 21, 128, 128), dtype=np.uint8)
        out = order.reverse(a)
        self.assertTrue(out.flags.c_contiguous)
        self.assertEqual(out.shape, (1, 21, 128, 128))
        for page in range(21):
            np.testing.assert_array_equal(out[0, page], a[2, 20 - page])
        for wrong in (a[0], a[:, :17], a.astype(np.float32)):
            with self.assertRaises(ValueError):
                order.reverse(wrong)

    def test_cache_rejects_stale_or_wrong_shape(self):
        with TemporaryDirectory() as cache:
            p = Path(cache) / "part.npy"
            a = np.arange(6, dtype=np.float32)
            with self.assertRaises(FileNotFoundError):
                order.checked(p, a.shape, digest(a))
            with self.assertRaises(ValueError):
                order.checked(p, a.shape, digest(a), lambda: a + 1)
            self.assertFalse(p.exists())
            order.checked(p, a.shape, digest(a), lambda: a)
            np.testing.assert_array_equal(
                order.checked(p, a.shape, digest(a), lambda: self.fail("reran")), a
            )
            for shape, expected in [((2, 3), digest(a)), (a.shape, digest(a + 1))]:
                with self.assertRaises(ValueError):
                    order.checked(p, shape, expected, lambda: a + 1)
            np.testing.assert_array_equal(np.load(p, allow_pickle=False), a)

    def test_shared_mask_ties_and_direction(self):
        y = np.array([1, 0, 1, 0, 1], bool)
        known = np.array([1, 1, 1, 0, 1], bool)
        valid = np.array([1, 1, 1, 1, 0], bool)
        a = np.array([0.5, 0.5, 0.8, 0.9, 1], np.float32)
        b = np.array([0.2, 0.7, 0.3, 0.1, 0], np.float32)
        maps = {
            "forward": dict.fromkeys(order.METHODS, a),
            "reverse": dict.fromkeys(order.METHODS, b),
        }
        ref = {key: {"ap": 5 / 6, "auroc": 0.75} for key in order.METHODS}
        ref.update(n=3, positives=2)
        r = order.table(y, known, valid, maps, ref)
        self.assertEqual(
            (r["eligible"], r["n"], r["positives"], r["excluded_positives"]),
            (4, 3, 2, 1),
        )
        self.assertAlmostEqual(r["base"]["reverse"]["ap"], 7 / 12)
        self.assertAlmostEqual(r["base"]["ap_change"], -0.25)
        self.assertEqual(r["base"]["auroc_change"], -0.75)
        with self.assertRaises(ValueError):
            order.table(y, known, ~valid, maps, ref)
        with self.assertRaises(ValueError):
            order.table(
                y,
                known,
                valid,
                {"forward": maps["reverse"], "reverse": maps["forward"]},
                ref,
            )

    def test_undefined_metrics_are_null(self):
        for n, label in [(0, False), (4, True), (4, False)]:
            y = np.full(n, label)
            m = np.ones(n, bool)
            maps = dict.fromkeys(
                ("forward", "reverse"),
                dict.fromkeys(order.METHODS, np.ones(n, np.float32)),
            )
            ref = {key: {"ap": None, "auroc": None} for key in order.METHODS}
            ref.update(n=n, positives=int(y.sum()))
            r = order.table(y, m, m, maps, ref)
            self.assertEqual(r["n"], n)
            for k in order.METHODS:
                self.assertIsNone(r[k]["ap_change"])
                self.assertIsNone(r[k]["auroc_change"])

    def test_complete_receipt_includes_single_class_fields(self):
        _idx, s, study, roster = order.inputs()
        data = read(order.HERE / "order.json")
        ref = read(order.P2 / "metrics.json")["primary"]
        self.assertEqual(len(roster), data["windows"])
        self.assertEqual(data["index_sha256"], order.INDEX)
        self.assertEqual(data["checkpoint"], s["checkpoint"])
        self.assertEqual(
            [t["origin"] for t in data["fields"]],
            [t["origin"] for t in study["fields"]],
        )
        self.assertEqual(
            sum(f["positives"] == 0 and f["n"] > 0 for f in data["fields"]), 129
        )
        self.assertEqual(sum(data["contexts_1_to_4"]), data["pooled"]["n"])
        groups = [(data["pooled"], ref["pooled"])]
        for mode in ("regions", "omitting", "fields"):
            groups.extend(zip(data[mode], ref[mode], strict=True))
        self.assertEqual(len(groups), 257)
        for group, original in groups:
            self.assertEqual(
                (group["n"], group["positives"]), (original["n"], original["positives"])
            )
            for k in order.METHODS:
                row = group[k]
                for m in ("ap", "auroc"):
                    a, b = row["forward"][m], row["reverse"][m]
                    if group["n"] > group["positives"] > 0:
                        self.assertAlmostEqual(a, original[k][m], delta=2e-14)
                        self.assertAlmostEqual(b - a, row[m + "_change"])
                    else:
                        self.assertEqual((a, b, row[m + "_change"]), (None, None, None))
        for r, rest in zip(data["regions"], data["omitting"], strict=True):
            fields = [f for f in data["fields"] if f["region"] == r["region"]]
            for key in (
                "n",
                "positives",
                "eligible",
                "eligible_positives",
                "excluded",
                "excluded_positives",
            ):
                self.assertEqual(sum(f[key] for f in fields), r[key])
                self.assertEqual(r[key] + rest[key], data["pooled"][key])


if __name__ == "__main__":
    unittest.main()
