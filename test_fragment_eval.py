# SPDX-License-Identifier: MIT
"""Offline byte grades, earlier P2 support and end-aligned coverage."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

import fragment_eval as f


def example():
    origins = [(128 * (i // 2), 128 * (i % 2)) for i in range(8)]
    regions = np.repeat(np.arange(1, 5), 2)
    y = np.zeros((8, 128, 128), bool)
    y[:, 0, :2] = True
    y[0] = False
    y[7, 0, :5] = True
    fine = np.zeros_like(y)
    fine[:, 0, :5] = True
    shared = fine.copy()
    shared[:, 0, 4] = False
    count = np.full(y.shape, 4, np.uint8)
    count[:, 0, 2:] = 2
    new_count = count.copy()
    new_count[:, 0, 2:4] = 4
    mirror = np.full_like(count, 80)
    full = y.astype(np.uint8) * 255
    mirror[1] = full[1]
    full[1] = 255 - full[1]
    full[2] = mirror[2]
    old = {"mirror": mirror, "full": full}
    new = {k: v.copy() for k, v in old.items()}
    # A change outside supervision must reach only the all-valid diagnostics.
    new["mirror"][0, 10, 10] = 79
    new["mirror"][0, 0, 2] = 215
    return origins, regions, y, fine, shared, old, new, count, new_count, {}


def image(a, **kw):
    buf = io.BytesIO()
    options = {"compression": "lzw", "tile": (128, 128), "metadata": None, **kw}
    tifffile.imwrite(buf, a, **options)
    return buf.getvalue()


class TestFragmentEval(unittest.TestCase):
    def test_irregular_ends(self):
        self.assertEqual(f.starts(128), [0])
        self.assertEqual(f.starts(192), [0, 64])
        self.assertEqual(f.starts(193), [0, 64, 65])
        for n in (128, 129, 192, 193, 255, 256, 3470, 6190):
            positions = np.arange(n)
            expected = sum(
                (positions >= p) & (positions < p + 128) for p in f.starts(n)
            )
            np.testing.assert_array_equal(f.axis_count(n), expected)
        self.assertEqual(f.starts(6190)[-2:], [6016, 6062])
        self.assertEqual(f.starts(3470)[-2:], [3328, 3342])
        self.assertEqual(len(f.starts(6190)) * len(f.starts(3470)), 5184)
        with self.assertRaises(ValueError):
            f.starts(127)

    def test_released_masks_and_prior_archive(self):
        data = f.support()
        origins, regions, y, fine, shared, old_count = data
        self.assertEqual(len(origins), 248)
        self.assertEqual(int((old_count == 0).sum()), 8192)
        self.assertFalse(np.any(shared & ~fine))
        self.assertEqual(int((fine & ~shared).sum()), 21432)
        self.assertEqual(int(y[fine & ~shared].sum()), 4632)
        self.assertEqual(
            [int(shared[regions == i].sum()) for i in range(1, 5)],
            [1188647, 268743, 1193903, 158045],
        )
        self.assertEqual(
            [int(fine[regions == i].sum()) for i in range(1, 5)],
            [1191448, 269183, 1208313, 161826],
        )
        rows, cols = map(f.axis_count, f.SHAPE)
        spans = np.stack(
            [np.outer(rows[r : r + 128], cols[c : c + 128]) for r, c in origins]
        )
        self.assertEqual(int((fine & (spans > old_count)).sum()), 251580)
        self.assertEqual(int((shared & (spans > old_count)).sum()), 249142)
        self.assertEqual(int((shared & (spans == 2)).sum()), 2375)
        self.assertEqual(set(np.unique(spans[fine])), {2, 4})
        old = f.previous(data)
        self.assertEqual(set(old), {"mirror", "full"})
        for x in old.values():
            self.assertFalse(x[old_count == 0].any())
        with (
            patch.object(f, "ARCHIVE", "0" * 64),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            f.previous(data)

    def test_tied_thresholds(self):
        audit = {"null": 0, "numeric": 0, "max_error": 0.0}
        y = np.array([1, 0, 1, 0, 0], bool)
        score = np.array([200, 200, 100, 100, 50], np.uint8)
        # Precision is 1/2 at both positive thresholds. Four wins including half ties.
        self.assertEqual(f.ranks(y, score, audit), {"ap": 0.5, "auroc": 4 / 6})
        self.assertEqual(f.ranks(y, score * 0, audit), {"ap": 0.4, "auroc": 0.5})
        for i in [[], [0, 2], [1, 3, 4]]:
            self.assertEqual(
                f.ranks(y[i], score[i], audit), {"ap": None, "auroc": None}
            )
        self.assertEqual((audit["numeric"], audit["null"]), (4, 6))
        with self.assertRaises(ValueError):
            f.ranks(y, score.astype(float), audit)

    def test_ties_against_explicit_pairs(self):
        rng = np.random.default_rng(9)
        audit = {"null": 0, "numeric": 0, "max_error": 0.0}
        for n in range(2, 25):
            y = rng.random(n) < 0.25
            y[:2] = [True, False]
            x = rng.integers(0, 5, n, dtype=np.uint8)
            scores = f.ranks(y, x, audit)
            ap = np.mean([y[x >= value].mean() for value in x[y]])
            auc = np.mean(
                [
                    1 if pos > neg else 0.5 if pos == neg else 0
                    for pos in x[y]
                    for neg in x[~y]
                ]
            )
            self.assertAlmostEqual(scores["ap"], ap)
            self.assertAlmostEqual(scores["auroc"], auc)

    def test_eligibility_case_counts_and_byte_changes(self):
        report = f.evaluate(*example())
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["fine"]["pooled"]["n"], 40)
        self.assertEqual(report["matched"]["pooled"]["n"], 32)
        self.assertEqual(report["fine_only"]["n"], 8)
        self.assertEqual(report["fine_only"]["positives"], 1)
        for name in ("fine", "matched"):
            row = report[name]
            self.assertEqual(row["added_context"]["n"], 16)
            self.assertEqual(
                [q["n"] for q in row["areas"]], [row["pooled"]["n"] // 4] * 4
            )
            for metric in ("ap", "auroc"):
                wins = row["within"]["native"][metric]
                self.assertEqual(
                    [wins[k] for k in ("wins", "ties", "losses", "undefined")],
                    [4, 1, 1, 2],
                )
                self.assertEqual(row["within_context"]["mirror"][metric]["ties"], 6)
            self.assertIsNone(row["fields"][0]["native"]["mirror"]["ap"])
        diff = report["changes"]
        self.assertEqual(diff["all_valid_same"]["mirror"]["one_byte"], 1)
        self.assertEqual(diff["fine_same"]["mirror"]["one_byte"], 0)
        self.assertEqual(diff["fine_added"]["mirror"]["max_abs"], 135)
        self.assertEqual(diff["fine_added"]["mirror"]["higher"], 1)

    def test_invalid_layout_support_and_score_inputs(self):
        for where in range(7):
            data = example()
            if where == 0:
                data[4][0, 1, 1] = True
            if where == 1:
                data[8][1, 0, 0] = 0
            if where == 2:
                data[8][0, 0, 1] = 2
            if where == 3:
                data[0][0] = data[0][1]
            if where == 4:
                data[6].pop("full")
            if where == 5:
                data[6]["mirror"] = data[6]["mirror"].astype("f4")
            if where == 6:
                data[1][:] = 2
            with self.subTest(where=where), self.assertRaises(ValueError):
                f.evaluate(*data)

    def test_single_page_orientation_and_edge_tiles(self):
        a = np.arange(131 * 130, dtype=np.uint8).reshape(131, 130)
        np.testing.assert_array_equal(f.raster(image(a), a.shape), a, strict=True)
        for data in (
            image(a.T),
            image(a.astype("u2")),
            image(a, compression=None),
            image(a, tile=None),
            image(a, extratags=[(274, "H", 1, 4, False)]),
            image(np.stack([a, a]), photometric="minisblack"),
        ):
            with self.assertRaises(ValueError):
                f.raster(data, a.shape)

    def test_packing_and_byte_comparison(self):
        origins, _, _, _, _, old, *_ = example()
        arrays = {"origins": np.asarray(origins, "<i4"), **old}
        raw = f.pack(arrays)
        self.assertEqual(f.pack(dict(reversed(list(arrays.items())))), raw)
        with np.load(io.BytesIO(raw), allow_pickle=False) as check:
            self.assertEqual(check.files, ["origins", "mirror", "full"])
            for name, x in arrays.items():
                np.testing.assert_array_equal(check[name], x, strict=True)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "metrics.json").write_text(
                json.dumps({"files": {"full.tif": {"pixels": "abc"}}})
            )
            with patch.object(f, "ROOT", root):
                f.verify(
                    {
                        "files": {
                            "full.tif": {"pixels": "abc", "sha256": "other-container"}
                        }
                    }
                )
                with self.assertRaisesRegex(ValueError, "Different decoded"):
                    f.verify({"files": {"full.tif": {"pixels": "xyz"}}})


if __name__ == "__main__":
    unittest.main()
