# SPDX-License-Identifier: MIT
"""Local ranking, placement and packaging tests. No model, GPU or network."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib

import numpy as np
import tifffile

import w023_eval as e
import w023_predict as pred
import w023_source as s
import w023_view as view


class Ranking(unittest.TestCase):
    def test_cutoff_tie(self):
        # Take both ranks among 20. One positive heads the list, then
        # one of three tied candidates is positive, so precision is 2/3.
        truth = np.zeros(20, bool)
        truth[[0, 2]] = True
        score = np.array([255, 11, 11, 11] + [0] * 16, np.uint8)
        g = e.measures(truth, score)
        self.assertAlmostEqual(g["top_tenth"], 2 / 3)
        self.assertAlmostEqual(g["ap"], 0.75)
        self.assertAlmostEqual(g["auroc"], 35 / 36)
        self.assertEqual(g, e.measures(truth[::-1], score[::-1]))
        self.assertEqual(g, e.measures(truth, score.astype(np.float32)))

    def test_all_tied_and_one_class(self):
        y = np.array([0, 0, 0, 1, 1], bool)
        x = np.ones(5, np.float32)
        self.assertEqual(e.measures(y, x), {"top_tenth": 0.4, "ap": 0.4, "auroc": 0.5})
        for label in [True, False]:
            result = e.measures(np.full(5, label), x)
            self.assertEqual(
                result, {"ap": None, "auroc": None, "top_tenth": float(label)}
            )
        for bad in (
            np.full(5, np.nan, np.float32),
            x.astype(float),
            x[:4],
            np.ma.array(x),
        ):
            with self.assertRaises(ValueError):
                e.measures(y, bad)

    def test_each_field_has_its_own_truth(self):
        y = np.array([[[1, 0, 1]], [[0, 1, 0]], [[0, 0, 1]]], bool)
        mask = np.ones_like(y)
        mask[:, :, -1] = False
        screen = np.array([True, False, False])
        p = np.repeat(np.array([[[3, 0, 4]]], np.uint8), 3, axis=0)
        origins = np.array([[0, 0], [128, 0], [256, 0]], np.int32)
        scores = {"mirror": p, "diagonal": 4 - p, "candidate": p.copy()}
        r = e.grade(y, origins, mask, screen, scores)
        self.assertEqual([f["ap_change"] for f in r["fields"]], [-0.5, 0.5, None])
        self.assertEqual([f["marked"] for f in r["fields"]], [1, 1, 0])
        self.assertEqual(
            r["mixed"],
            {
                "wins": 1,
                "losses": 1,
                "ties": 0,
                "undefined": 1,
                "mean": 0.0,
                "median": 0.0,
            },
        )
        self.assertEqual(r["candidate_mixed"]["ties"], 2)
        self.assertEqual(r["clearance"]["n"], 2)
        self.assertEqual(r["remaining"]["n"], 4)
        self.assertEqual(r["all"]["marked"], 2)
        with self.assertRaises(ValueError):
            e.grade(y[:1], origins, mask, screen, scores)


class Placement(unittest.TestCase):
    def test_partial_overlap(self):
        result = np.zeros((3, 4), np.uint8)
        block = np.arange(1, 13).reshape(3, 4)
        s.intersect_block(result, block, (6, 12), (7, 14))
        s.intersect_block(result, block, (9, 17), (7, 14))
        s.intersect_block(result, block, (7, 18), (7, 14))
        np.testing.assert_array_equal(
            result, [[7, 8, 0, 0], [11, 12, 0, 0], [0, 0, 0, 1]]
        )

    def test_original_window_lattice(self):
        local = pred.windows(pred.SHAPE[1:], pred.ROI[:2], pred.SIZE)
        a, b = pred.CROP
        self.assertEqual(
            [(r + a, c + b) for r, c in local],
            pred.windows(pred.PARENT, pred.TOP, pred.SIZE),
        )
        self.assertEqual(len(local), 285)
        np.testing.assert_array_equal(local, pred.source()["coords"])
        for mode in pred.MODES:
            self.assertEqual(
                sum(
                    len(pred.views(mode, (r + a) // 64, (c + b) // 64))
                    for r, c in local
                ),
                pred.COST[mode],
            )
        with self.assertRaises(ValueError):
            pred.render(np.zeros((1, 8, 128, 128), np.float32), local, None)

    def test_alternate_tiff_and_invalid_values(self):
        with TemporaryDirectory() as folder:
            arr = np.zeros(pred.SIZE, np.float32)
            arr[5, 168] = 0.75
            tif = Path(folder) / "alternate.tif"
            tifffile.imwrite(tif, arr, photometric="minisblack", metadata=None)
            np.testing.assert_array_equal(e.candidate(tif), arr)
            tifffile.imwrite(
                tif,
                arr,
                photometric="minisblack",
                metadata=None,
                extratags=[(274, "H", 1, 4, False)],
            )
            with self.assertRaises(ValueError):
                e.candidate(tif)
            p = Path(folder) / "other.npy"
            arr[5, 168] = np.nan
            for bad in (
                arr,
                arr.T,
                arr.astype(np.float64),
                np.zeros((1, 1), np.float32),
            ):
                np.save(p, bad, allow_pickle=False)
                with self.assertRaises(ValueError):
                    e.candidate(p)
            with self.assertRaises(ValueError):
                s.new_file(p)
            with self.assertRaises(ValueError):
                pred.pinned(p, "0" * 64)


class PublishedResults(unittest.TestCase):
    def test_unchanged_support_and_bytes(self):
        data = e.read_maps()
        data["valid"][0, 0] = False
        with self.assertRaises(ValueError):
            pred.validate_maps(data)
        data["valid"][0, 0] = True
        data["mirror_byte"][0, 0] ^= 1
        with self.assertRaises(ValueError):
            pred.validate_maps(data)

    def test_masked_display(self):
        meta, packed = view.payload()
        fields = np.frombuffer(
            zlib.decompress(base64.b64decode(packed, validate=True)), np.uint8
        ).reshape(52, 8, 128, 128)
        origins, mask, flags = s.roster()
        np.testing.assert_array_equal(fields[:, -1], mask)
        self.assertFalse(fields.transpose(0, 2, 3, 1)[~mask].any())
        self.assertEqual(np.count_nonzero(fields[:, -2]), 122060)
        self.assertEqual(meta["keys"], ["ct", *pred.MODES, "marks", "mask"])
        self.assertEqual(
            [f["origin"] for f in meta["report"]["fields"]], origins.tolist()
        )
        self.assertEqual(
            [f["strict"] for f in meta["report"]["fields"]], flags.tolist()
        )

    def test_complete_regrade(self):
        report = e.run()
        self.assertEqual(report, json.loads((pred.ROOT / "grade.json").read_bytes()))
        self.assertEqual(report["byte"]["mixed"]["losses"], 12)
        self.assertEqual(report["byte"]["clearance"]["n"], 233005)
        self.assertEqual(report["byte"]["remaining"]["n"], 356344)
        self.assertEqual(report["float32"]["all"]["n"], 589349)


if __name__ == "__main__":
    unittest.main()
