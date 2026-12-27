# SPDX-License-Identifier: MIT
"""Small offline exercises for the registered comparison and its TIFF outputs."""

import itertools
import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

import camera_compare as cc
import camera_output as co


class Ranking(unittest.TestCase):
    def test_short_ties_against_direct_definition(self):
        for v in itertools.product([0.0, 0.5, 1.0], repeat=5):
            pos, neg = np.array(v[:2]), np.array(v[2:])
            au = sum(float(x > y) + 0.5 * float(x == y) for x in pos for y in neg) / 6
            ap = float(
                np.mean([np.sum(pos >= x) / np.sum(np.array(v) >= x) for x in pos])
            )
            actual = cc.rank(pos, neg)
            self.assertAlmostEqual(actual["auc"], au, places=14)
            self.assertAlmostEqual(actual["ap"], ap, places=14)

    def test_zero_rank_or_no_class(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 1.0])
        self.assertEqual(cc.rank(a, b), {"ap": 0.5, "auc": 0.0})
        self.assertEqual(cc.rank(a, b[:0]), {"ap": None, "auc": None})

    def test_large_fractional_ranks(self):
        p = np.zeros(2001, np.float32)
        n = np.ones(100003, np.float32)
        n[::7] = 0
        self.assertEqual(cc.rank(p, n)["auc"], 0.5 * len(n[::7]) / len(n))

    def test_shared_support_and_mask(self):
        a = np.array([[1.0, 0.0, np.nan, 1.0, np.nan, 0.0, 0.0]])
        b = np.array([[0.0, 1.0, 1.0, np.nan, np.nan, 0.0, 0.0]])
        ink = np.array([[1, 0, 1, 0, 1, 1, 0]], bool)
        no = ~ink
        no[0, 6] = False
        mask = np.ones_like(ink)
        mask[0, 5] = False
        d = cc.compare(a, b, ink, no, mask_b=mask)
        self.assertEqual(d["common"]["n"], 2)
        self.assertEqual(d["common"]["delta_auc"], -1)
        self.assertEqual(d["common"]["delta_ap"], -0.5)
        self.assertEqual(d["coverage"]["eligible"]["n"], 6)
        self.assertEqual(
            d["coverage"]["excluded"], {"positive": 3, "negative": 1, "n": 4}
        )
        self.assertEqual(d["coverage"]["missing_both"]["positive"], 1)
        self.assertEqual(d["coverage"]["missing_a"]["n"], 2)

    def test_reject_missing_class_or_bad_scores(self):
        z = np.array([[0.0, 1.0]])
        y = z.astype(bool)
        for x in [
            np.array([[0.0, e]]) for e in [np.nan, np.inf, -np.inf, 1.01, -0.001]
        ]:
            with self.assertRaises(ValueError):
                cc.compare(z, x, y, ~y)
        with self.assertRaises(ValueError):
            cc.compare(z, z, y, y)
        with self.assertRaises(ValueError):
            cc.compare(z, z, y, ~y, mask_b=y[:, :1])
        with self.assertRaises(ValueError):
            cc.compare(z, z, y, ~y, mask_a=z)

    def test_explicit_offsets_and_boundaries(self):
        y, x = np.indices((32, 28))
        ink = (x + 3 * y) % 5 == 0
        no = (x + 3 * y) % 5 == 1
        a = (x + 100 * y) / 4000.0
        b = (1.0 - a).copy()
        b[10, 17] = np.nan
        d = cc.compare(a, b, ink, no, details=True)
        cells = [
            (r, c)
            for r, c in zip(*np.nonzero(ink | no), strict=True)
            if all(
                0 <= r + i < 32 and 0 <= c + j < 28 and (r + i, c + j) != (10, 17)
                for i, j in cc.OFFSETS
            )
        ]
        self.assertGreater(len(cells), 5)
        self.assertEqual(len(d["shift"]), 9)
        for t in d["shift"]:
            i, j = t["dy"], t["dx"]
            self.assertEqual(t["scores"]["n"], len(cells))
            for nm, m in [("a", a), ("b", b)]:
                classes = [
                    np.array([m[r + i, c + j] for r, c in cells if mask[r, c]])
                    for mask in [ink, no]
                ]
                self.assertEqual(t["scores"][nm], cc.rank(*classes))
        self.assertEqual(len(d["omissions"]), 16)
        self.assertEqual(sum(t["dropped"] for t in d["omissions"]), d["common"]["n"])
        self.assertEqual(len(json.dumps(d, allow_nan=False)) > 0, True)

    def test_tiny_diagnostics_have_null(self):
        a = np.array([[1.0, 0.0]])
        y = a.astype(bool)
        d = cc.compare(a, a, y, ~y, details=True)
        self.assertIsNone(d["shift"][0]["scores"]["delta_auc"])
        self.assertIsNone(d["omissions"][0]["scores"]["delta_ap"])

    def test_demo_runs_offline(self):
        with patch.object(cc, "urlopen", side_effect=AssertionError):
            self.assertEqual(cc.run(["demo"])["common"]["n"], 6)


class Files(unittest.TestCase):
    def setUp(self):
        self.home = TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.d = Path(self.home.name)
        q = patch.object(cc, "SHAPE", (4, 5))
        q.start()
        self.addCleanup(q.stop)
        self.arr = np.linspace(0, 1, 20, dtype=np.float32).reshape(4, 5)

    def test_decode_and_compare_raw(self):
        z = self.arr
        z[2, 1] = np.nan
        for name in ["a.tif", "b.npy"]:
            p = self.d / name
            co.write_map(p, z)
            decoded, digest = cc.load_file(p)
            np.testing.assert_array_equal(decoded, z)
            self.assertEqual(digest, cc.sha(p.read_bytes()))
            before = p.read_bytes()
            with self.assertRaises(FileExistsError):
                co.write_map(p, 1 - z)
            self.assertEqual(p.read_bytes(), before)

    def test_binary_support(self):
        p = self.d / "m.tif"
        a = np.zeros((4, 5), np.uint8)
        a[:, 0] = 255
        co.write_map(p, a)
        self.assertEqual(cc.load_file(p, True)[0].sum(), 4)
        with self.assertRaises(ValueError):
            cc.load_file(p)
        a[0, 0] = 12
        np.save(self.d / "bad.npy", a)
        with self.assertRaises(ValueError):
            cc.load_file(self.d / "bad.npy", True)

    def test_wrong_metadata(self):
        p = self.d / "b.tif"
        for extra in [
            {"photometric": "miniswhite"},
            {"extratags": [(274, "H", 1, 4, False)]},
        ]:
            tifffile.imwrite(p, self.arr, metadata=None, **extra)
            with self.assertRaises(ValueError):
                cc.load_file(p)
        tifffile.imwrite(
            p, np.stack([self.arr] * 2), metadata=None, photometric="minisblack"
        )
        with self.assertRaises(ValueError):
            cc.load_file(p)

    def test_npy_shape_objects_and_trailing_bytes(self):
        p = self.d / "b.npy"
        for x in [
            self.arr.T,
            self.arr.astype(object),
            self.arr.astype(np.float16),
            self.arr.astype(np.uint16),
        ]:
            np.save(p, x)
            with self.assertRaises(ValueError):
                cc.load_file(p)
        np.save(p, self.arr)
        with p.open("ab") as f:
            f.write(b" ")
        with self.assertRaises(ValueError):
            cc.load_file(p)

    def test_mask_hash_enforced(self):
        blob = BytesIO()
        Image.fromarray(np.zeros((4, 5), np.uint8)).save(blob, format="PNG")
        (self.d / "truth_ink.png").write_bytes(blob.getvalue())
        with self.assertRaisesRegex(ValueError, "pinned"):
            cc.reference(self.d)

    def test_no_unchecked_download(self):
        bad = BytesIO(b"no labels")
        bad.geturl = lambda: (
            f"https://raw.githubusercontent.com/{cc.REPO}/{cc.COMMIT}/data/truth_ink.png"
        )
        with (
            patch.object(cc, "urlopen", return_value=bad),
            self.assertRaisesRegex(ValueError, "Unexpected contents"),
        ):
            cc.fetch(self.d / "new")
        self.assertFalse((self.d / "new").exists())
        with (
            patch.object(cc, "urlopen", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            cc.fetch(self.d)

    def test_full_export(self):
        z = self.arr.copy()
        z[0, 1] = np.nan
        maps = {k + s: z for k in co.ORDERS for s in co.VIEWS}
        maps.update(valid=np.isfinite(z), count=np.isfinite(z).astype("u1"))
        out = self.d / "research"
        self.assertEqual(len(co.save(maps, out)), 14)
        with self.assertRaises(FileExistsError):
            co.save(maps, out)
        self.assertTrue(np.isnan(tifffile.imread(out / "forward.tif")[0, 1]))
        self.assertEqual(tifffile.imread(out / "valid.tif")[0, 1], 0)
        with self.assertRaises(ValueError):
            co.upstream(maps, self.d / "bulk", np.ones(z.shape, bool))
        self.assertFalse((self.d / "bulk").exists())
        self.assertEqual(len(co.upstream(maps, self.d / "bulk", maps["valid"])), 2)
        self.assertEqual(np.load(self.d / "bulk/forward.npy")[0, 1], 0)

    def test_cli_missing_and_uneven_coverage(self):
        a, b = self.arr, 1 - self.arr
        b[0, 1] = np.nan
        mask = np.ones_like(a, bool)
        mask[-1, -1] = False
        ink = a > 0.5
        for name, array in [("a", a), ("b", b), ("support", mask)]:
            np.save(self.d / (name + ".npy"), array)
        with patch.object(cc, "reference", return_value=(ink, ~ink, np.ones_like(ink))):
            r = cc.run(
                [
                    "compare",
                    str(self.d),
                    str(self.d / "a.npy"),
                    str(self.d / "b.npy"),
                    "--mask-a",
                    str(self.d / "support.npy"),
                ]
            )
        self.assertEqual(r["common"]["n"], 18)
        self.assertEqual(r["common"]["delta_auc"], -1.0)
        self.assertNotIn(str(self.d), json.dumps(r))


if __name__ == "__main__":
    unittest.main()
