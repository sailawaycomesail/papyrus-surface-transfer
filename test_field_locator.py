# SPDX-License-Identifier: MIT
import base64
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from field_locator import (
    RESULTS,
    bit,
    box,
    centers,
    choose,
    details,
    fits,
    locate,
    main,
)
from field_project import read
from inspect_surface import classify
from locator_requests import draw
from locator_native import first
from locator_view import lines, pack, surface


def plane(n=11):
    r, c = np.mgrid[:n, :n]
    pts = np.stack([c + 80, r + 70, r + c + 100], axis=2).astype("f4")
    flags = np.full((n, n), 15, dtype=np.uint8)
    return pts, flags


class Decisions(unittest.TestCase):
    def test_full_ring_and_interior(self):
        for n, k in [(7, 2), (9, 3), (11, 4)]:
            xyz, flags = plane(n)
            a = centers(xyz, flags, classify(xyz, flags), [200] * 3)
            self.assertEqual(choose(a, [2, 2]), [k, k + 1, k + 1])
            self.assertIsNone(choose(a, [1, 2]))
            self.assertIsNone(choose(a, [2, 2], exact=True))
            self.assertEqual(
                choose(a, [5, 5], exact=True), [4, 5, 5] if n == 11 else None
            )

    def test_incomplete_ring(self):
        xyz, flags = plane()
        flags[0, 0] = 7
        a = centers(xyz, flags, classify(xyz, flags), [200] * 3)
        self.assertEqual(choose(a, [5, 5]), [3, 5, 5])
        self.assertIsNone(choose(a, [0, 0]))
        self.assertIsNone(choose(a, [5, 5], exact=True))

    def test_order_then_ties(self):
        mask = np.full((17, 17), 15, dtype="u1")
        mask[8, 8] |= bit(3)
        for i, j in [(9, 9), (9, 7), (7, 7), (7, 9)]:
            mask[i, j] |= bit(4)
        self.assertEqual(choose(mask, [8, 8]), [4, 7, 7])
        mask[8, 9] |= bit(4)
        self.assertEqual(choose(mask, [8, 8]), [4, 8, 9])
        mask[8, 8] = 0
        self.assertIsNone(choose(mask, [8, 8]))

    def test_high_and_low_bounds(self):
        lo, size = box(np.array([24, 24, 24]), np.array([39, 39, 39]))
        np.testing.assert_array_equal(lo, [0] * 3)
        np.testing.assert_array_equal(size, [64] * 3)
        self.assertTrue(fits(lo, size, [64] * 3))
        self.assertFalse(fits(lo, size, [64, 64, 63]))
        self.assertFalse(fits(lo - 1, size, [640] * 3))
        xyz, flags = plane()
        a = centers(xyz, flags, classify(xyz, flags), [102, 200, 200])
        self.assertIsNone(choose(a, [5, 5]))

    def test_out_of_bounds(self):
        for q in [[-1, 0], [5, 1], [2.1, 1], [True, 1], [3]]:
            with self.assertRaises(ValueError):
                choose(np.zeros((5, 5), dtype="u1"), q)

    def test_retained(self):
        for k, dr, dc in itertools.product((2, 3, 4), range(-6, 7), range(-6, 7)):
            data = details([10, 10], [k, 10 + dr, 10 + dc])
            common = sum(
                abs(i - dr) <= k and abs(j - dc) <= k
                for i, j in itertools.product(range(-4, 5), repeat=2)
            )
            self.assertEqual(data["retained_of_81"], common)
            self.assertEqual(data["requested_local_rc"], [k - dr, k - dc])

    def test_sampler(self):
        available = np.ones((2, 3), dtype=bool)
        available[1, 2] = False
        sample = list(draw("a", "b", "hole", available, 40))
        self.assertEqual(sorted(sample), np.argwhere(available).tolist())
        self.assertEqual(sample[:2], list(draw("a", "b", "hole", available, 2)))


class Workflow(unittest.TestCase):
    def test_offline(self):
        case = read(RESULTS / "native.json")["cases"][0]
        args = [case["sample"], case["segment"], *map(str, case["requested_rc"])]
        with patch("field_locator.build") as build, redirect_stdout(StringIO()) as f:
            main(args)
            self.assertEqual(json.loads(f.getvalue())["choice"], [4, 25, 19])
            with self.assertRaises(SystemExit) as e:
                main([*args, "--exact"])
            self.assertEqual(e.exception.code, 1)
            build.assert_not_called()

    def test_no_silent_acceptance(self):
        args = ["PHerc0009B", "20250510172639", "25", "18"]
        with (
            TemporaryDirectory() as tmp,
            patch("field_locator.build") as build,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            child = Path(tmp) / "new"
            opts = ["--out", str(child), "--cache", str(Path(tmp) / "cache"), "--fetch"]
            for extra in [
                opts,
                opts + ["--accept", "4", "25", "18"],
                ["--fetch"],
                opts + ["--accept", "4", "25", "19", "--cache", str(child)],
            ]:
                with self.assertRaises(SystemExit):
                    main(args + extra)
                self.assertFalse(child.exists())
            build.assert_not_called()

    def test_probes(self):
        cases = read(RESULTS / "native.json")["cases"]
        self.assertEqual(len(first()), 5)
        for d in cases:
            s = d["sample"]
            seg, q, pick = first()[s]
            self.assertEqual(pick, d["choice"])
            self.assertNotEqual(q, pick[1:])
            self.assertTrue(locate(s, seg, q).items() <= d.items())
            self.assertEqual(d["controls"], d["nonzero_controls"])

    def test_counts_and_pairing(self):
        s = read(RESULTS / "study.json")
        self.assertEqual(s["supported"]["n"], 3008)
        self.assertEqual(s["negative"]["n"], 1304)
        self.assertEqual(s["negative"]["methods"]["locator"]["no_square"], 1304)
        self.assertEqual(
            s["supported"]["vs_locator"]["nearest"],
            {"both": 2309, "prior_only": 23, "locator_only": 291, "neither": 385},
        )
        rows = read(RESULTS / "outcomes.json")["rows"]
        roster = read(RESULTS / "requests.json")["rows"]
        self.assertEqual(len(rows), 94)
        for row, orig in zip(rows, roster, strict=True):
            self.assertEqual([v["q"] for v in row["records"]], orig["queries"])
            for v in row["records"]:
                if v["locator"]:
                    p, status = v["locator"]
                    self.assertEqual(v["flags"], 15)
                    self.assertEqual(status, "OK")
                    self.assertLess(max(map(abs, details(v["q"], p)["shift_rc"])), p[0])


class Previews(unittest.TestCase):
    def test_runs(self):
        a = np.repeat(np.array([0, 15, 127], dtype="u1"), [1, 128, 16384])
        self.assertEqual(
            base64.b64decode(pack(a)), bytes([0, 1, 15, 128, 1, 127, 128, 128, 1])
        )

    def test_cut(self):
        xyz, _ = plane(3)
        points = xyz.astype(float)
        z = 101.25
        cut = lines(points, z)
        self.assertGreater(len(cut), 1)
        for line in cut:
            for c, r, x, y in line:
                self.assertAlmostEqual(c + r, z - 100)
                self.assertAlmostEqual(c + 80, x)
                self.assertAlmostEqual(r + 70, y)
        dense = surface(points, 4)
        np.testing.assert_array_equal(dense[::4, ::4], xyz)
        np.testing.assert_array_equal(dense[..., 2], dense[..., 0] + dense[..., 1] - 50)

    def test_nonplanar(self):
        xyz, _ = plane(2)
        xyz[1, 0, 2] += 12
        raster = surface(xyz, 2)
        np.testing.assert_array_equal(raster[1, 1], (xyz[0, 0] + xyz[1, 1]) / 2)
        self.assertEqual(lines(xyz.astype(float), 300), [])


if __name__ == "__main__":
    unittest.main()
