# SPDX-License-Identifier: MIT
"""Offline checks for the PHerc1667 spatial audit. No CT or class inputs."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

import clearance_audit as audit
import clearance_geometry as geom
import clearance_sources as src
from clearance_witness import phases


class Geometry(unittest.TestCase):
    def test_exact_pruning(self):
        rng = np.random.default_rng(931)
        for n, m in ((1, 1), (234, 289), (850, 130), (521, 2)):
            x = rng.normal(size=(n, 3))
            y = rng.normal(size=(m, 3)) + 100
            for clustered in (False, True):
                if clustered:
                    y[-1] = x[-1]
                i, j, d = geom.nearest(x, cKDTree(y))
                ref = cdist(x, y)
                self.assertAlmostEqual(d, ref.min(), places=10)
                self.assertAlmostEqual(d, ref[i, j], places=10)
        with self.assertRaises(ValueError):
            geom.nearest(np.zeros((0, 3)), cKDTree(y))

    def test_control_bounds(self):
        for origin in (0, 128, 256, 384, 512, 640, 768):
            for h in (0, 127):
                s, _ = geom.bounds((origin, 0), h, (895, 320))
                pixels = np.arange(max(0, origin - h), min(895, origin + 128 + h))
                t = (pixels + 0.5) / 5
                self.assertEqual(s.start, max(0, int(np.floor(t.min())) - 2))
                self.assertEqual(s.stop, min(179, int(np.ceil(t.max())) + 3))

    def test_bilinear_order_phase_and_invalid_corners(self):
        rc = np.argwhere(np.ones((5, 8), bool)).astype("<i2")
        r, c = rc.T
        a = np.column_stack((c * 9 + 1, r * 3 + 2, r + c + 7)).astype("f4")
        table = (rc, a)
        p = np.array([[6, 17], [11, 19]])
        for pair, xyz in zip(p, geom.coordinates(table, p), strict=True):
            u, v = (pair + 0.5) / 5
            np.testing.assert_allclose(xyz, [v * 9 + 1, u * 3 + 2, u + v + 7])
            np.testing.assert_allclose(xyz, phases(table, pair)[0])
        with self.assertRaises(ValueError):
            geom.lookup(table, [3, 9])
        a[(r == 1) & (c == 3)] = -1
        with self.assertRaises(ValueError):
            geom.coordinates(table, p)
        with self.assertRaises(ValueError):
            phases(table, p[0])

    def test_quad_movement_and_holes(self):
        xyz = np.array([[[4, 2, 7], [7, 2, 7]], [[4, 6, 7], [7, 6, 7]]], float)
        ok = np.ones((2, 2), bool)
        self.assertAlmostEqual(geom.diameter(xyz, ok), 5 * src.PITCH)
        ok[0, 1] = False
        self.assertEqual(geom.diameter(xyz, ok), 0)
        self.assertEqual(geom.lower_bound(2, 3, 4), (0.0, 0.0))
        a, b = geom.lower_bound(600, 80, 20)
        self.assertEqual(a, 500)
        self.assertAlmostEqual(b, 500 - 120 * src.PITCH)

    def test_strict_screen(self):
        context = {
            "missing": 0,
            "dist": {q: {"depth_lower": 250.01} for q in src.SURFACES},
        }
        self.assertTrue(audit.strict(context))
        self.assertFalse(audit.strict({**context, "missing": 1}))
        context["dist"]["w018"]["depth_lower"] = 250.0
        self.assertFalse(audit.strict(context))
        del context["dist"]["w013"]
        with self.assertRaises(ValueError):
            audit.strict(context)


class Evidence(unittest.TestCase):
    def test_complete_offline_replay(self):
        with patch("requests.Session.request", side_effect=AssertionError("network")):
            checked = audit.run()
        self.assertEqual(checked, json.loads(src.released("summary.json")))
        self.assertEqual(checked["pairs"], 2004)
        self.assertEqual(checked["training_blocks"], 58880)
        self.assertEqual(checked["potential_blocks"], 2546)
        got = [
            (v["fields"], v["joint"], v["strict_fields"], v["strict_centers"])
            for v in checked["cases"].values()
        ]
        self.assertEqual(
            got,
            [(52, 589349, 18, 233005), (42, 401932, 0, 0), (73, 594493, 16, 186305)],
        )
        with np.load(BytesIO(src.released("masks.npz")), allow_pickle=False) as z:
            self.assertEqual(
                set(z.files),
                {q + "_" + n for q in src.CASES for n in ("origins", "mask", "strict")},
            )
        with self.assertRaises(ValueError):
            audit.cohort("w029")

    def test_unsigned_or_missing_cache_never_triggers_fetch(self):
        with (
            TemporaryDirectory() as scratch,
            patch("requests.Session.request", side_effect=AssertionError("network")),
        ):
            p = Path(scratch)
            r, c, _ = src.sources()["w023"]["training"]["presence"][0]
            with self.assertRaisesRegex(ValueError, "Missing cached"):
                src.presence(p, "w023", r, c)
            with self.assertRaisesRegex(ValueError, "Outside historical"):
                src.presence(p, "w023", 0, 0, fetch=True)
            (p / "presence").mkdir()
            (p / "presence" / f"w023-{r}-{c}.blosc").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                src.presence(p, "w023", r, c, fetch=True)
            with self.assertRaises(ValueError):
                audit.run(fetch=True)

    def test_changed_ledger(self):
        train = deepcopy(src.sources()["w029"]["training"])
        train["potential"].append(train["potential"][-1])
        with self.assertRaises(ValueError):
            src.validate_ledger(train)
        train["potential"].pop()
        train["all"] -= 1
        with self.assertRaises(ValueError):
            src.validate_ledger(train)

    def test_directory_integrity(self):
        session = Mock()
        ledger = {
            "dates": ["2026-08-18"],
            "shape": [128, 195],
            "potential": [[0, 128, "b"]],
            "all": 2,
            "directory": "https://example.invalid/case",
            "zero_xet": "a",
        }
        entry = {"path": "0.0.0", "uploadedAt": "2026-08-18", "xetHash": "a"}
        second = {**entry, "path": "0.0.1", "xetHash": "b"}
        response = session.get.return_value
        response.links = {}
        response.json.return_value = [entry, second]
        src.check_directory(session, ledger)
        for values in ([entry], [entry, entry], [entry, dict(second, xetHash="a")]):
            response.json.return_value = values
            with self.assertRaises(ValueError):
                src.check_directory(session, ledger)
        response.json.return_value = [entry]
        response.links = {"next": {"url": "https://example.invalid/other"}}
        with self.assertRaises(ValueError):
            src.check_directory(session, ledger)


if __name__ == "__main__":
    unittest.main()
