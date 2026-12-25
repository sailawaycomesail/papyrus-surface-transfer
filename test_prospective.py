"""Offline checks of sampling, two-way matches, archive integrity and published rates."""

import base64
import json
import unittest
from collections import Counter
from copy import deepcopy
from io import BytesIO

import numpy as np
from coverage_gallery import DEST, SIDE, TEMPLATE, cross_sections, pack
from coverage_measure import match_both, surface
from coverage_plan import (
    EXCLUSIONS,
    MASKS,
    PREVIOUS_FIELD,
    PREVIOUS_LANDMARKS,
    ROOT,
    SAMPLES,
    check_plan,
    chunks,
    path_for,
    verify_freeze,
)
from coverage_score import REPORT, check_quality, full_report, policy
from field_test import prior_centers
from mesh import PAIRS, RESULTS
from PIL import Image
from scipy.spatial import cKDTree
from selected_support import load_mask, read
from transfer import mapping


class FreshWindows(unittest.TestCase):
    def test_verified_inputs(self):
        verify_freeze()
        prior = read(EXCLUSIONS)
        index = read(MASKS)["samples"]
        totals = Counter()
        grids = 0
        for name in SAMPLES:
            doc = read(path_for(name))
            check_plan(name, doc)
            rows = doc["sites"]
            old = read(RESULTS / "validation" / (name + "-plan.json"))["sites"]
            earlier = {block for site in old for block in chunks(site["block_zyx"])}
            confirmed = {tuple(k) for k in prior[name]}
            self.assertTrue(earlier <= confirmed)
            footprint = [block for row in rows for block in chunks(row["block_zyx"])]
            self.assertFalse(set(footprint) & confirmed)
            self.assertEqual(len(footprint), len(set(footprint)))
            centers = np.array([r["block_zyx"][::-1] for r in rows]) * 64 + 31.5
            field = np.array([r["block_zyx"][::-1] for r in old]) * 64 + 31.5
            self.assertGreater(cKDTree(field).query(centers)[0].min(), PREVIOUS_FIELD)
            self.assertGreaterEqual(
                cKDTree(centers).query(centers, k=2)[0][:, 1].min(), 128
            )
            reg, _, f = mapping(name)
            landmarks = (
                prior_centers(name)
                if name in PAIRS
                else [p["old_xyz"] for p in reg["points"]]
            )
            self.assertGreater(
                cKDTree(landmarks).query(centers)[0].min(), PREVIOUS_LANDMARKS
            )
            xyz = np.array([r["source"] for r in rows])
            dest = np.array([r["selected"] for r in rows])
            np.testing.assert_allclose(f(xyz), dest, atol=0.002, rtol=0)
            seen = {r["segment"] for r in rows if r["arm"] == "primary"}
            self.assertEqual(seen, {r["segment"] for r in index[name]["grids"]})
            grids += len(seen)
            totals.update(r["arm"] for r in rows)
        self.assertEqual(grids, 94)
        self.assertEqual(totals["primary"], 2215)
        self.assertEqual(sum(totals.values()), 2873)
        self.assertEqual(
            sum(map(len, read(ROOT / "possible-blank.json").values())), 334
        )

    def test_thresholds_and_round_trip(self):
        a = np.random.default_rng(71).integers(0, 256, (192, 64, 64), dtype="u1")
        delta = np.array([22, -4, 5])
        b = np.roll(a, delta, (0, 1, 2))
        result = match_both(a, b)
        self.assertTrue(result["reciprocal"])
        self.assertLess(result["closure"], 0.1)
        np.testing.assert_allclose(result["delta_xyz"], delta[::-1], atol=0.02, rtol=0)
        self.assertFalse(match_both(a, np.zeros_like(b))["forward"])
        self.assertFalse(match_both(a, np.roll(a, 12, axis=2))["forward"])
        self.assertRaises(ValueError, match_both, a[:64], b)

    def test_gate_rejects_inconsistent_flags(self):
        records = read(ROOT / "PHerc1447-ct.json")["observations"]
        record = deepcopy(records[146])
        self.assertTrue(record["forward"])
        self.assertFalse(record["reciprocal"])
        self.assertGreater(record["closure"], 6)
        record["reciprocal"] = True
        center = np.zeros(3)
        predicted = np.array(record["delta_xyz"]) + [record["error"], 0, 0]
        with self.assertRaisesRegex(ValueError, "Invalid reciprocal"):
            check_quality(record, predicted, center)

    def test_masks(self):
        hist = np.zeros(16, dtype=int)
        for data in read(MASKS)["samples"].values():
            for g in data["grids"]:
                hist += np.bincount(load_mask(g).ravel(), minlength=16)
        for name, expected in [
            ("all", 7496586),
            ("strict", 6586167),
            ("signal", 7347412),
            ("hull", 6595147),
        ]:
            self.assertEqual(
                sum(n for k, n in enumerate(hist) if policy(k, name)), expected
            )
        self.assertFalse(policy(13, "strict"))
        self.assertTrue(policy(13, "signal"))

    def test_uv_convention_and_crops(self):
        rr, cc = np.indices((7, 7))
        xyz = np.stack((20 * cc, 20 * rr, rr * 0 + 33), axis=-1).astype("f")
        points = surface(xyz, (3, 3), [0.05, 0.05])
        np.testing.assert_allclose(points[0, 0], [51, 51, 33])
        np.testing.assert_allclose(points[-1, -1], [69, 69, 33])
        xyz[2, 2] = -1
        self.assertIsNone(surface(xyz, (3, 3), [0.05, 0.05]))
        a = np.broadcast_to(np.arange(192, dtype="u1")[:, None, None], (192, 64, 64))
        site = dict(block_zyx=[1, 0, 0], source=[30, 30, 90], selected=[31, 31, 110])
        images = cross_sections(site, a, a)
        self.assertEqual(images[:, :, 18, 18].tolist(), [[90, 90, 110]] * 2)
        self.assertTrue((images[0, 0] == 90).all())
        self.assertEqual(images[1, 0, :, 0].tolist(), list(range(72, 109)))
        with Image.open(BytesIO(base64.b64decode(pack(images)))) as im:
            self.assertEqual(im.size, (3 * SIDE, 2 * SIDE))
            np.testing.assert_array_equal(np.array(im)[SIDE:, 2 * SIDE :], images[1, 2])

    def test_summary_matches_measurements(self):
        report = full_report()

        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k, v in a.items():
                    compare(v, b[k])
            elif isinstance(a, float):
                self.assertAlmostEqual(a, b, places=6)
            else:
                self.assertEqual(a, b)

        compare(report, read(REPORT))
        for row in report["overall"]["primary"].values():
            self.assertEqual(row["sites"], row["supported"] + row["unsupported"])
            self.assertEqual(
                row["reciprocal"]["n"] - row["reciprocal"]["over_two"], row["supported"]
            )
        self.assertEqual(
            report["samples"]["PHerc1447"]["primary"]["strict"]["supported"], 279
        )

    def test_gallery_contains_every_case(self):
        prefix, suffix = TEMPLATE.read_text().split("/*DATA*/[]")
        text = DEST.read_text()
        self.assertTrue(text.startswith(prefix) and text.endswith(suffix))
        gallery = json.loads(text[len(prefix) : -len(suffix)])
        self.assertEqual(len(gallery), 2873)
        i = 0
        for name in SAMPLES:
            doc = read(path_for(name))
            obs = read(ROOT / (name + "-ct.json"))["observations"]
            possible = set(read(ROOT / "possible-blank.json")[name])
            for idx, (site, result) in enumerate(zip(doc["sites"], obs, strict=True)):
                row = gallery[i]
                self.assertEqual(row["possible_blank"], idx in possible)
                self.assertEqual((row["sample"], row["index"]), (name, idx))
                for k in ("source", "selected", "rc", "segment", "arm", "flags"):
                    self.assertEqual(row[k], site[k])
                for k in (
                    "supported",
                    "forward",
                    "reciprocal",
                    "error",
                    "closure",
                    "peak",
                    "reverse_peak",
                    "cube_unchanged",
                    "uv_unchanged",
                    "cube_selected",
                    "uv_selected",
                ):
                    self.assertEqual(row[k], result[k])
                with Image.open(
                    BytesIO(base64.b64decode(row["png"], validate=True))
                ) as im:
                    self.assertEqual(im.size, (3 * SIDE, 2 * SIDE))
                    self.assertEqual(im.mode, "L")
                    im.verify()
                i += 1
        self.assertEqual(i, len(gallery))
