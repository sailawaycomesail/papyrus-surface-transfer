"""Checks on the pitch comparison independent of access to the scan servers."""

import base64
import unittest
from hashlib import sha256

import numpy as np

from cross_surface import DEPTH
from pitch_plan import CONTROL, ROOT, TARGET, axes, chunks, read, sample, spacing
from pitch_study import corr, restore, summarize
from pitch_view import KEYS, pack


class Sampling(unittest.TestCase):
    def test_angle_and_axis_order(self):
        i, j = np.mgrid[:12, :16]
        xyz = np.stack([7 * j + 5, 3 * i + 2, 12 + 0 * i], axis=-1).astype(float)
        recipe = spacing(xyz, [0.1, 0.25])
        np.testing.assert_allclose(recipe["native_pitch_rc_um"], [7.0215, 6.5534])
        pair = [np.arange(1, 7) + 0.25, np.arange(6, 13) + 0.5]
        p, normal = sample(xyz, pair)
        np.testing.assert_allclose(p[0, 0], [50.5, 5.75, 12])
        np.testing.assert_allclose(normal[:, :, 2], -1)
        np.testing.assert_allclose(normal[:, :, :2], 0)

    def test_plane_ten(self):
        np.testing.assert_allclose(
            DEPTH * 9.362, (np.arange(21) - 10) * TARGET + 1.1995
        )

    def test_lattice_phase(self):
        recipe = {
            "native_step_rc": [0.2, 0.2],
            "measured_step_rc": [0.05, 0.05],
            "aligned_step": 0.05,
        }
        coord = dict(axes(recipe, [128, 384]))
        for k, origin in enumerate([128, 384]):
            np.testing.assert_allclose(
                coord["aligned"][k], (origin + 0.5 + np.arange(128)) / 20
            )
            np.testing.assert_allclose(
                coord["native"][k] * 5, np.rint(coord["native"][k] * 5)
            )
        ramp = np.add.outer(np.arange(4), 10 * np.arange(5)).astype("u1")[None]
        src = [np.arange(4), np.arange(5)]
        dst = [np.array([0.0, 0.5, 2.5]), np.array([1.0, 1.5])]
        expected = np.array([[[10, 15], [11, 16], [13, 18]]])
        np.testing.assert_array_equal(restore(ramp, src, dst, 1), expected)
        for order in [1, 3]:
            np.testing.assert_array_equal(restore(ramp, src, src, order), ramp)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            restore(ramp, src, [np.array([-0.1]), np.array([0.5])], 1)

    def test_constant_map(self):
        a = np.arange(32).reshape(4, 8)
        self.assertIsNone(corr(a, np.ones_like(a)))
        self.assertEqual(corr(a, -a), -1)
        self.assertEqual(corr(a, 7 * a + 8), 1)

    def test_pairwise_summary(self):
        def row(seg, hit, native, matched):
            return {
                "segment": seg,
                "prior": hit,
                "metrics": {
                    "native": {"reference": native},
                    "aligned": {"reference": matched},
                },
            }

        rows = [
            row("a", 2, 0.7, 0.9),
            row("b", 0, 0.8, 0.8),
            row("b", 0, None, 0.4),
            row("a", 2, 0.2, 0.3),
            row(CONTROL, 0, 0.4, 0.3),
        ]
        result = summarize(rows, names=("aligned",))
        self.assertEqual(
            result["six"]["aligned"],
            {"count": 3, "median": 0.8, "median_change": 0.1, "higher": 2, "tied": 1},
        )
        self.assertEqual(result["clean"]["aligned"]["count"], 1)
        self.assertEqual(result["control"]["aligned"]["median_change"], -0.1)


class RegisteredStudy(unittest.TestCase):
    def test_protocol(self):
        doc = ROOT / "freeze.json"
        self.assertEqual(
            sha256(doc.read_bytes()).hexdigest(),
            "e85ca45187f17b529463e28060cf7c90c3b9f3fab191117b7fc561cad0988246",
        )
        for name, h in read(doc).items():
            self.assertEqual(
                sha256((ROOT.parents[1] / name).read_bytes()).hexdigest(), h, name
            )

    def test_support_and_history(self):
        plan = read(ROOT / "plan.json")
        history = read(ROOT / "history.json")
        sites = read(ROOT / "study.json")["sites"]
        prior = set(history["layer_keys"])
        boxes, layers, clean = set(), set(), set()
        self.assertEqual(len(plan["segments"]), 7)
        for key, seg in plan["segments"].items():
            self.assertEqual(len(seg["sites"]), 3)
            self.assertEqual(seg["recipe"]["level"], 2 if key == CONTROL else 0)
            for i, site in enumerate(seg["sites"], 1):
                points = chunks(site["box_zyx"])
                self.assertFalse(boxes & points)
                boxes.update(points)
                self.assertNotIn(site["layer"], prior | layers)
                layers.add(site["layer"])
                result = sites[f"{key}-{i}"]
                self.assertEqual(result["origin_rc"], site["origin_rc"])
                if not result["prior"]:
                    clean.add(key)
        self.assertEqual(len(layers), 21)
        self.assertEqual(len(boxes), plan["distinct_box_positions"])
        self.assertEqual(clean, {"20260225160055", "20260226123353"})

    def test_comparisons(self):
        for name, wins, no_flags, ordinary in [
            ("study", 18, 6, 0),
            ("scores", 15, 4, 3),
        ]:
            data = read(ROOT / (name + ".json"))
            self.assertEqual(data["summary"], summarize(list(data["sites"].values())))
            for k, w, n in [
                ("six", wins, 18),
                ("clean", no_flags, 6),
                ("control", ordinary, 3),
            ]:
                rec = data["summary"][k]["aligned"]
                self.assertEqual((rec["higher"], rec["count"]), (w, n))

    def test_offline_payload(self):
        key = "20260225160055"
        seg = read(ROOT / "plan.json")["segments"][key]
        fields, content = pack(
            key, seg, read(ROOT / "study.json"), read(ROOT / "scores.json")
        )
        doc = (ROOT / (key + ".html")).read_text()
        self.assertIn(">" + content + "</script>", doc)
        self.assertNotIn("<script src=", doc)
        raw = base64.b64decode(content, validate=True)
        self.assertEqual(len(raw), 3 * (3 * 21 + 24) * 128**2)
        self.assertEqual(KEYS, ("reference", "native", "aligned"))
        a = np.frombuffer(raw, np.uint8, count=3 * 21 * 128**2).reshape(3, 21, 128, 128)
        self.assertEqual(corr(a[2], a[0]), fields[0]["ct"][1])
        self.assertEqual(fields[0]["meta"]["origin_rc"], [128, 896])


if __name__ == "__main__":
    unittest.main()
