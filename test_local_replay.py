"""Local replay checks with synthetic CT and the released geometry and measurements."""

import copy
import unittest
from unittest.mock import patch

import local_eval as ev
import local_replay as replay
import numpy as np
from local_proof import check_lock
from local_source import load


class Replay(unittest.TestCase):
    @patch("requests.Session", side_effect=AssertionError("Network access"))
    @patch("local_replay.inputs", side_effect=AssertionError("CT access"))
    def test_offline(self, *_):
        a = replay.verify()
        for s, n in [("PHerc0343", 64), ("PHerc0343P", 63)]:
            row = a["samples"][s]
            self.assertEqual(row["summary"]["overall"]["geometry"]["common"], n)
            self.assertEqual(row["summary"]["overall"]["texture"]["common"], n)
        self.assertEqual(
            a["samples"]["PHerc0343P"]["summary"]["by_shard"]["3/2/1"]["geometry"][
                "common"
            ],
            0,
        )

    def test_bad_cache_scope(self):
        for args in [("a", "a"), ("a", "a/b"), ("a", None), (None, "a")]:
            with self.assertRaises(ValueError):
                replay.verify(*args)
        with self.assertRaises(ValueError):
            replay.verify(fetch=True)

    def test_training_commitment(self):
        rows = load("training")
        rows["PHerc0343"]["rows"][0]["old_xyz"][0] += 1
        with self.assertRaisesRegex(ValueError, "manifest"):
            check_lock(rows)
        with self.assertRaisesRegex(ValueError, "training sites"):
            ev.fit([{"row": {"split": "test"}, "reliable": False}])
        self.assertIsNone(ev.fit([])["affine_xyz"])

    def test_synthetic_search(self):
        a = np.random.default_rng(343).integers(0, 256, (64,) * 3, dtype="u1")
        b = np.zeros((192, 64, 64), "u1")
        b[67:131] = a
        obs = ev.peak_evidence(a, b)
        self.assertEqual(obs["peak"], [79, 12, 12])
        row = {"ijk": [10, 4, 2], "split": "train"}
        fit = ev.match(row, obs)
        self.assertTrue(fit["reliable"])
        np.testing.assert_allclose(
            np.subtract(fit["new_xyz"], fit["old_xyz"]), [0, 0, 3], atol=0.01
        )
        changed = copy.deepcopy(obs)
        changed["ncc"][13] = -0.9
        with self.assertRaisesRegex(ValueError, "neighborhood"):
            ev.match(row, changed)
        changed.update(peak=[0, 12, 12], ncc=[0.95])
        self.assertEqual(ev.match(row, changed)["reason"], "boundary")
        blank = ev.peak_evidence(a * 0, b)
        self.assertEqual(ev.match(row, blank)["reason"], "constant source or search")

    def test_texture(self):
        a = np.random.default_rng(343).integers(0, 256, (64,) * 3, dtype="u1")
        b = np.zeros((192, 64, 64), "u1")
        b[64:128] = a
        m = np.eye(4)
        xyz = [30.5, 33.5, 64 + 30]
        args = (a, b, (1, 0, 0), xyz, m)
        self.assertAlmostEqual(ev.texture(ev.moments(*args))[0], 1)
        self.assertEqual(ev.moments(*args, missing=True), "absent_source_object")
        m[0, 3] = 25
        self.assertEqual(ev.texture(ev.moments(*args))[1], "ok")
        m[0, 3] = 26
        self.assertEqual(ev.moments(*args), "unsupported_destination")
        with self.assertRaises(ValueError):
            ev.texture([1, 0, 1])

    def test_paired_counts(self):
        rows = [
            {"shard": "a", "error": dict(zip(ev.METHODS, triple, strict=True))}
            for triple in [(3, 1, 2), (2, 1, 1), (2, 1, 0), (1, 1, None)]
        ]
        result = ev.metric(rows, "error", ev.METHODS)
        self.assertEqual(result["common"], 3)
        self.assertEqual(result["available"]["identity"], 4)
        comparison = result["comparisons"]["affine_vs_axial"]
        self.assertEqual([comparison[k] for k in ("wins", "ties", "losses")], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
