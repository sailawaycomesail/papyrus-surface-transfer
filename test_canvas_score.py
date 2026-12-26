"""Replay, support, synthetic geometry, cache and display checks."""

from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import canvas_fetch as fetch
import canvas_score as score
from canvas_guard import Refused, index
import canvas_view as viewer


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc, cls.images = score.compare()

    def test_all_windows(self):
        self.assertEqual(
            self.doc, json.loads((score.DATA / "scores.json").read_bytes())
        )
        self.assertEqual(len(self.doc["fields"]), 78)
        self.assertTrue(all(r["supported"] == 64**2 for r in self.doc["fields"]))
        for key in ("detail", "mean"):
            s = self.doc[key]
            self.assertEqual(s["scored"], 78)
            for name in score.KEYS[:-1]:
                self.assertEqual(s["methods"][name]["wins"], 78)
        self.assertAlmostEqual(
            self.doc["detail"]["methods"]["villa"]["median"], 0.92808953
        )

    def test_viewer(self):
        b = viewer.build()
        self.assertEqual(b, (score.DATA / "check.html").read_bytes())
        self.assertIn(b"default-src 'none'", b)
        self.assertNotIn(b"fetch(", b)

    def test_geometry_at_and_between_controls(self):
        pull = score.Pull()
        with np.load(score.DATA / "uv.npz", allow_pickle=False) as uv:
            for r, c in ((180, 150), (240, 180)):
                if not uv["valid"][r : r + 2, c : c + 2].all():
                    continue
                rc = np.array([[r, c], [r + 0.75, c + 0.25]])
                test = pull.local(rc * pull.target)
                for j, k in enumerate(("rows", "cols")):
                    s = uv[k][r : r + 2, c : c + 2].astype(float) * 20
                    want = [
                        s[0, 0],
                        np.array([0.25, 0.75]) @ s @ np.array([0.75, 0.25]),
                    ]
                    np.testing.assert_allclose(test[:, j], want, atol=1e-8, rtol=0)
                break
            else:
                self.fail("No expected interior control")

    def test_masked_corner_and_exterior(self):
        m = score.Pull()
        q = np.array([[180.5, 150.5], [351, 284], [-1, 15]]) * m.target
        self.assertTrue(np.isfinite(m.local(q)[0]).all())
        m.valid[181, 151] = False
        self.assertTrue(np.isnan(m.local(q)).all())

    def test_invalid_support(self):
        yy, xx = np.indices((128, 128))
        a = np.array([np.sin(xx) + yy, np.cos(yy) + xx])
        grid = np.moveaxis(np.indices((64, 64), dtype=float), 0, -1) + 32
        coords = {k: grid.copy() for k in score.KEYS}
        coords["villa"][:16] = np.nan
        row, _ = score.evaluate(a, coords)
        self.assertEqual(row["supported"], 3072)
        self.assertNotIn("failure", row)
        coords["copy"][16, 0] = [128, 34]
        row, _ = score.evaluate(a, coords)
        self.assertEqual(row["supported"], 3071)
        self.assertIn("failure", row)
        self.assertEqual(score.summary([row], "detail"), {"scored": 0})

    def test_constant(self):
        coords = {k: np.ones((64, 64, 2)) for k in score.KEYS}
        self.assertEqual(
            score.evaluate(np.ones((2, 128, 128)), coords)[0]["failure"],
            "constant image",
        )

    def test_summary_ties_losses_failures(self):
        rows = [{"failure": "bad"}]
        for v in [-0.1, 0.5, 0.1]:
            rows.append(
                {"detail": {k: (v if k == "villa" else 0.1) for k in score.KEYS}}
            )
        data = score.summary(rows, "detail")["methods"]["shift"]
        self.assertEqual((data["wins"], data["ties"], data["losses"]), (1, 1, 1))
        self.assertEqual(data["median_difference"], 0)


class TestCache(unittest.TestCase):
    def test_plan(self):
        keys = list(fetch.headers(index())) + list(fetch.windows())
        self.assertEqual(len({k for k, _, _ in keys}), 238)
        self.assertEqual(sum("ink-labels" in k for k, _, _ in keys), 16)
        for k, _, _ in keys:
            if "ink-labels" in k:
                self.assertTrue(k.endswith("/zarr.json"))

    def test_replay_resume_and_corruption(self):
        key = "PHerc0009B/store/zarr.json"
        raw = b"data"
        h = sha256(raw).hexdigest()
        with TemporaryDirectory() as d, patch.object(fetch, "urlopen") as get:
            root = Path(d)

            class Result(io.BytesIO):
                status = 200

                def geturl(self):
                    return fetch.BASE + key

            get.return_value = Result(raw)
            self.assertEqual(fetch.acquire(root, key, h, 4), (4, True))
            self.assertEqual(fetch.acquire(root, key, h, 4), (4, False))
            (root / key).write_bytes(b"edit")
            with self.assertRaises(Refused):
                fetch.acquire(root, key, h, 4)
            self.assertEqual((root / key).read_bytes(), b"edit")
            get.assert_called_once()
            with self.assertRaises(ValueError):
                score.pinned(root / key, h, 4)

    def test_cache_rejects_bad_keys(self):
        with TemporaryDirectory() as d, patch.object(fetch, "urlopen") as get:
            for name in ("../x", "PHerc/a/../b", "PHerc//a", "/abs", "PHerc:a/x"):
                with self.assertRaises(Refused):
                    fetch.acquire(Path(d), name, "", 1)
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
