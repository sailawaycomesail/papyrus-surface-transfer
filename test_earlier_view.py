"""Verify the stored 4 by 4 responses and the model-to-pooled lookup offline."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from earlier_grid import block_index
from earlier_view import CASES, ROOT, VIEWS, build, cell_addresses, contents, layer


class TestEarlierView(unittest.TestCase):
    def test_original_coordinates(self):
        # Check every interval, including boundaries between detector windows.
        current = 0
        for k in range(420):
            lo, hi, center = cell_addresses(k)
            self.assertEqual(current, lo)
            self.assertTrue(lo <= center <= hi)
            self.assertLessEqual(
                abs((center + 0.5) * 9596 - (k + 0.5) * 16 * 7910), 4798
            )
            rc = np.repeat(np.arange(lo, hi + 1)[:, None], 2, axis=1)
            self.assertTrue(np.all(block_index(rc, 16) == k))
            self.assertTrue(np.all(block_index(rc) == k // 4))
            current = hi + 1

    def test_all_windows_and_exact_float32(self):
        obj = contents()
        self.assertEqual(list(obj["names"]), list(VIEWS))
        self.assertEqual([case["case"] for case in obj["panels"]], list(CASES))
        for case, expected in zip(obj["panels"], [(91, 160), (70, 107)], strict=True):
            total = len(case["blocks"])
            self.assertEqual((case["nval"], total - case["nval"]), expected)
            self.assertGreaterEqual(
                len(obj["addresses"]), 4 * (max(map(max, case["blocks"])) + 1)
            )
            with np.load(
                ROOT / (case["case"] + "-scores.npz"), allow_pickle=False
            ) as z:
                self.assertEqual(z["block"].tolist(), case["blocks"])
                for m in VIEWS:
                    raw = base64.b64decode(case["scores"][m], validate=True)
                    a = np.frombuffer(raw, dtype="<f4").reshape(total, 4, 4)
                    np.testing.assert_array_equal(a, z[m])

    def test_reject_corrupted_receipts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (
                "freeze.json",
                "w016-plan.json",
                "w016-scores.npz",
                "w016-scores.json",
            ):
                (root / name).write_bytes((ROOT / name).read_bytes())
            receipt = root / "w016-scores.json"
            record = json.loads(receipt.read_bytes())
            record["affine"] = "unexpected"
            receipt.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "hashes"):
                layer("w016", root)
            with (root / "w016-plan.json").open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ValueError, "freeze"):
                layer("w016", root)

    def test_standalone_replay(self):
        page = build()
        self.assertNotIn(b"/*MAPS*/", page)
        self.assertIn(b"default-src 'none'", page)
        self.assertNotIn(b"<script src=", page)
        self.assertNotIn(b"<img src=", page)
        self.assertIn(b"--published", page)
        self.assertEqual(page, (ROOT / "review.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
