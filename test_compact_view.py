# SPDX-License-Identifier: MIT
"""Offline checks for the compact-crop demonstration. No source ZIPs or GUI needed."""

import base64
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import compact_view as view
import numpy as np


class TestBlocks(unittest.TestCase):
    def test_final_plane(self):
        self.assertEqual(
            view.cuts(12833, 352), [[100, 95], [101, 128], [102, 128], [103, 1]]
        )
        self.assertEqual(view.cuts(12831, 352), [[100, 97], [101, 128], [102, 127]])
        self.assertEqual(view.cuts(128, 128), [[1, 128]])
        with self.assertRaises(ValueError):
            view.cuts(128, 0)

    def test_enumeration(self):
        best, choices = view.offsets(12833, 352, 12840, 13177, 20714)
        self.assertEqual(best, -2)
        self.assertEqual([a for a, _ in choices], list(range(-8, 8, 2)))
        self.assertEqual(view.offsets(12693, 368, 12699, 13055, 20714)[0], -6)
        # Moving by one would save a block but would reverse a .5 tie.
        self.assertEqual(
            view.offsets(1, 128, 1, 128, 250), (0, [[0, [[0, 127], [1, 1]]]])
        )
        self.assertEqual(view.offsets(0, 128, 0, 128, 128), (0, [[0, [[0, 128]]]]))
        with self.assertRaises(ValueError):
            view.offsets(10, 128, 9, 132, 256)

    def test_brute_voxel_ranges(self):
        for row in view.SITES:
            plan = view.field_info(row)
            s = plan["start"][2]
            n = plan["size"][2]
            lo, hi = [q[2] for q in plan["guard"]]
            valid = []
            for d in range(-16, 17, 2):
                if s + d > lo or s + n + d < hi:
                    continue
                ids, planes = np.unique(
                    np.arange(s + d, s + n + d) // 128, return_counts=True
                )
                valid.append([d, np.column_stack((ids, planes)).tolist()])
            self.assertEqual(valid, plan["moves"])
            self.assertEqual(len(plan["points"]), 25)
            self.assertEqual(
                plan["original"] - plan["compact"], 8 if row == 134 else 12
            )


class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = view.load_data()
        cls.model = view.panel(cls.data)

    def test_differences(self):
        self.assertEqual([len(q[2]) for q in self.model["pairs"]], [3, 9, 4, 3, 0, 1])
        self.assertEqual(
            self.model["pairs"][0][2],
            [[2, 85, 84, 96, 97], [2, 126, 220, 49, 50], [4, 118, 81, 125, 124]],
        )
        saved, stored = self.model["corners"]
        self.assertEqual(abs(saved[0] - saved[1]), 0.000091552734375)
        self.assertEqual(abs(stored[0] - stored[1]), 1 / 1024)
        a = np.zeros((5, 312, 312), "u1")
        b = a.copy()
        b[0, 0, 0] = 255
        with self.assertRaises(ValueError):
            view.signed(a, b)

    def test_browser_roundtrip(self):
        model = self.model

        def recover(name):
            code = model["stacks"][name]
            if isinstance(code, str):
                return bytearray(base64.b64decode(code, validate=True))
            parent, changes = code
            body = recover(parent)
            for z, r, c, old, new in changes:
                index = (z * 312 + r) * 312 + c
                self.assertEqual(body[index], old)
                body[index] = new
            return body

        for k in model["stacks"]:
            self.assertEqual(recover(k), self.data[k].tobytes())
        for key, case in zip(["recovered", "compact"], model["fields"], strict=True):
            for axis, b64 in case["sections"].items():
                self.assertEqual(
                    base64.b64decode(b64, validate=True),
                    self.data[key + "_" + axis].tobytes(),
                )
        for k, code in zip(("base", "saved"), model["recovered"], strict=True):
            self.assertEqual(
                base64.b64decode(code), self.data["recovered_" + k][2].tobytes()
            )

    def test_all_plans(self):
        """Check the browser's compact run format against the full offline census."""
        arrays = view.index.load()
        plans = self.model["plans"]
        self.assertEqual(set(plans), set(view.index.SEGMENTS))
        failed = np.asarray(view.census.FAILED)
        total = 0

        def contains(pos, length):
            return np.all(
                (pos // 128 <= failed) & ((pos + length - 1) // 128 >= failed), axis=1
            )

        for sid, code in plans.items():
            runs = np.frombuffer(
                base64.b64decode(code["runs"], validate=True), "<u2"
            ).reshape(-1, 2)
            full = np.repeat(
                np.array(code["palette"])[runs[:, 1]], runs[:, 0], axis=0
            ).reshape(*code["shape"], 13)
            flags = arrays["flags_" + sid]
            np.testing.assert_array_equal(full[:, :, 0], flags)
            self.assertFalse(full[flags != 0, 1:].any())
            table = full[flags == 0]
            total += len(table)
            source = view.census.plans(sid, arrays)
            standard, compact = source["canonical_zyx"], source["compact_zyx"]
            length = source["shape_zyx"]
            blocks = np.column_stack(
                [
                    np.prod((pos + length - 1) // 128 - pos // 128 + 1, axis=1)
                    for pos in (standard, compact)
                ]
            )
            np.testing.assert_array_equal(table[:, 1:3], blocks)
            np.testing.assert_array_equal(table[:, 3:6], compact - standard)
            np.testing.assert_array_equal(
                table[:, 6], arrays["caution_" + sid][flags == 0]
            )
            np.testing.assert_array_equal(
                table[:, 7],
                contains(standard, length).astype(int) + contains(compact, length),
            )
            np.testing.assert_array_equal(table[:, 9:11], blocks * 2)
            savings = (blocks[:, 0] - blocks[:, 1]) * 2
            np.testing.assert_array_equal(table[:, 11], savings)
            np.testing.assert_array_equal(table[:, 12], np.where(savings, 2, 1))
            self.assertEqual(code["wins"], np.count_nonzero(savings))
            self.assertEqual(code["n"], len(table))
            self.assertEqual(full[tuple(code["sample"])][11], savings.max())
            if sid == "20250511003658":
                self.assertEqual(
                    full[134, 69].tolist(),
                    [0, 32, 24, -2, 0, 0, 0, 1, 0, 64, 48, 16, 2],
                )
                self.assertEqual(full[134, 70, 7], 2)
                self.assertEqual(full[131, 78, 8], 1)
                self.assertEqual(full[35, 84, 12], 1)
                self.assertEqual(full[0, 0, 12], 0)
        self.assertEqual(total, 59682)

    def test_closed_page(self):
        page = view.page(self.data)
        self.assertEqual(view.PAGE.read_bytes(), page)
        for q in (b"<script src", b"__EVIDENCE__", b"fetch(", b"<iframe", b"/home/"):
            self.assertNotIn(q, page)
        self.assertIn(b"connect-src 'none'", page)
        self.assertIn(b"CC BY-NC 4.0", page)

    def test_corrupt_input(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "wrong.npz"
            path.write_bytes(view.ASSET.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                view.load_data(path)
            with ZipFile(path, "w") as fake:
                fake.writestr("row-134/field.json", b"{}")
            with self.assertRaises(KeyError):
                view.project(path, "recovered", self.model["fields"][0])


if __name__ == "__main__":
    unittest.main()
