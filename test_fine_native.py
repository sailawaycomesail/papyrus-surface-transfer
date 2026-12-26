# SPDX-License-Identifier: MIT
"""Synthetic tests for the stock render comparison. No external tools needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import fine_native as fn


class NativeTests(unittest.TestCase):
    def test_signed(self):
        before = np.full(fn.SHAPE, 7, dtype="u1")
        after = before.copy()
        after[2, 0, 0], after[4, -1, -1] = 1, 255
        r, out = fn.compare(before, before.copy(), after)
        self.assertEqual(r["range"], [-6, 248])
        self.assertEqual(r["changed_by_page"], [0, 0, 1, 0, 1])
        self.assertEqual(r["increase"], 1)
        self.assertEqual(r["decrease"], 1)
        self.assertEqual(out["stroke-minus-base"].dtype, np.dtype("<i2"))

    def test_bad_stacks(self):
        a = np.full(fn.SHAPE, 7, dtype="u1")
        b = a + 1
        for x in (a, a[:4], b.astype("u2"), a * 0):
            with self.assertRaises(ValueError):
                fn.compare(a, a, x)
        with self.assertRaisesRegex(ValueError, "different pixels"):
            fn.compare(a, b, b)

    def test_sidecar(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "field"
            source.mkdir()
            (source / "surfaces.vcobj-wal").touch()
            with self.assertRaisesRegex(ValueError, "sidecars"):
                fn.stage(source, work)

    def test_one_tool(self):
        with self.assertRaisesRegex(ValueError, "Choose a renderer"):
            fn.run(Path("field"))
        with self.assertRaisesRegex(ValueError, "Choose a renderer"):
            fn.run(Path("field"), "tool", appimage=Path("unused"))

    def test_input_gate(self):
        self.assertEqual(len(set(fn.files())), 162)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "field"
            for name in fn.files():
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Kit differs"):
                fn.stage(source, work)


if __name__ == "__main__":
    unittest.main()
