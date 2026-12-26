# SPDX-License-Identifier: MIT
"""Synthetic preflight checks. No Villa, weights or native build required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import villa_doctor as doctor


class Value:
    dtype = "float32"
    shape = (2, 3)

    @staticmethod
    def stride():
        return (3, 1)


class TestDoctor(unittest.TestCase):
    def test_unknown_or_wrong_tree(self):
        for name, digest in doctor.DRIVERS.items():
            self.assertEqual(doctor.identify(digest), name)
            other = next(k for k in doctor.DRIVERS if k != name)
            with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                doctor.identify(digest, other)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            doctor.identify("0" * 64)

    def test_alias_layout(self):
        value = Value()
        schema, n = doctor.structure({"x": value, "b": value})
        self.assertEqual(n, 1)
        clone = Value()
        self.assertEqual((schema, n), doctor.structure({"b": clone, "x": clone}))
        distinct, n = doctor.structure({"x": value, "b": clone})
        self.assertEqual(n, 2)
        self.assertNotEqual(schema, distinct)

    def test_chunk_reassembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sample.zarr"
            expected = doctor.synthetic(root)
            meta = json.loads((root / ".zarray").read_text(encoding="utf-8"))
            self.assertEqual(meta["shape"], [21, 128, 192])
            self.assertEqual(meta["chunks"], [21, 128, 96])
            chunks = [
                np.fromfile(root / f"0.0.{i}", dtype=meta["dtype"]).reshape(
                    meta["chunks"]
                )
                for i in range(2)
            ]
            np.testing.assert_array_equal(np.concatenate(chunks, axis=2), expected)
            self.assertNotEqual(int(expected[0, 1, 0]), int(expected[0, 0, 1]))
            with self.assertRaises(FileExistsError):
                doctor.synthetic(root)

    def test_pin_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            pins = Path(tmp) / "versions.txt"
            pins.write_text("numpy==0\nabsent==1\n", encoding="utf-8")
            missing = doctor.importlib.metadata.PackageNotFoundError("absent")
            with (
                patch.object(doctor, "PINS", pins),
                patch.object(
                    doctor.importlib.metadata, "version", side_effect=["2", missing]
                ),
            ):
                self.assertEqual(
                    doctor.packages(),
                    ["numpy expected 0, found 2", "absent expected 1, found missing"],
                )


if __name__ == "__main__":
    unittest.main()
