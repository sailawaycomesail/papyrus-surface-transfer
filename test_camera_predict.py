# SPDX-License-Identifier: MIT
"""Small offline tests for the camera replay. No CT downloads or model calls."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import camera_predict as cp
import numpy as np


def tiny_samples():
    result = {}
    for stride in (128, 64):
        arrays = {
            "valid": np.array([[True, False, True]]),
            "count": np.array([[1, 0, 128 // stride]], np.uint8),
        }
        for i, k in enumerate(cp.PINS):
            if k not in arrays:
                arrays[k] = np.array([[i / 16, np.nan, 0.12345679]], np.float32)
        result[stride] = arrays
    return result


class CameraPrediction(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_both_lattices_and_lossless_export(self):
        samples = tiny_samples()
        pins = {
            s: {k: cp.digest(v) for k, v in arrays.items()}
            for s, arrays in samples.items()
        }
        with (
            patch.object(cp, "SHAPE", (31, 1, 3)),
            patch.object(cp, "REFERENCES", pins),
        ):
            for stride, arrays in samples.items():
                inp = self.root / f"{stride}.npz"
                out = self.root / str(stride)
                np.savez(inp, **arrays)
                self.assertEqual(cp.stride_of(cp.verify(inp)), stride)
                cp.export(inp, out)
                self.assertEqual(
                    {f.stem for f in out.iterdir()}, {"forward", "reverse", "valid"}
                )
                for k in ("forward", "reverse", "valid"):
                    data = np.load(out / (k + ".npy"), allow_pickle=False)
                    self.assertEqual(data.dtype, arrays[k].dtype)
                    self.assertEqual(data.tobytes(), arrays[k].tobytes())
                with self.assertRaises(FileExistsError):
                    cp.export(inp, out)
                arrays["reverse"][0, 0] += np.float32(0.01)
                np.savez(inp, **arrays)
                bad = out.with_name("rejected")
                with self.assertRaises(ValueError):
                    cp.export(inp, bad)
                self.assertFalse(bad.exists())

    def test_require_nan_even_if_a_wrong_map_were_pinned(self):
        arrays = tiny_samples()[128]
        arrays["forward"][0, 1] = 0
        pins = {128: {k: cp.digest(v) for k, v in arrays.items()}}
        with (
            patch.object(cp, "SHAPE", (31, 1, 3)),
            patch.object(cp, "REFERENCES", pins),
            self.assertRaisesRegex(ValueError, "support"),
        ):
            cp.validate(arrays)

    def test_incomplete_or_wrong_file_is_rejected(self):
        np.savez(self.root / "bad.npz", forward=np.ones(1))
        np.save(self.root / "bad.npy", np.ones(1))
        for name in ("bad.npz", "bad.npy"):
            with self.assertRaises(ValueError):
                cp.verify(self.root / name)

    def test_wrong_weights_rejected_before_writing(self):
        bad = self.root / "bad.pth"
        bad.write_bytes(b"not a model")
        out = self.root / "run"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            cp.predict(self.root / "missing.npy", out, bad)
        self.assertFalse(out.exists())

    def test_masking_and_axis(self):
        rng = np.random.default_rng(314)
        source = rng.integers(1, 256, size=(21, 128, 140), dtype=np.uint8)
        ok = np.ones((128, 140), bool)
        ok[3, 13] = False
        pair, mask = cp.masked(source, ok, (0, 12))
        self.assertFalse(mask[3, 1])
        self.assertFalse(pair[:, :, 3, 1].any())
        self.assertTrue(source[:, 3, 13].all())
        np.testing.assert_array_equal(pair[0][:, mask], source[:, :, 12:][:, mask])
        np.testing.assert_array_equal(pair[1], pair[0, ::-1])
        with self.assertRaises(ValueError):
            cp.masked(source, ~np.ones_like(ok), (0, 12))

    def test_resume_checks_input_identity_and_cached_bytes(self):
        path = self.root / "part.npz"
        valid = np.ones((128, 128), bool)
        valid[7, 7] = False
        batch = np.ones((2, 21, 128, 128), np.uint8)

        def score(_):
            return np.full((2, 2, 128, 128), 0.75, dtype=np.float32)

        with self.assertRaises(ValueError):
            cp.checkpoint(path, batch, valid, "run", None)
        ref = cp.checkpoint(path, batch, valid, "run", score)
        self.assertFalse(ref[:, :, 7, 7].any())
        np.testing.assert_array_equal(
            ref, cp.checkpoint(path, batch, valid, "run", None)
        )
        for x, token in [(batch + 1, "run"), (batch, "other")]:
            with self.assertRaises(ValueError):
                cp.checkpoint(path, x, valid, token, score)
        with np.load(path, allow_pickle=False) as z:
            changed = dict(z)
        changed["maps"][0, 0, 8, 8] = 0.5
        np.savez(path, **changed)
        with self.assertRaises(ValueError):
            cp.checkpoint(path, batch, valid, "run", score)

    def test_reuse_requires_the_same_masked_input(self):
        active = np.ones((128, 128), bool)
        batch = np.zeros((2, 21, 128, 128), np.uint8)
        batch[:, 10] = 19
        prior = self.root / "prior"
        prior.mkdir()
        destination = self.root / "0-0.npz"

        def model(_):
            return np.full((2, 2, 128, 128), 0.25, np.float32)

        first = cp.checkpoint(prior / destination.name, batch, active, "v1", model)
        reused = (prior, "v1")
        common = (batch, active, "v2", self.root / "missing_model", reused)
        _, second = cp.part((destination, *common))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(
            first, cp.checkpoint(destination, batch, active, "v2", None)
        )
        other = self.root / "second"
        other.mkdir()
        batch[:, 10] += 1
        with self.assertRaisesRegex(ValueError, "Different prediction"):
            cp.part((other / destination.name, *common))
        self.assertFalse((other / destination.name).exists())

    def test_partial_edge_and_both_orders(self):
        rng = np.random.default_rng(128)
        source = rng.integers(1, 255, size=(21, 128, 140), dtype=np.uint8)
        ok = np.ones((128, 140), bool)
        ok[0, 0] = False
        coords = [(0, 0), (0, 12)]
        parts = []
        for number, rc in enumerate(coords):
            pair, gate = cp.masked(source, ok, rc)
            hashes = tuple(cp.digest(a) for a in pair)
            a = np.empty((2, 2, 128, 128), np.float32)
            for d in (0, 1):
                for orientation in (0, 1):
                    a[d, orientation] = (number + 2 * d + orientation) / 8
            a[:, :, ~gate] = 0
            parts.append((hashes, a))
        w = np.ones((128, 128), np.float32)
        maps = cp.merge(source, ok, coords, w, parts)
        self.assertTrue(np.isnan(maps["forward"][0, 0]))
        self.assertEqual(maps["count"][0, 0], 0)
        self.assertTrue((maps["count"][:, 12:128] == 2).all())
        for d, key in enumerate(("forward", "reverse")):
            self.assertEqual(maps[key][1, 0], (2 * d) / 8)
            self.assertEqual(maps[key][1, 80], (2 * d + 0.5) / 8)
            self.assertEqual(maps[key][1, -1], (2 * d + 1) / 8)
            self.assertEqual(maps[key + "_paired"][1, 80], (2 * d + 1) / 8)
        parts[0] = (parts[0][0][::-1], parts[0][1])
        with self.assertRaisesRegex(ValueError, "Different masked"):
            cp.merge(source, ok, coords, w, parts)

    def test_matching_output_only(self):
        directory = self.root / "run"
        token = {"stride": 128}
        parts = cp.prepare(directory, token)
        self.assertEqual(cp.prepare(directory, token), parts)
        with self.assertRaises(ValueError):
            cp.prepare(directory, {"stride": 64})
        with self.assertRaises(ValueError):
            cp.prepare(self.root, token)
        link = self.root / "link"
        link.symlink_to(directory, target_is_directory=True)
        with self.assertRaises(ValueError):
            cp.prepare(link, token)
        present = directory / "run.json"
        old = present.read_bytes()
        with self.assertRaises(FileExistsError):
            cp.publish(present, lambda f: f.write(b"overwrite"))
        self.assertEqual(old, present.read_bytes())


if __name__ == "__main__":
    unittest.main()
