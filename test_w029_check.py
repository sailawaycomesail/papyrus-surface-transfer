"""Synthetic dense-canvas oracle and failure probes for the sparse replay."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import w029_check


def example():
    # A ragged block plus an isolated field. Shuffling both address lists catches
    # accidental dependence on processing order. The taper is asymmetric.
    origins = [(128, 128), (0, 128), (0, 512), (128, 0), (256, 0), (0, 0)]
    keys = [(0, 512), (192, 0), (256, 0)] + [
        (y, x) for x in (64, 128, 0) for y in (128, 0, 64)
    ]
    rng = np.random.default_rng(39)
    probs = rng.random((len(keys), 8, 128, 128), dtype=np.float32)
    taper = rng.uniform(0.001, 1, (128, 128)).astype("f4")
    valid = rng.random((len(origins), 128, 128)) > 0.05
    valid[0, 0, 0] = False
    valid[:, 32, 53] = True
    weights = np.zeros((384, 640), "f4")
    count = np.zeros_like(weights, np.uint8)
    output = {}
    for (r, c), p in zip(keys, probs, strict=True):
        area = np.s_[r : r + 128, c : c + 128]
        count[area] += 1
        weights[area] += taper
        mirror, across = [0, 5, 4, 1], [2, 7, 6, 3]
        a, b = r // 64 % 2, c // 64 % 2
        selection = {
            "single": [0],
            "pair": [0, 1],
            "mirror": mirror,
            "rotations": [0, 1, 2, 3],
            "diagonal": [0, 1, 6, 7],
            "weave": (mirror, across)[a ^ b],
            "reverse": (across, mirror)[a ^ b],
            "cycle": [[0, 2], [1, 3]][a][b : b + 1],
            "full": list(range(8)),
        }
        for mode, indices in selection.items():
            if mode not in output:
                output[mode] = np.zeros_like(weights)
            output[mode][area] += taper * np.mean(p[indices], axis=0)

    def extract(x):
        return np.stack([x[r : r + 128, c : c + 128] for r, c in origins])

    maps = {
        name: np.where(valid, extract(value) / extract(weights), np.float32(0))
        for name, value in output.items()
    }
    return {
        "origins": origins,
        "valid": valid,
        "keys": keys,
        "probabilities": probs,
        "taper": taper,
        "maps": maps,
        "count": extract(count),
    }


class CheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = example()

    def reject(self, message, **changes):
        with self.assertRaisesRegex(ValueError, message):
            w029_check.check(**(self.data | changes))

    def test_dense_matches_sparse_and_cli(self):
        d = self.data
        errors = w029_check.check(**d)
        self.assertEqual(set(errors), set(d["maps"]))
        self.assertTrue(0 < max(errors.values()) < 4e-7)
        self.assertEqual(set(np.unique(d["count"])), {1, 2, 3, 4})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = {k: x for k, x in d.items() if k not in ("maps", "count")}
            np.savez(root / "windows.npz", **inputs)
            np.savez(root / "maps.npz", count=d["count"], **d["maps"])
            result = subprocess.check_output(
                [sys.executable, "-B", w029_check.__file__, directory], text=True
            )
            self.assertEqual(json.loads(result), errors)
            np.savez(root / "maps.npz", **d["maps"])
            with self.assertRaisesRegex(ValueError, "archive"):
                w029_check.replay(root)

    def test_complete_keys_and_grid(self):
        origins, keys = self.data["origins"], self.data["keys"]
        self.reject("unique", origins=origins[:-1] + [origins[0]])
        self.reject("unique", keys=keys[:-1] + [keys[0]])
        self.reject("128 lattice", origins=origins[:-1] + [(64, 0)])
        self.reject("64 lattice", keys=keys[:-1] + [(0, False)])
        self.reject("complete", keys=keys[:-1])
        self.reject("complete", keys=keys + [(0, 256)])
        self.reject("complete", keys=keys[:-1] + [(64, 512)])

    def test_coverage_and_zero_outside_mask_are_exact(self):
        d = self.data
        count = d["count"].copy()
        self.assertEqual(count[0, 0, 0], 4)
        count[0, 0, 0] = 0
        self.reject("coverage", count=count)
        a = d["maps"]["pair"].copy()
        a[0, 0, 0] = 1e-9
        self.reject("unmasked", maps=d["maps"] | {"pair": a})

    def test_all_modes_and_complementary_identity(self):
        maps = self.data["maps"]
        self.reject("nine", maps=maps | {"extra": maps["single"]})
        for mode, a in maps.items():
            with self.subTest(mode=mode):
                bad = a.copy()
                bad[0, 32, 53] += 3e-5
                self.reject(mode + " error", maps=maps | {mode: bad})
        # Each individual error is within tolerance but the mean is too far
        # from the perturbed full ensemble. This tests the separate identity.
        altered = maps.copy()
        for mode, sign in (("weave", 1), ("reverse", 1), ("full", -1)):
            altered[mode] = maps[mode].copy()
            altered[mode][0, 32, 53] += sign * 1.5e-6
        self.reject("Complementary phases", maps=altered)

    def test_invalid_types_ranges_and_nonfinite_scores(self):
        d = self.data
        self.reject("count", count=d["count"].astype("i4"))
        self.reject("valid", valid=d["valid"].astype("u1"))
        self.reject("taper", taper=d["taper"].T[:100])
        self.reject("probabilities", probabilities=d["probabilities"][:, :7])
        self.reject("pair", maps=d["maps"] | {"pair": np.ma.array(d["maps"]["pair"])})
        for name, values in (
            ("taper", [0, np.nan]),
            ("probabilities", [-1, 2, np.inf, np.nan]),
        ):
            a = d[name].copy()
            for value in values:
                a.flat[0] = value
                self.reject(name, **{name: a})
