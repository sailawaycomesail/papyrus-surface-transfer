"""Synthetic and receipt checks for the PHerc0009B ink study. No remote data."""

import unittest
from itertools import product

import numpy as np

from cross_render import pooled
from nine_check import lerp, pool_integer, surface
from nine_eval import blocks
from nine_metrics import _row
from nine_plan import roster
from nine_render import (
    DEPTH_UM,
    HALO,
    ORDER,
    ROOT,
    SIDE,
    box_limits,
    geometry,
    interpolate,
    sample,
)
from nine_study import check, read, verify


class Trial(unittest.TestCase):
    def test_manifest(self):
        check("predictions.json")
        valid = verify()
        self.assertEqual(valid.shape, (78, len(ORDER), 128, 128))
        data = read(ROOT / "plan.json")
        self.assertEqual(sum(x["validation"] for x in data["fields"]), 786840)
        self.assertFalse(any(data["pilot_overlap"].values()))

    def test_no_lost_borders(self):
        v = np.zeros((265, 282), bool)
        v[0, 0] = v[127, 133] = v[255, 255] = True
        self.assertEqual(roster(v, v), [[0, 0], [0, 128], [128, 128]])
        with self.assertRaises(ValueError):
            roster(v, ~v)
        v[-1, -1] = True
        with self.assertRaises(ValueError):
            roster(v, v)

    def test_pooling(self):
        z = np.arange(109, dtype=np.uint8)[:, None, None] * np.ones(
            (1, 128, 128), np.uint8
        )
        np.testing.assert_allclose(
            (z[13:97, 0, 0].reshape(21, 4).mean(1) - 54) * 2.401, DEPTH_UM
        )
        for a in [
            z,
            np.random.default_rng(4).integers(256, size=z.shape, dtype=np.uint8),
        ]:
            np.testing.assert_array_equal(
                pool_integer(a.tobytes()), pooled(a.tobytes())
            )

    def test_plane(self):
        a, b = np.indices((72, 72), dtype=float)
        g = np.stack((100 + 5 * b, 200 + 5 * a, 300 + 0 * a), axis=-1)
        x = interpolate(g, [37, 44])
        np.testing.assert_allclose(
            x[HALO:-HALO, HALO:-HALO], surface(g, [37, 44]), rtol=0, atol=1e-10
        )
        for p, n, _, valid in geometry(
            dict.fromkeys(("previous", "axial", "smooth"), g), [37, 44]
        ).values():
            self.assertTrue(valid.all())
            np.testing.assert_allclose(p[0, 0], [144.5, 237.5, 300])
            np.testing.assert_allclose(n[:, :, 2], -1)
        with self.assertRaises(ValueError):
            interpolate(g, [0, 44])
        g[11, 17] = -1
        with self.assertRaises(ValueError):
            interpolate(g, [37, 44])

    def test_linear_interpolation(self):
        rng = np.random.default_rng(9)
        a = rng.integers(256, size=(18, 17, 15), dtype=np.uint8)
        p = rng.uniform(4, 10, size=(7, 9, 3))
        n = rng.uniform(-1, 1, size=p.shape)
        d = np.array([-3.0, -0.25, 0.0, 0.5, 2.0])
        valid = rng.random(p.shape[:2]) > 0.2
        b = np.array([100, 64, 700])
        want = lerp(a, (p + d[:, None, None, None] * n)[..., ::-1])
        x = (p + b[::-1], n, None, valid)
        got = sample((a, b), x, d)
        want[:, ~valid] = 0
        np.testing.assert_array_equal(got, want)
        with self.assertRaises(ValueError):
            sample((a, b + 18), x, d)
        corner = np.full_like(p, 63.0)
        self.assertEqual(
            box_limits([(corner, 0 * n, None, valid)], d), [[0] * 3, [1] * 3]
        )

    def test_spatial_omissions(self):
        rng = np.random.default_rng(7)
        origins = [[r * SIDE, c * SIDE] for r, c in product([5, 1, 2], [1, 6, 7])]
        a = rng.integers(0, 3, size=(len(origins), 8, 8))
        y = a == 1
        keep = rng.random(a.shape) > 0.1
        scores = {
            "guard": a.astype("f4") / 2,
            "native": rng.random(a.shape).astype("f4"),
        }
        data = blocks(scores, y, keep, origins)
        self.assertEqual(len(data["blocks"]), 4)
        for row in data["leave_one_block_out"]:
            omit = np.all(np.asarray(origins) // 512 * 512 == row["omitted_rc"], axis=1)
            ref = _row(scores, y, keep & ~omit[:, None, None])
            self.assertEqual(ref, {k: v for k, v in row.items() if k != "omitted_rc"})


if __name__ == "__main__":
    unittest.main()
