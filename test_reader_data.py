"""Reader checks use only bundled fields, released geometry and synthetic fixtures."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import reader_data as data


def fixture():
    h, w = 4, 5
    a = {
        "stack": np.full((21, h, w), 240, "u1"),
        "xyz": np.ones((3, h, w), "<f4"),
        "support": np.ones((h, w), "u1"),
        "count": np.full((h, w), 4, "u1"),
    }
    for k in ("blended", "isolated", "spread"):
        a[k] = np.full((h, w), 0.1, "<f4")
    for v in a.values():
        v[..., 2, 3] = np.nan if v.dtype.kind == "f" else 0
    return a


class Packaging(unittest.TestCase):
    def test_strict_shapes_and_support(self):
        self.assertEqual(int(data.check(fixture(), (4, 5)).sum()), 19)
        for name, loc, value in [
            ("stack", (20, 2, 3), 8),
            ("support", (2, 3), 255),
            ("count", (2, 3), 2),
            ("xyz", (2, 2, 3), 0),
            ("xyz", (1, 0, 1), np.inf),
            ("blended", (2, 3), 0),
            ("isolated", (1, 2), np.nan),
            ("isolated", (1, 2), 1.1),
            ("spread", (0, 0), -1),
        ]:
            with self.subTest(name=name, loc=loc), self.assertRaises(ValueError):
                a = fixture()
                a[name][loc] = value
                data.check(a, (4, 5))
        a = fixture()
        a["blended"] = a["blended"].astype(">f4")
        with self.assertRaises(ValueError):
            data.check(a, (4, 5))
        with self.assertRaises(ValueError):
            data.check(fixture(), (5, 4))

    def test_context_alignment(self):
        v = np.arange(21 * 6 * 9).reshape(21, 6, 9)
        ctx = (20, 6, 6, 9)
        np.testing.assert_array_equal(data.crop(v, ctx, (22, 11), (4, 4)), v[:, 2:, 5:])
        for origin in [(19, 8), (21, 5), (23, 11), (22, 12)]:
            with self.assertRaises(ValueError):
                data.crop(v, ctx, origin, (4, 4))

    def test_deterministic_roundtrip_and_no_replacement(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "first.npz"
            path2 = Path(d) / "second.npz"
            a = fixture()
            for target in (path, path2):
                data.write(target, a)
            self.assertEqual(path.read_bytes(), path2.read_bytes())
            with self.assertRaises(FileExistsError):
                data.write(path, a)
            for k, v in data.load(path).items():
                self.assertEqual(data.digest(v), data.digest(a[k]))
            with self.assertRaises(ValueError):
                data.rebuild(None, None, Path(d))

    def test_tampered_manifest(self):
        with TemporaryDirectory() as d:
            rows = data.read(data.ROOT / "index.json")
            rows[0]["id"] = "../wrong"
            (Path(d) / "index.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "File mismatch"):
                data.verify(d)


class ArchivedFields(unittest.TestCase):
    def test_offline_replay_and_boundary(self):
        with patch.object(
            data.cr, "volume", side_effect=AssertionError("CT requested")
        ):
            index = data.verify()
        self.assertEqual(sum(row["supported"] for row in index[:-1]), 622592)
        self.assertEqual(index[-1]["supported"], 9845)
        self.assertEqual(len(index[-1]["chunks_zyx"]), 50)
        edge = data.load(data.ROOT / "46527-edge.npz")
        self.assertEqual(
            np.bincount(edge["count"].ravel()).tolist(), [6539, 0, 0, 0, 9556, 0, 289]
        )
        self.assertEqual(edge["support"][64, 64], 1)
        self.assertEqual(edge["support"][127, 127], 0)
        self.assertAlmostEqual(data.cr.DEPTH[10] * 9.362, 1.1995)

    def test_independent_grid_interpolation(self):
        # Global pooled pixel centers sit at (p + 1/2) / 5 in the control grid.
        # Check every 113th valid center against direct bilinear interpolation.
        case = None
        for row in data.read(data.ROOT / "index.json"):
            if case != row["case"]:
                case = row["case"]
                grid = data.cr.released(case)
            arrays = data.load(data.ROOT / (row["id"] + ".npz"))
            r, c = np.argwhere(arrays["support"])[::113].T
            y, x = (np.array([r, c]) + np.array(row["origin"])[:, None] + 0.5) / 5
            j, i = y.astype(int), x.astype(int)
            dy, dx = (y - j)[:, None], (x - i)[:, None]
            xy0 = grid[j, i] * (1 - dx) + grid[j, i + 1] * dx
            xy1 = grid[j + 1, i] * (1 - dx) + grid[j + 1, i + 1] * dx
            expected = xy0 * (1 - dy) + xy1 * dy
            np.testing.assert_allclose(
                arrays["xyz"][:, r, c].T, expected, atol=0.001, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
