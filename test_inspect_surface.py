"""Offline geometry checks. Set VILLA_DEMO_BINARY to test all native handoffs."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import demo
import inspect_surface as atlas


def planar(h, w):
    v, u = np.indices((h, w))
    return np.stack((u, v, np.zeros_like(v)), axis=-1).astype(np.float32), np.full(
        (h, w), 15, np.uint8
    )


class Cells(unittest.TestCase):
    def test_edges_center_and_handoff(self):
        xyz, flags = planar(5, 7)
        codes, result = atlas.inspect(xyz, flags, cells=4, at=(4, 6))
        self.assertTrue(np.all(codes == atlas.OPEN))
        self.assertEqual(result["placements"], 3)
        self.assertEqual(result["largest_even_cells"], 4)
        self.assertEqual(result["patch"]["center"]["uv"], [4, 2])
        self.assertEqual(result["patch"]["center"]["xyz"], [4, 2, 0])
        self.assertEqual(result["patch"]["stop_rc_exclusive"], [5, 7])
        self.assertEqual(result["patch"]["villa_window"], [0, 2, 4, 20])

    def test_hole_and_tie(self):
        xyz, flags = planar(7, 7)
        xyz[3, 3], flags[3, 3] = -1, 0
        _, result = atlas.inspect(xyz, flags, cells=2, at=[3, 3])
        self.assertIsNone(result["query"]["xyz"])
        self.assertEqual(result["quads"]["hole"], 4)
        self.assertEqual(result["placements"], 16)
        self.assertEqual(result["patch"]["center"]["rc"], [1, 3])
        self.assertIsNone(atlas.inspect(xyz, flags, cells=4)[1]["patch"])

    def test_barriers_and_no_even_square(self):
        xyz, flags = planar(3, 3)
        flags[0, 0], flags[2, 2] = 1, 11
        codes, result = atlas.inspect(xyz, flags, cells=2, at=(0, 0))
        self.assertEqual(codes[0, 0], atlas.OUTSIDE)
        self.assertEqual(codes[1, 1], atlas.SIGNAL)
        self.assertEqual(
            result["query"]["barriers"], ["outside_hull", "old_zero", "new_zero"]
        )
        self.assertIsNone(result["patch"])
        self.assertEqual(result["largest_even_cells"], 0)
        self.assertIsNone(atlas.inspect(*planar(1, 3), cells=2)[1]["patch"])

    def test_collapsed_bowtie_and_shared_edge(self):
        xyz, flags = planar(2, 2)
        xyz[0, 1] = xyz[0, 0]
        self.assertEqual(atlas.classify(xyz, flags)[0, 0], atlas.COLLAPSED)
        xyz, flags = planar(2, 2)
        xyz[1] = xyz[1, ::-1].copy()
        self.assertEqual(atlas.classify(xyz, flags)[0, 0], atlas.TURN)
        xyz, flags = planar(2, 3)
        xyz[:, 2] = xyz[:, 0]
        for points, mask in [(xyz, flags), (xyz.swapaxes(0, 1), flags.T)]:
            self.assertTrue(np.all(atlas.classify(points, mask) == atlas.SEAM))

    def test_invalid_input(self):
        xyz, flags = planar(3, 3)
        for cells in [0, -2, 3]:
            with self.assertRaises(ValueError):
                atlas.inspect(xyz, flags, cells)
        with self.assertRaises(ValueError):
            atlas.inspect(xyz, flags, at=(3, 0))
        with self.assertRaises(ValueError):
            atlas.inspect(xyz, flags[1:])
        flags[0, 0] = 0
        with self.assertRaises(ValueError):
            atlas.inspect(xyz, flags)

    def test_bruteforce_windows(self):
        rng = np.random.default_rng(508)
        for h, w in [(4, 9), (9, 6), (13, 15)]:
            a = np.where(rng.random((h, w)) < 0.07, atlas.HOLE, atlas.OPEN)
            best = 0
            for n in range(2, min(h, w) + 1, 2):
                ref = np.array(
                    [
                        [
                            np.all(a[r : r + n, c : c + n] == atlas.OPEN)
                            for c in range(w - n + 1)
                        ]
                        for r in range(h - n + 1)
                    ]
                )
                np.testing.assert_array_equal(atlas.windows(atlas.summed(a), n), ref)
                if ref.any():
                    best = n
            self.assertEqual(atlas.largest(atlas.summed(a)), best)


def raster(info, xyz):
    r, c, n, step = info["patch"]["villa_window"]
    grid = demo.interpolate_grid(xyz[r : r + n + 1, c : c + n + 1], step)
    demo.geometry(grid)
    return grid


class SelectedExamples(unittest.TestCase):
    @patch("socket.socket.connect", side_effect=AssertionError("unexpected connection"))
    def test_clean_and_sparse(self, _):
        for name, segment in [
            ("PHerc0211", "20261028201525"),
            ("PHerc1447", "20250502180708"),
        ]:
            data = atlas.get_grid(name, segment)
            info, xyz, flags, _codes = data
            self.assertEqual(
                atlas.atlas(*data),
                (
                    Path(__file__).parent / "results" / "inspection" / (name + ".html")
                ).read_text(),
            )
            if name == "PHerc0211":
                self.assertEqual(info["placements"], 11572)
                self.assertEqual(info["patch"]["center"]["uv"], [149, 42])
                self.assertEqual(info["patch"]["villa_window"], [30, 137, 24, 20])
                dense = raster(info, xyz)
                self.assertEqual(dense.shape, (481, 481, 3))
                np.testing.assert_array_equal(dense[240, 240], xyz[42, 149])
            else:
                self.assertIsNone(info["patch"])
                self.assertEqual(info["largest_even_cells"], 6)
                self.assertEqual(info["supported"], 137)
                _, small = atlas.inspect(xyz, flags, 6)
                self.assertEqual(small["placements"], 4)
                self.assertEqual(small["patch"]["villa_window"], [7, 61, 6, 20])
                self.assertEqual(raster(small, xyz).shape, (121, 121, 3))

    @unittest.skipUnless(
        os.environ.get("VILLA_DEMO_BINARY"), "optional local Villa executable"
    )
    def test_villa_windows(self):
        """Compare 90 complete windows and all four explicit smaller alternatives."""
        index = json.loads(
            (
                Path(__file__).parent / "results" / "inspection" / "index.json"
            ).read_text()
        )
        hits = other = 0
        maximum = 0
        for row, (info, xyz, flags, codes) in zip(
            index["rows"], atlas.grids(), strict=True
        ):
            self.assertEqual(
                {k: info[k] for k in row if k != "center_rc"},
                {k: v for k, v in row.items() if k != "center_rc"},
            )
            if info["patch"]:
                hits += 1
                self.assertEqual(row["center_rc"], info["patch"]["center"]["rc"])
            else:
                other += 1
                self.assertIsNone(row["center_rc"])
                _, small = atlas.inspect(xyz, flags, info["largest_even_cells"])
                info.update(small)
            reference = raster(info, xyz)
            with (
                tempfile.TemporaryDirectory() as dest,
                ZipFile(atlas.BUNDLES / info["archive"]) as archive,
            ):
                folder = Path(dest) / info["directory"]
                folder.mkdir()
                for name in ["x.tif", "y.tif", "z.tif", "meta.json"]:
                    (folder / name).write_bytes(
                        archive.read(info["directory"] + "/" + name)
                    )
                native, _, _ = demo.native_grid(
                    os.environ["VILLA_DEMO_BINARY"],
                    folder,
                    info["patch"]["villa_window"],
                )
            demo.geometry(native)
            gap = float(np.linalg.norm(reference - native, axis=-1).max())
            self.assertLess(gap, 0.005, info["segment"])
            maximum = max(maximum, gap)
        self.assertEqual((hits, other), (90, 4))
        print(
            f"Native window checks: {hits} default, {other} smaller, maximum raster difference {maximum:.7g} voxels"
        )
