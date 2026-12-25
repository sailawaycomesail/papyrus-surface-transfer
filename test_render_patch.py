"""Offline tests for atlas-to-CT patch rendering and the two bundled volumes."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import tifffile
from inspect_surface import HOLE, OPEN, SIGNAL, TURN
from render_patch import RESULTS, extent, lattice, layer_offsets, render, sample, verify

EXAMPLES = [
    ("PHerc0211", "20261028201525", (43, 146), 15),
    ("PHerc1447", "20250502182142", (86, 67), 21),
]


class TestPatch(TestCase):
    def setUp(self):
        r, c = np.mgrid[0:9, 0:9]
        self.grid = np.stack((c * 8 + 32, r * 16, r * 0 + 63), axis=-1).astype(float)
        self.codes = np.full((8, 8), OPEN, np.uint8)
        self.scale = [1 / 8, 1 / 16]

    def test_scale_xy_origin_and_direction(self):
        xyz, normals, bounds = lattice(self.grid, self.codes, self.scale, (4, 4), 32)
        np.testing.assert_allclose(xyz[0, 0], [48.5, 48.5, 63])
        np.testing.assert_allclose(xyz[-1, -1], [79.5, 79.5, 63])
        np.testing.assert_allclose(normals[..., 2], 1)
        self.assertEqual(bounds, [[3, 2], [6, 7]])
        odd, _, _ = lattice(self.grid, self.codes, self.scale, (4, 4), 31)
        np.testing.assert_array_equal(odd[15, 15], self.grid[4, 4])
        _, reverse, _ = lattice(self.grid[::-1], self.codes, self.scale, (4, 4), 32)
        np.testing.assert_allclose(reverse[..., 2], -1)

    def test_analytic_volume_across_chunk_seams(self):
        class Volume:
            shape = (128, 128, 128)

            def chunk(self, idx):
                z, y, x = (
                    np.indices((64, 64, 64)) + np.array(idx)[:, None, None, None] * 64
                )
                return (2 * z + x + y).astype(np.float32)

        g, n, _ = lattice(self.grid, self.codes, self.scale, (4, 4), 32)
        offsets = layer_offsets(7, 0.75)
        data, hashes = sample(Volume(), g, n, offsets, 2)
        self.assertEqual(data.shape, (7, 32, 32))
        self.assertEqual(len(hashes), 8)
        want = g[..., 0] + g[..., 1] + 2 * g[..., 2] + 2 * offsets[:, None, None]
        np.testing.assert_allclose(data, want, atol=1e-5, rtol=0)

    def test_barriers_and_domain(self):
        for k in (HOLE, SIGNAL, TURN):
            blocked = self.codes.copy()
            blocked[4, 4] = k
            with self.assertRaisesRegex(ValueError, "blocked"):
                lattice(self.grid, blocked, self.scale, (4, 4), 32)
        with self.assertRaisesRegex(ValueError, "edge"):
            lattice(self.grid, self.codes, self.scale, (0, 3), 32)
        self.grid[4, 4] = -1
        with self.assertRaisesRegex(ValueError, "invalid"):
            lattice(self.grid, self.codes, self.scale, (4, 4), 32)
        for d, step in [(20, 1), (43, 1), (3, 0), (3, np.nan)]:
            with self.assertRaises(ValueError):
                layer_offsets(d, step)
        offsets = layer_offsets(21, 1)
        with self.assertRaisesRegex(ValueError, "bounds"):
            extent(np.ones((3, 3, 3)), np.ones((3, 3, 3)), offsets, [200] * 3)
        endpoints = np.array([[[100.0, 100.0, 100.0], [950.0, 950.0, 950.0]]])
        with self.assertRaisesRegex(ValueError, "chunks"):
            extent(endpoints, np.ones_like(endpoints), offsets, [1000] * 3)

    def test_bundled_patches_and_atlas_are_consistent(self):
        with patch(
            "requests.Session.get", side_effect=AssertionError("Network was used")
        ):
            for name, segment, center, nchunks in EXAMPLES:
                folder = RESULTS / "render" / name
                meta = verify(folder, atlas=True)
                stack = tifffile.imread(folder / "stack.tif")
                self.assertEqual(meta["center_rc"], list(center))
                self.assertEqual(meta["segment"], segment)
                self.assertEqual(meta["zero_layer"], 10)
                self.assertEqual(stack.shape, (21, 128, 128))
                self.assertTrue(np.isfinite(stack).all())
                self.assertGreater(stack[10].std(), 1)
                self.assertEqual(len(meta["chunk_sha256_zyx"]), nchunks)
                self.assertEqual(
                    set(meta["study_overlap"]), {"validation", "prospective"}
                )
                for audit in meta["study_overlap"].values():
                    self.assertEqual(audit["shared_chunks_zyx"], [])

    def test_refuse_existing_output_and_miss_without_network(self):
        s, seg, rc, _ = EXAMPLES[0]
        with (
            TemporaryDirectory() as temp,
            patch(
                "requests.Session.get", side_effect=AssertionError("Network was used")
            ),
        ):
            root = Path(temp)
            with self.assertRaises(FileExistsError):
                render(s, seg, rc, root)
            with self.assertRaises(FileNotFoundError):
                render(s, seg, rc, root / "new", cache=root / "empty", cache_only=True)
            self.assertFalse((root / "new").exists())
            folder = copytree(RESULTS / "render" / s, root / "copy")
            (folder / "preview.png").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "integrity"):
                verify(folder)


if __name__ == "__main__":
    main()
