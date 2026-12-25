"""Synthetic geometry and released-pair checks, with no cache or downloads."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

import pitch_pairs as pp


def plane():
    r, c = np.indices((4, 6), dtype=np.float32)
    return np.stack((4 * c, 3 * r, 7 + 0 * r), -1)


class PairedGeometry(unittest.TestCase):
    def test_scale_is_xy_and_pitch_is_in_micrometers(self):
        g = plane()
        moved = g + np.array([1, 2, 3])
        result = pp.measure(g, moved, [0.25, 0.5], 8)
        self.assertEqual(result["row"]["n"], 18)
        self.assertEqual(result["column"]["n"], 20)
        self.assertEqual(result["row"]["source_um_per_uv"], 12)
        self.assertEqual(result["column"]["selected_um_per_uv"], 8)
        self.assertEqual(result["row"]["median_change_fraction"], 0)
        self.assertEqual(result["stretch"]["source_p50_p95_p99"], [1.5] * 3)
        self.assertEqual(result["stretch"]["over_1.1"], [15, 15, 15])

    def test_holes_and_unmatched_vertices(self):
        old = plane()
        old[0, 0] = -1
        new = old.copy()
        new[2, 3] = -1
        result = pp.measure(old, new, [0.25, 0.5], 8)
        self.assertEqual(result["source_vertices"], 23)
        self.assertEqual(result["matched_vertices"], 22)
        self.assertEqual(result["row"]["source_all_n"], 17)
        self.assertEqual(result["row"]["n"], 15)
        self.assertEqual(result["column"]["n"], 17)
        self.assertEqual(result["stretch"]["n"], 10)
        with self.assertRaisesRegex(ValueError, "introduced"):
            pp.measure(new, old, [0.25, 0.5], 8)

    def test_bilinear_jacobian_agrees_with_direct_svd(self):
        rng = np.random.default_rng(42)
        g = plane() + rng.normal(0, 0.4, plane().shape)
        mask = np.ones((3, 5), bool)
        ratio = pp.stretch(g, mask, [0.3, 0.2])
        for i, (r, c) in enumerate(np.argwhere(mask)):
            cell = g[r : r + 2, c : c + 2]

            def point(u, v, cell=cell):
                weights = np.outer([1 - v, v], [1 - u, u])
                return (cell * weights[..., None]).sum((0, 1))

            jac = np.stack(
                [
                    point(0.65, 0.5) - point(0.35, 0.5),
                    point(0.5, 0.6) - point(0.5, 0.4),
                ],
                axis=1,
            )
            s = np.linalg.svd(jac, compute_uv=False)
            self.assertAlmostEqual(ratio[i], s[0] / s[1], places=12)

    def test_reject_bad_scale_and_degenerate_geometry(self):
        g = plane()
        for scale in ([1], [1, 0], [np.nan, 1]):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "scale"):
                pp.measure(g, g, scale, 9)
        flat = g.copy()
        flat[..., 0] += flat[..., 1]
        flat[..., 1] = 0
        with self.assertRaisesRegex(ValueError, "singular"):
            pp.measure(g, flat, [1, 1], 9)
        with self.assertRaisesRegex(ValueError, "shape"):
            pp.measure(g, g.T, [1, 1], 9)

    def test_changed_source_rejected_before_tiff_decode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in pp.FILES:
                (root / name).write_bytes(b"fixture")
            expected = {name: pp.digest(root / name) for name in pp.FILES}
            (root / "z.tif").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Source hash"):
                pp.checked_source(root, expected)


class Release(unittest.TestCase):
    def test_all_pins_and_grouping(self):
        report = pp.read(pp.OUTPUT)
        pairs = report["pairs"]
        original = pp.read(pp.HERE / "mesh_sources.json") | pp.read(
            pp.BUNDLES / "sources.json"
        )
        self.assertEqual(set(pairs), set(original))
        self.assertEqual(pp.summary(pairs), report["summary"])
        self.assertEqual(len(pairs), 94)
        for sample, ref in report["samples"].items():
            manifest = pp.read(pp.BUNDLES / (sample + ".json"))
            for item in manifest["grids"]:
                key = sample + "/" + item["segment"]
                self.assertEqual(pairs[key]["source_sha256"], original[key]["sha256"])
                self.assertEqual(pairs[key]["selected_sha256"], item["sha256"])
            self.assertEqual(
                pp.digest(pp.BUNDLES / ref["archive"]), ref["archive_sha256"]
            )
        high = set(report["summary"]["source"]["higher_keys"])
        self.assertTrue(report["summary"]["same_groups"])
        self.assertEqual(len(high), 6)
        self.assertEqual(len(set(pairs) - high), 88)
        same_scale = {
            k for k, v in pairs.items() if v["scale"] == pairs[pp.REPLICA]["scale"]
        }
        self.assertEqual(same_scale - high, {pp.REPLICA})
        self.assertEqual(high, same_scale - {pp.REPLICA})

    def test_same_46527_xyz_different_annotation_canvas(self):
        sample, seg = pp.REPLICA.split("/")
        manifest = pp.read(pp.BUNDLES / (sample + ".json"))
        row = next(g for g in manifest["grids"] if g["segment"] == seg)
        with ZipFile(pp.BUNDLES / manifest["archive"]) as z:
            selected, meta = pp.zip_grid(z, row)
        with ZipFile(pp.RESULTS / "replica/PHerc0814-46527.zip") as z:
            doc = json.loads(z.read("manifest.json"))
            folder = doc["grid_directory"]
            hashes = {k: doc["sha256"][folder + "/" + k] for k in pp.FILES}
            pooled, other = pp.zip_grid(z, {"directory": folder, "sha256": hashes})
        np.testing.assert_array_equal(selected, pooled)
        self.assertNotEqual(meta["scale"], other["scale"])
        self.assertEqual(other["scale"], [0.2, 0.2])


if __name__ == "__main__":
    unittest.main()
