"""Offline checks for demo sampling, model choice, array orientation and provenance."""

import json
import unittest

import numpy as np
from demo import (
    DEPTH,
    HALF,
    METHODS,
    OUT,
    SAMPLES,
    SIZE,
    VIEWS,
    Sampler,
    coordinates,
    geometry,
    interpolate_grid,
    nearest_complete,
    normal_lags,
)
from mesh import RESULTS, read_registration
from PIL import Image
from scipy.ndimage import map_coordinates
from selection import choose


class Fake:
    def __init__(self):
        self.shape = (128, 128, 128)
        self.data = np.random.default_rng(959).integers(
            0, 256, size=self.shape, dtype=np.uint8
        )

    def chunk(self, zyx):
        return self.data[tuple(slice(64 * k, 64 * (k + 1)) for k in zyx)]


class DemoTests(unittest.TestCase):
    def test_trilinear_at_all_octants_and_boundaries(self):
        f = Fake()
        sampler = Sampler(f, 2)
        xyz = np.array(
            [[[63.7, 63.9, 63.1], [0, 0, 0]], [[92.4, 63.1, 9.5], [64, 63, 62]]]
        )
        actual = sampler.get(xyz)
        expected = map_coordinates(
            f.data.astype(float), xyz[..., ::-1].transpose(2, 0, 1), order=1
        )
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        self.assertEqual(len(sampler.digests), 8)
        for point in ([127, 0, 0], [-0.1, 0, 0], [1, 1, np.nan]):
            with self.assertRaises(ValueError):
                sampler.get(np.asarray(point))

    def test_nearest_complete_grid_is_deterministic(self):
        m = np.ones((9, 9), bool)
        m[4, 4] = False
        np.testing.assert_array_equal(nearest_complete(m, [4, 4], 2), [2, 4])
        with self.assertRaises(ValueError):
            nearest_complete(m, [4, 4], 8)
        with self.assertRaises(ValueError):
            nearest_complete(m, [4, 4], 3)

    def test_uv_and_normal_directions(self):
        controls = np.array([[[7, 1, 5], [9, 1, 5]], [[7, 5, 5], [9, 5, 5]]])
        dense = interpolate_grid(controls, 4)
        np.testing.assert_allclose(dense[2, 2], [8, 3, 5])
        np.testing.assert_allclose(geometry(dense)[2, 2], [0, 0, 1])
        with self.assertRaises(ValueError):
            geometry(np.zeros((3, 3, 3)))
        y, x = np.indices((SIZE, SIZE))
        points = coordinates(np.stack([x, y, x * 0 + 110], axis=-1))
        for key, coord in {
            "surface": (1, HALF, HALF),
            "row": (DEPTH, HALF),
            "column": (DEPTH, HALF),
            "xy": (1, 120, HALF),
        }.items():
            np.testing.assert_allclose(points[key][coord], [HALF, HALF, 110])
        np.testing.assert_allclose(
            points["row"][DEPTH + 2, HALF + 8], [HALF + 8, HALF, 112]
        )
        np.testing.assert_allclose(
            points["column"][DEPTH - 2, HALF + 8], [HALF, HALF + 8, 108]
        )

    def test_normal_offset_sign_and_blank(self):
        a = np.random.default_rng(69).normal(size=(2 * DEPTH + 1, 51))
        for dz in [-24, -1, 0, 7, 24]:
            self.assertEqual(normal_lags(a, np.roll(a, dz, axis=0))["best_offset"], dz)
        self.assertIsNone(normal_lags(a, a * 0)["best_offset"])

    def test_native_audits_match_manifests(self):
        affine = json.loads((OUT / "villa-readback.json").read_text())
        chosen = json.loads((OUT / "villa-selected.json").read_text())
        for doc in [affine, chosen]:
            files = doc["files"]
            self.assertEqual(doc["grids"], len(files))
            self.assertEqual(
                doc["valid_vertices"], sum(v["n_valid"] for v in files.values())
            )
            self.assertEqual(
                doc["missing_vertices"], sum(v["n_missing"] for v in files.values())
            )
            for v in files.values():
                self.assertEqual(v["n_valid"] + v["n_missing"], np.prod(v["shape"]))
                self.assertEqual(len(v["xyz_float32_le_sha256"]), 64)
        keys = set()
        for archive, entry in chosen["archives"].items():
            sample = archive.split("-on-")[0]
            manifest = json.loads((RESULTS / "selected" / f"{sample}.json").read_text())
            self.assertEqual(manifest["archive"], archive)
            self.assertEqual(manifest["method"], entry["method"])
            self.assertEqual(manifest["target"], entry["target"])
            self.assertEqual(len(manifest["grids"]), entry["grids"])
            for row in manifest["grids"]:
                key = sample + "/" + row["segment"]
                keys.add(key)
                rec = chosen["files"][key]
                self.assertEqual(rec["method"], entry["method"])
                self.assertEqual(rec["n_valid"], row["retained"])
                self.assertEqual(rec["directory"], row["directory"])
        self.assertEqual(keys, set(chosen["files"]))

    def test_rendered_files(self):
        for sample in SAMPLES:
            root = OUT / sample
            d = json.loads((root / "metrics.json").read_text())
            self.assertEqual(d["selected"], choose(read_registration(sample))["method"])
            for v in VIEWS:
                view = d["views"][v]
                self.assertEqual(list(view["methods"]), list(METHODS))
                self.assertGreater(view["window"][1], view["window"][0])
                for name in METHODS:
                    with Image.open(root / f"{v}-{name}.png") as im:
                        self.assertEqual(im.mode, "L")
                        self.assertEqual(im.size, tuple(view["shape"][::-1]))
                        im.verify()
            hashes = json.loads((root / "decoded-sha256.json").read_text())
            for key in ["old_id", "new_id"]:
                self.assertEqual(len(hashes[d[key]]), d["n_read_chunks"][key])


if __name__ == "__main__":
    unittest.main()
