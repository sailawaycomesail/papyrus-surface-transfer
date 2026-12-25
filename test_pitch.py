"""Offline tests on constructed control grids. No external data or renderer needed."""

import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

import pitch


def surface():
    # Horizontal displacement (3,0,4) has length 5. Vertical edges have length 2.
    y, x = np.indices((4, 6))
    return np.stack([3 * x, 2 * y, 4 * x + 7], axis=-1).astype("f4")


def contents(path):
    return {f.name: f.read_bytes() for f in path.iterdir()}


class Statistics(unittest.TestCase):
    def test_axis_order_lengths_units_and_extent(self):
        g = surface()
        measured = pitch.measure(g, [0.25, 0.1], 4, 2)
        self.assertEqual(measured["scale_xy"], [0.25, 0.1])
        self.assertEqual(measured["positive_edges_xy"], [20, 18])
        self.assertEqual(measured["median_edge_xy_voxels"], [5, 2])
        self.assertEqual(measured["native_pitch_xy_um"], [5, 0.8])
        self.assertEqual(measured["step_xy"], [0.1, 0.25])
        self.assertEqual(measured["native_shape_rc"], [40, 24])
        self.assertEqual(measured["target_shape_rc"], [16, 60])
        self.assertEqual(measured["valid_cells"], 15)
        self.assertEqual(measured["axes"]["x"]["relative_mad"], 0)
        self.assertEqual(
            measured["axes"]["y"]["target_pitch_um_p05_p50_p95"], [2, 2, 2]
        )
        np.testing.assert_array_equal(g, surface())
        self.assertEqual(pitch.extent((7, 5), [2, 2]), [4, 3])
        # The float32 increment is just above 0.4, so 5 / float32(0.4) < 12.5.
        self.assertEqual(pitch.extent((5, 5), [0.4, 0.4]), [12, 12])

    def test_even_median_variable_spacing_and_repeated_lengths(self):
        y, x = np.indices((2, 3))
        g = np.stack([np.array([0, 1, 6])[x], y, 0 * x], axis=-1)
        out = pitch.measure(g, [1, 1], 2, 3)
        self.assertEqual(out["positive_edges_xy"], [4, 3])
        self.assertEqual(out["median_edge_xy_voxels"], [3, 1])
        self.assertEqual(out["step_xy"], [0.5, 1.5])
        self.assertEqual(out["axes"]["x"]["native_pitch_um_p05_p50_p95"], [2, 6, 10])
        self.assertAlmostEqual(out["axes"]["x"]["relative_mad"], 2 / 3)

    def test_irregular_holes_and_isolated_edges_against_direct_enumeration(self):
        g = surface()
        g[0, 1, 0] = -1
        g[1, 0, 2] = np.inf
        g[1, 2, 1] = np.nan
        g[3, 4] = g[3, 3]
        before = g.copy()
        out = pitch.measure(g, [0.1, 0.2], 9.362, 9.596)
        self.assertEqual(out["missing_vertices"], 3)
        self.assertEqual(out["axes"]["x"]["zero_edges"], 1)
        for axis, (dr, dc) in enumerate([(0, 1), (1, 0)]):
            distances = []
            for r in range(len(g) - dr):
                for c in range(g.shape[1] - dc):
                    a, b = g[r, c].astype(float), g[r + dr, c + dc].astype(float)
                    if (
                        all(np.isfinite(v) and v >= 0 for v in (*a, *b))
                        and (a != b).any()
                    ):
                        distances.append(
                            sum((i - j) ** 2 for i, j in zip(a, b, strict=True)) ** 0.5
                        )
            self.assertEqual(out["positive_edges_xy"][axis], len(distances))
            self.assertAlmostEqual(
                out["step_xy"][axis], 9.596 / (np.median(distances) * 9.362)
            )
        np.testing.assert_array_equal(g, before)
        json.dumps(out, allow_nan=False)

    def test_no_edges_and_no_cells(self):
        g = surface()
        g[:, 1::2] = -1
        a = pitch.measure(g, [0.2, 0.2], 9.362, 9.596)
        self.assertEqual(a["step_xy"][0], None)
        self.assertEqual(a["positive_edges_xy"], [0, 9])
        self.assertIsNone(a["target_shape_rc"])
        self.assertEqual(a["valid_cells"], 0)
        g[:] = -1
        b = pitch.measure(g, [1, 1], 1)
        self.assertEqual(b["native_pitch_xy_um"], [None, None])
        self.assertIsNone(b["step_xy"])
        self.assertTrue(b["warnings"])
        json.dumps(b, allow_nan=False)

    def test_triangle_folds_and_collapses(self):
        g = np.array([[[1, 1, 0], [3, 3, 0]], [[1, 3, 0], [3, 1, 0]]])
        a = pitch.measure(g, [1, 1], 1)
        self.assertEqual(
            (a["complete_cells"], a["valid_cells"], a["opposed_cells"]), (1, 0, 1)
        )
        g[..., 1] = 2
        b = pitch.measure(g, [1, 1], 1)
        self.assertEqual((b["valid_cells"], b["collapsed_cells"]), (0, 1))

    def test_bad_inputs(self):
        for v in [False, 0, -1, "2", np.nan, np.inf]:
            with self.subTest(v=v), self.assertRaises(ValueError):
                pitch.measure(surface(), [1, v], 1)
            with self.assertRaises(ValueError):
                pitch.measure(surface(), [1, 1], v)
            with self.assertRaises(ValueError):
                pitch.measure(surface(), [1, 1], 1, v)
        for v in [
            surface()[0],
            surface()[0:1],
            surface()[:, :, :2],
            np.ma.array(surface()),
            surface().astype(complex),
        ]:
            with self.assertRaises(ValueError):
                pitch.measure(v, [1, 1], 1)

    def test_fractional_roundtrip(self):
        old, new = [0.25, 0.1], [0.1, 0.25]
        uv = np.array([[0.0, 0.0], [3.0, 1.25]])
        for center in (False, True):
            mapped = pitch.convert_uv(uv, old, new, centered=center)
            expected = [0.75, -0.3] if center else [0, 0]
            np.testing.assert_allclose(mapped[0], expected)
            np.testing.assert_allclose(
                pitch.convert_uv(mapped, new, old, centered=center), uv, atol=1e-14
            )
        with self.assertRaises(ValueError):
            pitch.convert_uv([1, 2, 3], old, new)


class LocalCopy(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "original.tifxyz"
        self.src.mkdir()
        self.out = self.root / "alternate.tifxyz"
        self.meta = {
            "format": "tifxyz",
            "scale": [0.25, 0.1],
            "uuid": "original",
            "type": "seg",
            "provenance": {"project": "test"},
            "credits": "Test contributor",
            "bbox": [[0] * 3, [0] * 3],
        }
        self.metadata(self.meta)
        for i, k in enumerate("xyz"):
            tifffile.imwrite(
                self.src / (k + ".tif"),
                surface()[..., i],
                metadata=None,
                compression="deflate",
            )

    def metadata(self, meta):
        (self.src / "meta.json").write_text(
            json.dumps(meta, indent=4) + "\n", encoding="utf-8"
        )

    def test_copy_mask_credits_and_receipt(self):
        mask = np.full(surface().shape[:2], 255, "u1")
        mask[1, 2] = 0
        tifffile.imwrite(self.src / "mask.tif", mask)
        (self.src / "DATA.md").write_bytes(b"Credit and terms\n")
        old = contents(self.src)
        report = pitch.inspect_grid(self.src, 4, 2, self.out)
        self.assertEqual(report["valid_vertices"], 23)
        self.assertEqual(report["valid_cells"], 11)
        self.assertEqual(report["positive_edges_xy"], [18, 16])
        self.assertEqual(contents(self.src), old)
        new = contents(self.out)
        receipt = json.loads(new["pitch.json"])
        self.assertEqual(receipt["source_meta_json"].encode(), old["meta.json"])
        self.assertEqual(
            receipt["source_meta_sha256"], sha256(old["meta.json"]).hexdigest()
        )
        self.assertEqual(
            receipt["new_meta_sha256"], sha256(new["meta.json"]).hexdigest()
        )
        self.assertNotIn(str(self.root), new["pitch.json"].decode())
        meta = json.loads(new["meta.json"])
        self.assertEqual(
            meta,
            {
                **self.meta,
                "scale": [0.1, 0.25],
                "uuid": "alternate",
                "bbox": [[0, 0, 7], [15, 6, 27]],
            },
        )
        for k in old.keys() - {"meta.json"}:
            self.assertEqual(old[k], new[k])
            self.assertEqual(receipt["copied_sha256"][k], sha256(old[k]).hexdigest())
        np.testing.assert_allclose(
            receipt["uv_conversion"]["output_to_source_xy"], [0.4, 2.5]
        )
        copy = pitch.inspect_grid(self.out, 4)
        self.assertEqual(copy["native_pitch_xy_um"], [2, 2])
        self.assertEqual(copy["valid_vertices"], 23)
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.out, 4, 1, self.root / "again.tifxyz")

    def test_degenerate_or_extreme(self):
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.src, 4, 1e-60, self.out)
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.src, 4, 1e9, self.out)
        for k in "xyz":
            tifffile.imwrite(self.src / (k + ".tif"), np.ones((4, 6), "f4"))
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.src, 4, 2, self.out)
        self.assertFalse(self.out.exists())

    def test_no_overwrite_or_source_mutation(self):
        self.out.mkdir()
        before = contents(self.src)
        unsafe = [
            self.out,
            self.src,
            self.src / "nested.tifxyz",
            self.root / "unused",
            self.root / "other" / self.src.name,
        ]
        for dest in unsafe:
            with self.subTest(dest=dest), self.assertRaises(ValueError):
                pitch.inspect_grid(self.src, 4, 2, dest)
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.src, 4, None, self.root / "unnamed.tifxyz")
        self.assertEqual(contents(self.src), before)
        self.assertEqual(contents(self.out), {})

    def test_normalize_parents_without_mutating_source(self):
        before = contents(self.src)
        path = self.src / "nonexistent" / ".." / ".." / self.out.name
        pitch.inspect_grid(self.src, 4, 2, path)
        self.assertEqual(contents(self.src), before)
        self.assertTrue((self.out / "pitch.json").is_file())

    def test_unrecognized_companions_and_metadata(self):
        extra = self.src / "ink.tif"
        extra.write_bytes(b"unrelated existing raster")
        self.assertTrue(pitch.inspect_grid(self.src, 4)["warnings"])
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.src, 4, 2, self.out)
        extra.unlink()
        self.metadata({**self.meta, "channels": {"ink": "ink.tif"}})
        with self.assertRaises(ValueError):
            pitch.inspect_grid(self.src, 4, 2, self.out)
        self.assertFalse(self.out.exists())

    def test_reject_ambiguous_inputs(self):
        for value in [
            "{}",
            '{"format":"tifxyz","scale":[1,2],"scale":[1,1]}',
            '{"format":"tifxyz","scale":[1,2],"area":NaN}',
        ]:
            (self.src / "meta.json").write_text(value, encoding="utf-8")
            with self.assertRaises(ValueError):
                pitch.inspect_grid(self.src, 1)
        self.metadata(self.meta)
        for a in [
            np.zeros((3, 4), "f4"),
            np.ones((4, 6), "u1"),
            np.ones((2, 4, 6), "f4"),
        ]:
            tifffile.imwrite(self.src / "x.tif", a, photometric="minisblack")
            with self.assertRaises(ValueError):
                pitch.inspect_grid(self.src, 1)

    def test_mask_dimensions_and_binary_values(self):
        for a in [np.zeros((4, 7), "u1"), np.full((4, 6), 7, "u1")]:
            tifffile.imwrite(self.src / "mask.tif", a, photometric="minisblack")
            with self.assertRaises(ValueError):
                pitch.inspect_grid(self.src, 1)

    def test_standalone_cli(self):
        # No repository modules are available in this temporary directory.
        script = self.root / "pitch.py"
        script.write_bytes(Path(pitch.__file__).read_bytes())
        cmd = [sys.executable, "-B", str(script), str(self.src), "--voxel-um", "4"]
        before = contents(self.src)
        run = subprocess.run(cmd, cwd=self.root, capture_output=True, check=True)
        self.assertEqual(json.loads(run.stdout)["native_pitch_xy_um"], [5, 0.8])
        self.assertEqual(contents(self.src), before)
        cmd.extend(["--target-um", "2", "--output", str(self.out)])
        result = subprocess.run(cmd, cwd=self.root, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)["output"]["uuid"], "alternate")
        retry = subprocess.run(cmd, cwd=self.root, capture_output=True, check=False)
        self.assertNotEqual(retry.returncode, 0)
        self.assertEqual(contents(self.src), before)


if __name__ == "__main__":
    unittest.main()
