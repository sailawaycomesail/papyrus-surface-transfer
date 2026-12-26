"""Offline tests for the paired texture trial and the optional depth check."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numcodecs import blosc

import paired_coords as coords
import paired_lag as lag
import paired_layers as layers
import paired_view as view
import paired_window as trial


class TestAddresses(unittest.TestCase):
    def test_row_column_convention(self):
        rc = coords.target_pixels([2, 7])
        self.assertEqual(rc.shape, (64, 64, 2))
        np.testing.assert_array_equal(rc[0, 0], [288, 928])
        np.testing.assert_array_equal(rc[-1, -1], [351, 991])

    def test_bilinear_scalar_and_vector(self):
        x = np.arange(12).reshape(3, 4)
        rc = np.array([[1.25, 2.5], [0, 1]])
        np.testing.assert_allclose(coords.interpolate(x, rc), [7.5, 1])
        np.testing.assert_allclose(
            coords.interpolate(np.stack((x, -x), axis=-1), rc), [[7.5, -7.5], [1, -1]]
        )

    def test_interpolation_requires_all_four_corners(self):
        for rc in ([-0.01, 0], [1, -1], [2, 1], [1, 3]):
            with self.subTest(rc=rc), self.assertRaisesRegex(ValueError, "neighbor"):
                coords.interpolate(np.zeros((3, 4)), np.array([rc]))

    def test_tile_limits(self):
        layer = {"shape": [2, 257, 255], "dimension_separator": ".", "key": "v/.zarray"}
        self.assertEqual(layers.tile_key(layer, [1, 0]), "v/0.1.0")
        for tile in ([-1, 0], [0, -1], [2, 0], [0, 1]):
            with (
                self.subTest(tile=tile),
                self.assertRaisesRegex(ValueError, "Incomplete"),
            ):
                layers.tile_key(layer, tile)

    def test_tile_boundary_footprint(self):
        grids = {k: np.array([[[127.5, 255.25]]]) for k in coords.METHODS}
        self.assertEqual(coords.footprints(grids), [[0, 1], [0, 2], [1, 1], [1, 2]])

    def test_address_pin_precedes_sampling(self):
        seg, win = next(layers.windows())
        for change in ({"prediction": "0" * 64}, {"chunks": []}):
            with self.assertRaisesRegex(ValueError, "Address mismatch"):
                layers.crops(
                    seg, {**win, **change}, lambda *_: self.fail("unexpected read")
                )


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "shape": [2, 128, 128],
            "chunks": [2, 128, 128],
            "dtype": "|u1",
            "filters": None,
            "zarr_format": 2,
            "compressor": None,
        }
        self.b = bytes([5]) * (128**2) + bytes([8]) * (128**2)

    def test_raw_stack(self):
        np.testing.assert_array_equal(
            layers.decode(self.b, self.meta), np.full((128, 128), 6.5)
        )
        with self.assertRaisesRegex(ValueError, "Wrong stack size"):
            layers.decode(self.b[:-1], self.meta)

    def test_blosc_stack_and_sizes(self):
        self.meta["compressor"] = {"id": "blosc", "clevel": 3}
        b = blosc.compress(self.b, b"lz4", 3, typesize=1)
        np.testing.assert_array_equal(
            layers.decode(b, self.meta), np.full((128, 128), 6.5)
        )
        for damaged in (b[:15], b[:-1], b[:4] + b"\x00" * 4 + b[8:]):
            with self.assertRaisesRegex(ValueError, "Blosc size mismatch"):
                layers.decode(damaged, self.meta)

    def test_unsupported_layout(self):
        for change in (
            {"dtype": "<u2"},
            {"filters": []},
            {"chunks": [1, 128, 128]},
            {"zarr_format": 3},
            {"compressor": {"id": "other"}},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "Unsupported"),
            ):
                layers.decode(self.b, {**self.meta, **change})

    def test_descriptor_integrity(self):
        seg, _ = next(layers.windows())
        with self.assertRaisesRegex(ValueError, "Changed array header"):
            layers.tile_reader(seg, lambda _: b"{}")

    def test_minimum_support(self):
        x = np.broadcast_to(np.indices((64, 64))[0].astype(float), (6, 64, 64))
        keep = np.ones((64, 64), bool)
        keep[:16] = False
        self.assertAlmostEqual(layers.grade(x, keep)["detail"]["villa"], 1)
        keep[16, 0] = False
        self.assertIn("failure", layers.grade(x, keep))
        with self.assertRaisesRegex(ValueError, "complete"):
            view.scaled(x, keep)

    def test_bad_intensities_and_constant(self):
        a = np.zeros((6, 64, 64))
        keep = np.ones((64, 64), bool)
        self.assertEqual(layers.grade(a, keep)["failure"], "constant view")
        a[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid intensities"):
            layers.grade(a, keep)
        with self.assertRaisesRegex(ValueError, "layout"):
            layers.grade(a[:5], keep)


class TestStorage(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.key = "PHercTest/segment/surface-volumes/demo.zarr/2/0.1.2"
        self.path = self.root / self.key
        self.path.parent.mkdir(parents=True)
        self.pin = {"bytes": 3, "sha256": sha256(b"abc").hexdigest()}

    def test_missing_stays_offline(self):
        with (
            patch.object(trial, "urlopen", side_effect=AssertionError("network")),
            self.assertRaisesRegex(ValueError, "Missing local"),
        ):
            trial.object_bytes(self.root, self.key, self.pin)
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "--cache"):
            trial.Inputs(fetch=True)

    def test_never_overwrite_changed_object(self):
        with patch.object(trial, "urlopen", side_effect=AssertionError("network")):
            for data in (b"abd", b"abcd"):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    trial.object_bytes(self.root, self.key, self.pin, True)
                self.assertEqual(self.path.read_bytes(), data)
            self.path.write_bytes(b"abc")
            self.assertEqual(
                trial.object_bytes(self.root, self.key, self.pin, True), b"abc"
            )

    def test_reject_path_escape(self):
        for part in ("../x", "a//b", "./x", "x:y", r"x\y"):
            with (
                self.subTest(part=part),
                self.assertRaisesRegex(ValueError, "Invalid key"),
            ):
                trial.object_bytes(
                    self.root, self.key.replace("segment", part), self.pin
                )

    def test_symlink_cache_entry(self):
        (self.root / "x").write_bytes(b"abc")
        try:
            self.path.symlink_to(self.root / "x")
        except (NotImplementedError, OSError):
            self.skipTest("Symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            trial.object_bytes(self.root, self.key, self.pin)

    def test_changed_snapshots(self):
        with self.assertRaisesRegex(ValueError, "Release file"):
            trial.document("scores.json", "f" * 64)
        with patch.object(layers, "DATA", self.root):
            (self.root / "plan.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Unexpected plan"):
                layers.plan()
        (self.root / "sources.json").write_bytes(
            (trial.DATA / "sources.json").read_bytes()
        )
        (self.root / "sums.u16").write_bytes(b"\0")
        with (
            patch.object(trial, "DATA", self.root),
            self.assertRaisesRegex(ValueError, "differs"),
        ):
            trial.Inputs()


class TestReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc, cls.pictures = trial.run(trial.Inputs())

    def test_summary(self):
        z = self.doc["summary"]["all"]["detail"]
        self.assertEqual((z["planned"], z["scored"]), (52, 48))
        self.assertEqual((z["affine"]["wins"], z["affine"]["losses"]), (47, 1))
        self.assertAlmostEqual(z["affine"]["median_gain"], 0.09429454)
        self.assertEqual(self.doc["summary"]["group"]["check"]["detail"]["scored"], 15)
        self.assertTrue(
            all(r["pixels"] == 4096 for r in self.doc["rows"] if "detail" in r)
        )

    def test_unavailable(self):
        failed = [r["failure"] for r in self.doc["rows"] if "failure" in r]
        self.assertEqual(failed.count("missing input object"), 3)
        self.assertEqual(failed.count("fewer than 3072 shared pixels"), 1)
        d, p = trial.run(trial.Inputs(), "20240304144031", 7)
        self.assertEqual(d["summary"]["all"]["detail"], {"scored": 0, "planned": 1})
        self.assertEqual(p, [(None, None)])
        self.assertNotIn(b'"img":', view.gallery(d, p))

    def test_focus_and_invalid_selection(self):
        doc, _ = trial.run(trial.Inputs(), *lag.CASE)
        self.assertEqual(len(doc["rows"]), 1)
        a = doc["rows"][0]["detail"]
        self.assertGreater(a["affine"], a["villa"])
        with self.assertRaisesRegex(ValueError, "No selected"):
            trial.run(trial.Inputs(), "unknown", 7)

    def test_gallery(self):
        b = view.gallery(self.doc, self.pictures)
        self.assertEqual(b, (trial.DATA / "compare.html").read_bytes())
        self.assertIn(b"default-src 'none'", b)
        self.assertNotIn(b"fetch(", b)

    def test_ties_and_gaps(self):
        rows = [{"failure": "absent"}]
        for x in (0.2, 0.3, 0.4):
            rows.append(
                {"detail": {k: x if k == "villa" else 0.3 for k in coords.METHODS}}
            )
        a = layers.aggregate(rows, "detail")["affine"]
        self.assertEqual((a["wins"], a["ties"], a["losses"]), (1, 1, 1))
        self.assertEqual(a["median_gain"], 0)


class TestDepth(unittest.TestCase):
    def test_signed_lags(self):
        x = np.random.default_rng(601).standard_normal((109, 64, 64))
        y = np.roll(x, 2, axis=0)
        y[:, :16] = np.roll(x[:, :16], -2, axis=0)
        peak, r, zero = lag.compare(x, y, start=48, stop=60, span=3)
        np.testing.assert_array_equal(peak, np.repeat([[-2], [2], [2], [2]], 4, axis=1))
        np.testing.assert_allclose(r, 1)
        self.assertTrue((zero < r).all())

    def test_lag_support(self):
        x = np.zeros((109, 64, 64))
        with self.assertRaisesRegex(ValueError, "Constant depth"):
            lag.compare(x, x, start=47, stop=50, span=1)
        with self.assertRaisesRegex(ValueError, "Invalid depth"):
            lag.compare(x, x, start=1, stop=50, span=3)


if __name__ == "__main__":
    unittest.main()
