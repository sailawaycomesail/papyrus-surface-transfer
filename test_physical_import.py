# SPDX-License-Identifier: MIT
"""Portable pitch export checks, using only the included reference and scratch copies."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import physical_import as imp

try:
    import tifffile
except ImportError:
    tifffile = None

SITE = "20250928235954-1"


class StackChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent / "results" / "physical"
        meta = json.loads((root / "index.json").read_bytes())["sites"][SITE]
        with np.load(root / meta["file"], allow_pickle=False) as f:
            cls.ref = f["layers"]
            cls.args = {
                "site": SITE,
                "origin_rc": meta["origin_rc"],
                "xyz": f["xyz"],
                "normals": f["normals"],
            }

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.file = self.folder / "test.npy"

    def load(self, path, **kwargs):
        return imp.load_stack(path, **self.args, **kwargs)

    def test_fortran_npy(self):
        np.save(self.file, np.asfortranarray(self.ref))
        loaded, info = self.load(self.file)
        self.assertFalse(info["registration_checked"])
        self.assertIsNone(info["full_stack_matches"])
        result = imp.compare_stack(loaded, self.ref)
        self.assertEqual(result["status"], "exact")
        self.assertEqual(result["equal_pixels"], 88725)
        self.assertIsNone(result["first_difference_krc"])
        json.dumps([info, result], allow_nan=False)

    def test_full_digest_catches_change_outside_window(self):
        full = np.pad(self.ref, ((0, 0), (32, 31), (32, 31)))
        original = sha256(full.tobytes()).hexdigest()
        full[0, 0, 0] = 88
        np.save(self.file, full)
        a, info = self.load(self.file, stack_sha256=original)
        self.assertFalse(info["full_stack_matches"])
        self.assertEqual(info["crop_rc"], [32, 32])
        self.assertEqual(imp.compare_stack(a, self.ref)["status"], "exact")

    def test_reversal(self):
        result = imp.compare_stack(self.ref[::-1], self.ref)
        self.assertEqual(result["status"], "reversed")
        self.assertEqual(result["compared_planes"], 21)
        self.assertIsNone(result["reference_minus_input"])

    def test_shift_signs_and_overlap(self):
        for step in (-1, 1):
            shifted = np.roll(self.ref, -step, axis=0)
            shifted[-1 if step == 1 else 0] = 13
            result = imp.compare_stack(shifted, self.ref)
            self.assertEqual(result["status"], "shifted")
            self.assertEqual(result["reference_minus_input"], step)
            self.assertEqual(result["compared_planes"], 20)

    def test_near_match_is_not_an_order_diagnosis(self):
        changed = self.ref.copy()
        changed[11, 5, 23] ^= 1
        r = imp.compare_stack(changed, self.ref)
        self.assertEqual(r["status"], "different")
        self.assertEqual(r["equal_pixels"], 88724)
        self.assertEqual(r["first_difference_krc"], [11, 5, 23])

    def test_repeated_planes_are_ambiguous(self):
        a = np.zeros_like(self.ref)
        self.assertEqual(imp.compare_stack(a, a)["status"], "ambiguous")

    def test_bad_npy(self):
        for a in (self.ref[:20], self.ref.astype(np.uint16), np.array([None], object)):
            np.save(self.file, a)
            with self.assertRaises(ValueError):
                self.load(self.file)
        np.save(self.file, self.ref)
        self.file.write_bytes(self.file.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.load(self.file)

    def test_incomplete_zip(self):
        p = self.folder / "private.zip"
        with ZipFile(p, "x") as z:
            z.writestr("patch/map.json", "{}")
        with self.assertRaisesRegex(ValueError, "root") as error:
            self.load(p)
        self.assertNotIn(str(self.folder), str(error.exception))

    def fixture(self, include_normal=True):
        # A matching center padded with zeros, solely to exercise the container.
        stack = np.pad(self.ref, ((0, 0), (32, 31), (32, 31)))
        arrays = {"stack": stack}
        for key, value in (("xyz", self.args["xyz"]), ("normal", self.args["normals"])):
            if include_normal or key != "normal":
                arrays[key] = np.pad(
                    value.transpose(2, 0, 1).astype("<f4"), ((0, 0), (32, 31), (32, 31))
                )
        m = {
            "site": SITE,
            "segment": SITE.split("-")[0],
            "origin_rc": self.args["origin_rc"],
            "shape_rc": [128, 128],
            "sample": "PHerc0814",
            "volume": "20261223201937",
            "surface_plane": 10,
            "voxel_um": 9.362,
            "depth_um": imp.DEPTH.tolist(),
            "depth_voxels": (imp.DEPTH / 9.362).tolist(),
            "aligned_step": 0.05,
            "fine_layer_level": 0,
        }
        hashes = {}
        for k, a in arrays.items():
            tifffile.imwrite(self.folder / (k + ".tif"), a, photometric="minisblack")
            hashes[k] = sha256(a.tobytes()).hexdigest()
        if include_normal:
            m["files"] = {k + ".tif": {"array_sha256": h} for k, h in hashes.items()}
        else:
            m["array_sha256"] = hashes
        (self.folder / "map.json").write_text(json.dumps(m))
        return m, stack

    @unittest.skipUnless(tifffile, "TIFF checks need tifffile")
    def test_bare_tiff(self):
        p = self.file.with_suffix(".tiff")
        tifffile.imwrite(p, self.ref, photometric="minisblack")
        a, info = self.load(p)
        self.assertIsNone(info["stack_digest_matches"])
        self.assertFalse(info["xyz_checked"])
        np.testing.assert_array_equal(a, self.ref)
        for wrong in (self.ref[:-1], self.ref.astype(np.uint16)):
            tifffile.imwrite(p, wrong, photometric="minisblack")
            with self.assertRaises(ValueError):
                self.load(p)

    @unittest.skipUnless(tifffile, "TIFF checks need tifffile")
    def test_browser_zip_has_no_signed_normal_file(self):
        self.fixture(include_normal=False)
        p = self.folder / "matched.zip"
        with ZipFile(p, "x", compression=ZIP_DEFLATED) as z:
            for k in ("stack.tif", "xyz.tif", "map.json"):
                z.write(self.folder / k, k)
        a, info = self.load(p)
        self.assertTrue(info["xyz_checked"])
        self.assertTrue(info["registration_checked"])
        self.assertFalse(info["normals_checked"])
        self.assertTrue(info["stack_digest_matches"])
        np.testing.assert_array_equal(a, self.ref)

    @unittest.skipUnless(tifffile, "TIFF checks need tifffile")
    def test_folder_exposes_digest_mismatch_and_order(self):
        _, stack = self.fixture()
        tifffile.imwrite(
            self.folder / "stack.tif", stack[::-1], photometric="minisblack"
        )
        a, info = self.load(self.folder)
        self.assertFalse(info["stack_digest_matches"])
        self.assertTrue(info["normals_checked"])
        self.assertEqual(imp.compare_stack(a, self.ref)["status"], "reversed")

    @unittest.skipUnless(tifffile, "TIFF checks need tifffile")
    def test_wrong_registration(self):
        m, _ = self.fixture()
        for update in (
            {"site": SITE[:-1] + "2"},
            {"origin_rc": [0, 0]},
            {"volume": "other"},
            {"aligned_step": 0.20},
            {"depth_um": m["depth_um"][::-1]},
            {"depth_voxels": [0.0] * 21},
        ):
            (self.folder / "map.json").write_text(json.dumps({**m, **update}))
            with self.assertRaises(ValueError):
                self.load(self.folder)

    @unittest.skipUnless(tifffile, "TIFF checks need tifffile")
    def test_wrong_geometry_even_with_matching_sidecar_digest(self):
        m, _ = self.fixture()
        for field in ("normal", "xyz"):
            path = self.folder / (field + ".tif")
            old = path.read_bytes()
            original = m["files"][path.name]["array_sha256"]
            a = -tifffile.imread(path)
            tifffile.imwrite(path, a, photometric="minisblack")
            m["files"][path.name]["array_sha256"] = sha256(
                a.astype("<f4").tobytes()
            ).hexdigest()
            (self.folder / "map.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, field):
                self.load(self.folder)
            path.write_bytes(old)
            m["files"][path.name]["array_sha256"] = original
        (self.folder / "normal.tif").unlink()
        with self.assertRaisesRegex(ValueError, "requires normal"):
            self.load(self.folder)


if __name__ == "__main__":
    unittest.main()
