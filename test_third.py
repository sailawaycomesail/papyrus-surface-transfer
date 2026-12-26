# SPDX-License-Identifier: MIT
"""Offline geometry, safety and CLI-core regressions. No scan or live r2 access."""

import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import field_return as field
import fine_projection as fine
import fine_return as app
import numpy as np


def identity(upper=5000.0):
    return {
        "transformation_matrix": np.eye(3, 4),
        "deformation": {
            "centre": np.zeros(3),
            "scale": 1.0,
            "control_points": list(product((0.0, upper), repeat=3)),
            "affine": np.zeros((4, 3)),
            "weights": np.zeros((8, 3)),
        },
    }


class Temporary(unittest.TestCase):
    def setUp(self):
        job = TemporaryDirectory()
        self.addCleanup(job.cleanup)
        self.tmp = Path(job.name).resolve()
        block = patch(
            "requests.Session.request", side_effect=AssertionError("Unexpected network")
        )
        self.no_network = block.start()
        self.addCleanup(block.stop)


class Projection(Temporary):
    def setUp(self):
        super().setUp()
        self.t = identity()
        y, x = np.indices((165, 126))
        self.a = np.stack((x + 100, y + 100, np.full_like(x, 20)), -1).astype("<f4")
        self.a[:4, :3] = -1

    def test_directed_spline(self):
        t = self.t
        t["transformation_matrix"][0] = [1.5, 0, 0, 20]
        b = t["deformation"]
        b["centre"][:] = [1, 1, 1]
        b["scale"] = 2.0
        b["affine"][0] = [1, 2, 3]
        b["affine"][1, 1] = 4
        b["weights"][0, 2] = 3
        # The normalized radius from control zero is 5/2.
        np.testing.assert_array_equal(fine.forward([[3, 4, 0]], t), [[25.5, 10, -4.5]])
        self.assertEqual(fine.forward(np.zeros((0, 3)), t).shape, (0, 3))
        with self.assertRaises(ValueError):
            fine.forward([[3, 4, np.nan]], t)

    def test_identity_holes_and_immutability(self):
        after = self.a.copy()
        after[85, 75, 2] += 0.25
        self.a.setflags(write=False)
        after.setflags(write=False)
        out, rec = fine.place(self.a, after, self.a, self.t)
        self.assertEqual(rec["changed"], 1)
        self.assertEqual(rec["cells_checked"], 64)
        self.assertEqual(rec["retained"], 165 * 126 - 12)
        self.assertEqual(rec["max_motion_fine_voxels"], 0.25)
        self.assertEqual(after.tobytes(), out.tobytes())
        self.assertFalse(np.shares_memory(self.a, out))
        _, rec = fine.place(self.a, self.a, self.a, self.t)
        self.assertEqual(rec["max_motion_um"], 0)

    def test_unsupported_motion(self):
        for index, v in (
            ((85, 75), [175, 185, np.nan]),
            ((85, 75), [-1, -1, -1]),
            ((85, 75), [176, 185, 20]),  # Collapse onto adjacent vertex.
            ((85, 75), [175, 185, 25]),
            ((81, 72), [172, 181, 20.1]),
            ((0, 0), [-1, 1, -1]),
        ):
            after = self.a.copy()
            after[index] = v
            with self.subTest(index=index, value=v), self.assertRaises(ValueError):
                fine.place(self.a, after, self.a, self.t)

    def test_registration_and_support(self):
        base = self.a.copy()
        base[100, 100, 0] += 1
        with self.assertRaisesRegex(ValueError, "Reprojection"):
            fine.place(self.a, self.a, base, self.t)
        with self.assertRaisesRegex(ValueError, "hull"):
            fine.place(self.a, self.a, self.a, identity(100))
        self.a[81, 71] = -1
        with self.assertRaisesRegex(ValueError, "surrounding"):
            fine.place(self.a, self.a, self.a, self.t)

    def test_rounding_loss(self):
        self.t["transformation_matrix"][2, 3] = 15000
        base = self.a.copy()
        base[base[..., 0] >= 0, 2] += 15000
        after = self.a.copy()
        after[85, 75, 2] = np.nextafter(np.float32(20), np.float32(21))
        with self.assertRaisesRegex(ValueError, "lost"):
            fine.place(self.a, after, base, self.t)

    def test_writer_identity_and_no_overwrite(self):
        path = self.tmp / "tiny.tifxyz"
        header = fine.write_grid(path, self.a, "demo", "42", [0.01, 0.02])
        out, m = field.read_grid(path, [165, 126])
        self.assertEqual(m, header)
        self.assertEqual(m["tiff_dimensions"], [126, 165])
        self.assertEqual(
            m["uuid"], field.numeric_id({"volume": "42", "surface": "demo"})
        )
        self.assertEqual(m["coordinates"], {"volume_uuid": "42", "scale_factor": 1.0})
        self.assertEqual(m["bbox"], [[100, 100, 20], [225, 264, 20]])
        self.assertEqual(out.tobytes(), self.a.tobytes())
        with self.assertRaises(ValueError):
            fine.write_grid(path, self.a, "other", "42", [1, 1])


class Downloads(Temporary):
    def test_offline_absence_and_invalid_partial_cache(self):
        cache = self.tmp / "cache"
        with self.assertRaises(FileNotFoundError):
            app.source_files(cache)
        self.assertFalse(cache.exists())
        cache.mkdir()
        # A late corrupt item must fail even when earlier items are missing.
        name = list(app.FILES)[-1]
        (cache / name).write_bytes(bytes(app.SIZES[name]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            app.source_files(cache, fetch=True)
        self.no_network.assert_not_called()
        self.assertEqual([name], [p.name for p in cache.iterdir()])

    def test_fetch_uses_only_pins(self):
        cache = self.tmp / "cache"
        name = "r2-transform.json"
        raw = b"abcd"
        with (
            patch.dict(app.FILES, {name: "https://example.invalid/"}, clear=True),
            patch.dict(app.PINS, {name: app.digest(raw)}),
            patch.dict(app.SIZES, {name: 4}),
            patch("requests.Session.get") as get,
            patch.object(fine, "inputs", return_value="parsed"),
        ):
            reply = get.return_value.__enter__.return_value
            reply.status_code = 200
            reply.headers = {"Content-Length": "4"}
            reply.raw.read.return_value = b"abce"
            with self.assertRaises(ValueError):
                app.source_files(cache, True)
            self.assertFalse(cache.exists())
            reply.raw.read.return_value = raw
            reply.status_code = 302
            with self.assertRaises(ValueError):
                app.source_files(cache, True)
            reply.status_code = 200
            self.assertEqual(app.source_files(cache, True), "parsed")
            self.assertFalse(get.call_args.kwargs["allow_redirects"])
            self.assertEqual((cache / name).read_bytes(), raw)
            get.reset_mock()
            app.source_files(cache, True)
            get.assert_not_called()


class RealFields(Temporary):
    """Use authenticated published fields and a synthetic identity for the last leg."""

    def setUp(self):
        super().setUp()
        self.root = self.tmp / "field"
        self.store = self.root / "surfaces.vcobj"
        self.cache = self.tmp / "cache"
        with ZipFile(app.ARCHIVE) as z:
            self.edit = app._example(z, self.root, "profile")
            self.store.write_bytes(z.read(f"{fine.SAMPLE}/profile/surfaces.vcobj"))
        self.dest = self.tmp / "output"
        self.old = app.grid(fine.SAMPLE, fine.SEG)
        source = patch.object(
            app,
            "source_files",
            return_value=(self.old, {"scale": [0.05, 0.05]}, identity()),
        )
        self.source = source.start()
        self.addCleanup(source.stop)

    def test_released_edits(self):
        for method in app.EXPECTED:
            with self.subTest(method=method):
                root = self.tmp / method
                with ZipFile(app.ARCHIVE) as z:
                    edit = app._example(z, root, method)
                with self.assertRaisesRegex(ValueError, "outer controls"):
                    app.apply(root, edit, self.cache)
                result = app.apply(
                    root,
                    edit,
                    self.cache,
                    include_rim=True,
                    output=self.dest.with_name("out-" + method),
                )
                self.assertEqual(result["changed"], 49)
                self.assertEqual(
                    result["changed_rc"],
                    list(map(list, product(range(82, 89), range(72, 79)))),
                )
                for role in ("december", "historical"):
                    self.assertEqual(
                        result["frames"][role]["xyz_sha256"], app.EXPECTED[method][role]
                    )
                self.assertEqual(
                    result["xyz_sha256"], app.EXPECTED[method]["historical"]
                )

    def test_demo_rechecks_all_hashes(self):
        # An identity last leg should fail the real hash before publishing anything.
        with self.assertRaisesRegex(ValueError, "reproduce"):
            app.demo(self.cache, output=self.dest)
        self.assertFalse(self.dest.exists())
        synthetic = {m: h | {"fine": h["historical"]} for m, h in app.EXPECTED.items()}
        with patch.dict(app.EXPECTED, synthetic, clear=True):
            result = app.demo(self.cache, output=self.dest)
        self.assertEqual(set(result), {"profile", "axial"})
        identities = set()
        for method, report in result.items():
            for role, info in report["frames"].items():
                folder = self.dest / method / role
                saved = field.read_doc(folder / "return.json")
                xyz, meta = field.read_grid(
                    folder / (info["name"] + ".tifxyz"), [165, 126]
                )
                self.assertEqual(app.digest(xyz.tobytes()), synthetic[method][role])
                self.assertEqual(saved["target"], meta["coordinates"]["volume_uuid"])
                self.assertEqual(meta["uuid"], info["uuid"])
                identities.add(meta["uuid"])
        self.assertEqual(len(identities), 6)

    def test_store_zero_dry_run_and_locks(self):
        before = self.store.read_bytes()
        with patch.object(
            app, "TemporaryDirectory", side_effect=AssertionError("Unexpected staging")
        ):
            r = app.apply(self.root, self.store, self.cache)
        self.assertEqual(r["input_mode"], "store")
        self.assertEqual(r["changed"], 0)
        self.assertEqual(self.store.read_bytes(), before)
        for suffix in ("-wal", "-owner", "-journal", "-shm"):
            sidecar = Path(str(self.store) + suffix)
            sidecar.write_bytes(b"open")
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                app.apply(self.root, self.store, self.cache)
            self.assertEqual(sidecar.read_bytes(), b"open")
            sidecar.unlink()

    def test_wrong_metadata(self):
        header = self.edit / "meta.json"
        meta = field.read_doc(header)
        for k, v in (
            ("uuid", "wrong"),
            ("scale", [1.0, 1.0]),
            ("bbox", [[0, 0, 0], [1, 1, 1]]),
            ("origin", [0, 0, 0]),
            ("coordinates", {"volume_uuid": "wrong", "scale_factor": 1.0}),
            ("tiff_dimensions", [7, 6]),
        ):
            field.store_doc(header, meta | {k: v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                app.apply(
                    self.root, self.edit, self.cache, include_rim=True, output=self.dest
                )
        self.source.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_integrity_and_modes(self):
        (self.root / "local.tifxyz" / "x.tif").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            app.apply(
                self.root, self.edit, self.cache, include_rim=True, output=self.dest
            )
        (self.root / "field.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            app.apply(self.root, self.store, self.cache)
        self.assertFalse(self.dest.exists())
        self.source.assert_not_called()

    def test_invalid_destinations(self):
        self.dest.mkdir()
        for dest in (
            self.dest,
            self.root / "new",
            self.cache / "new",
            self.tmp / "missing" / "new",
        ):
            with self.subTest(dest=dest.name), self.assertRaises(ValueError):
                app.apply(self.root, self.store, self.cache, output=dest)
        with self.assertRaises(ValueError):
            app.apply(self.root, self.store, self.root / "cache")
        self.assertEqual(list(self.dest.iterdir()), [])
        self.source.assert_not_called()

    def test_linked_inputs(self):
        link = self.tmp / "alias"
        try:
            link.symlink_to(self.root, target_is_directory=True)
        except (NotImplementedError, OSError):
            self.skipTest("Cannot create a test symlink")
        with self.assertRaises(ValueError):
            app.apply(link, self.store, self.cache)
        with self.assertRaises(ValueError):
            app.apply(self.root, link / "surfaces.vcobj", self.cache)
        with self.assertRaises(ValueError):
            app.apply(self.root, self.store, self.cache, output=link / "missing")
        self.source.assert_not_called()

    def test_failed_verification_leaves_no_output(self):
        with (
            patch.object(fine, "write_grid", side_effect=ValueError("failed")),
            self.assertRaisesRegex(ValueError, "failed"),
        ):
            app.apply(self.root, self.store, self.cache, output=self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
