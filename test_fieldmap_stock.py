# SPDX-License-Identifier: MIT
"""Archive, staging and rejection tests. No installed Villa or remote CT needed."""

import copy
import unittest
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import fieldmap_stock as stock
import numpy as np


class StockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book, payload = stock._inputs()
        cls.archive = ZipFile(BytesIO(payload))
        cls.addClassCleanup(cls.archive.close)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for target, attr in (
            (stock.native, "app_command"),
            (stock.native, "render"),
            (stock.raw.requests.Session, "get"),
        ):
            guard = patch.object(
                target,
                attr,
                side_effect=AssertionError("Unexpected process or request"),
            )
            guard.start()
            self.addCleanup(guard.stop)

    def replay_fixture(self, segment, trial):
        work = self.root / segment
        work.mkdir()
        read = partial(stock._member, self.archive, self.book, segment)
        spec, parent, ref = stock._reference(work, read, trial)
        self.assertEqual(spec["segment"], segment)
        names = iter(["base", *(f"push-{k}" for k in trial["cases"])])

        def fixture(role):
            name = next(names)
            self.assertEqual(role, "base" if name == "base" else "stroke")
            (work / role).mkdir()
            return np.frombuffer(read(name + ".u8"), dtype=np.uint8).reshape(
                stock.native.SHAPE
            )

        result = stock._edits(work, read, trial, spec, parent, ref, fixture)
        self.assertIsNone(next(names, None))
        return result

    def test_reference_geometry_and_all_signed_changes(self):
        self.assertEqual(self.archive.namelist(), sorted(self.book["files"]))
        self.assertEqual(len(self.book["trials"]), 8)
        cases = 0
        for label, row in self.book["trials"].items():
            with self.subTest(label=label):
                report = self.replay_fixture(label, row)
                self.assertEqual(report["ct_sha256"], row["ct_sha256"])
                self.assertEqual(set(report["edits"]), set(row["cases"]))
                cases += len(report["edits"])
                if label == stock.FIRST:
                    self.assertEqual(
                        report["edits"]["48"]["changed_by_page"],
                        row["cases"]["48"]["stock_change"]["changed_by_page"],
                    )
                    self.assertEqual(report["edits"]["48"]["changed"], 441835)
                    self.assertEqual(report["edits"]["48"]["range"], [-63, 77])
        self.assertEqual(cases, 10)

    def test_saved_digest_and_per_plane_rejections(self):
        trial = copy.deepcopy(self.book["trials"][stock.FIRST])
        trial["cases"]["1"]["controls_sha256"]["store"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "saved controls"):
            self.replay_fixture(stock.FIRST, trial)
        key = next(k for k in self.book["trials"] if k != stock.FIRST)
        trial = copy.deepcopy(self.book["trials"][key])
        trial["cases"]["1"]["stock_change"]["changed_by_page"][0] += 1
        with self.assertRaisesRegex(ValueError, "page counts"):
            self.replay_fixture(key, trial)

    def test_one_pixel_dtype_shape_and_hash(self):
        key = stock.FIRST + "/base.u8"
        data = self.archive.read(key)
        x = np.frombuffer(data, dtype=np.uint8).reshape(stock.native.SHAPE)
        damaged = x.copy()
        damaged[2, 117, 240] ^= 1
        for other in (damaged, x.astype(np.uint16), x.ravel()):
            with self.assertRaisesRegex(ValueError, "pixels"):
                stock._check_stack(other, data)
        with self.assertRaisesRegex(ValueError, "Changed member"):
            stock._member(
                self.archive, {"files": {key: "0" * 64}}, stock.FIRST, "base.u8"
            )
        with self.assertRaisesRegex(ValueError, "Unexpected archive"):
            stock._member(self.archive, self.book, stock.FIRST, "../outside")

    def test_reject_missing_or_ambiguous_inputs_before_launch(self):
        for args in (
            {},
            {"cache": self.root, "example": self.root},
            {"cache": self.root, "segment": "../"},
            {"example": self.root, "segment": "20250902170441"},
        ):
            with self.assertRaises(ValueError):
                stock.run(self.root, **args)
        with self.assertRaises((FileNotFoundError, ValueError, OSError)):
            stock.run(self.root, cache=self.root, segment=stock.FIRST)

    def test_example_repack_uses_only_the_pinned_ct(self):
        folder = self.root / stock.fine.SAMPLE
        folder.mkdir()
        ct = np.arange(7 * 65 * 23, dtype=np.uint8).reshape(7, 65, 23)
        body = b'{"example":true}\n'
        spec = {
            "volume": "test-volume",
            "voxel_um": 2.215,
            "shape_zyx": list(ct.shape),
            "ct_sha256": stock.digest(ct.tobytes()),
        }
        pin = stock.digest(body)
        (folder / "field.json").write_bytes(body)
        stock.field_project.write_volume(ct, folder / "ct.zarr", "test-volume", 2.215)
        # An unrelated store must never be read or executed.
        (folder / "surfaces.vcobj").write_bytes(b"not a database")
        for path in (folder, self.root):
            np.testing.assert_array_equal(stock._example_ct(path, spec, pin), ct)
        with self.assertRaisesRegex(ValueError, "original first field"):
            stock._example_ct(self.root, spec, "0" * 64)
        link = self.root / "link"
        link.symlink_to(folder, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            stock._example_ct(link, spec, pin)
        (folder / "ct.zarr" / "0.0.0").write_bytes(bytes(64**3))
        with self.assertRaisesRegex(ValueError, "CT differs"):
            stock._example_ct(folder, spec, pin)


if __name__ == "__main__":
    unittest.main()
