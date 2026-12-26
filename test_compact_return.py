# SPDX-License-Identifier: MIT
"""Offline round trips and refusal paths on disposable copies of the public fields."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import compact_example as example
import compact_kit as kit
import compact_return as back
import field_return as field
import numpy as np
import requests
import tifffile
from local_source import digest


@contextlib.contextmanager
def replace(path, data):
    """Temporarily change only a disposable test file."""
    before = path.read_bytes()
    try:
        path.write_bytes(data)
        yield
    finally:
        path.write_bytes(before)


class CompactReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(
            patch.object(
                requests.Session, "send", side_effect=AssertionError("Network access")
            )
        )
        cls.folder = Path(cls.enterClassContext(TemporaryDirectory()))
        with ZipFile(kit.ARCHIVE) as archive:
            # No archive-controlled extraction paths or code execution.
            for key, expected in kit.projects().items():
                m = archive.getinfo(key)
                if (
                    m.file_size > 1024**2
                    or key.startswith("/")
                    or ".." in Path(key).parts
                ):
                    raise ValueError("Invalid starter member")
                data = archive.read(m)
                if digest(data) != expected:
                    raise ValueError("Wrong starter hash")
                target = cls.folder / key
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as out:
                    out.write(data)
        cls.root = cls.folder / "row-134"
        cls.other = cls.folder / "row-131"
        cls.store = cls.root / "surfaces.vcobj"
        cls.edit = cls.root / "saved.tifxyz"
        cls.pin = example.info()["sites"]["134"]["field_sha256"]
        cls.spec, cls.parent, _, cls.ref = field.load_field(cls.root)

    @classmethod
    def tearDownClass(cls):
        for key, expected in kit.projects().items():
            if digest((cls.folder / key).read_bytes()) != expected:
                raise AssertionError("Starter changed during tests: " + key)

    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.work / "returned"

    def make_edit(self, xyz):
        folder = self.work / "edited.tifxyz"
        folder.mkdir(exist_ok=True)
        meta = field.read_doc(self.edit / "meta.json")
        meta["bbox"] = [xyz.min((0, 1)).tolist(), xyz.max((0, 1)).tolist()]
        field.store_doc(folder / "meta.json", meta)
        for i, k in enumerate("xyz"):
            tifffile.imwrite(folder / (k + ".tif"), xyz[..., i], metadata=None)
        return folder

    def test_two_saved_exports_and_example_cli(self):
        for row in example.ROWS:
            site = example.info()["sites"][row]
            stream = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    ["compact_example.py", row, "--folder", str(self.folder)],
                ),
                contextlib.redirect_stdout(stream),
            ):
                example.main()
            report = json.loads(stream.getvalue())
            self.assertEqual(report["field_sha256"], site["field_sha256"])
            self.assertEqual(report["shift_zyx"], site["shift_zyx"])
            for mode, pins in site["saved"].items():
                self.assertEqual(report["placements"][mode]["frames"], pins)
                self.assertEqual(report["placements"][mode]["changed"], 25)

    def test_store_noop_and_all_six_output_grids(self):
        summary = back.apply(self.root, self.store, self.pin, output=self.dest)
        self.assertEqual(set(summary), {"axial", "profile"})
        originals = back.geo.PINS["grid"][self.spec["segment"]]["xyz_sha256"]
        for mode, report in summary.items():
            self.assertEqual(report["changed"], 0)
            self.assertEqual(report["local_edit"]["input_mode"], "store")
            for role, entry in report["frames"].items():
                path = self.dest / mode / role
                self.assertEqual(entry["max_stored_motion_voxels"], 0)
                source = mode if role == "december" else role
                self.assertEqual(entry["xyz_sha256"], originals[source])
                grid, meta = field.read_grid(
                    path / (entry["name"] + ".tifxyz"), self.spec["parent_shape_rc"]
                )
                self.assertEqual(digest(grid.tobytes()), originals[source])
                self.assertEqual(meta["uuid"], entry["uuid"])
                self.assertEqual(meta["scale"], entry["scale"])
                self.assertEqual(
                    field.read_doc(path / "return.json")["target"], entry["volume"]
                )
        original = (self.dest / "profile/fine/return.json").read_bytes()
        with self.assertRaises(ValueError):
            back.apply(
                self.root, self.edit, self.pin, include_rim=True, output=self.dest
            )
        self.assertEqual(
            (self.dest / "profile/fine/return.json").read_bytes(), original
        )

    def test_explicit_rim_and_single_placement_cli(self):
        with self.assertRaisesRegex(ValueError, "outer controls"):
            example.run(self.folder, "134", edit=self.edit, output=self.dest)
        self.assertFalse(self.dest.exists())
        args = [
            "compact_return.py",
            str(self.root),
            str(self.edit),
            "--expected",
            self.pin,
            "--placement",
            "profile",
            "--include-rim",
            "--output",
            str(self.dest),
        ]
        stream = io.StringIO()
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(stream):
            back.main()
        value = json.loads(stream.getvalue())
        self.assertEqual(set(value), {"profile"})
        self.assertTrue(value["profile"]["boundary_moved"])
        self.assertEqual(value["profile"]["changed"], 25)
        self.assertEqual(
            {p.name for p in self.dest.iterdir()}, {"fine", "historical", "december"}
        )
        for role, expected in example.info()["sites"]["134"]["saved"][
            "profile"
        ].items():
            self.assertEqual(
                field.read_doc(self.dest / role / "return.json")["xyz_sha256"], expected
            )

    def test_reject_repin_original_origin_noncanonical_and_no_saving(self):
        path = self.root / "field.json"
        with self.assertRaisesRegex(ValueError, "pin"):
            back.read(self.root, "0" * 64)
        for change in (
            {"origin_xyz": [7311, 5790, 12833]},
            {"origin_xyz": [7311, 5790, 12829]},
            {"shape_zyx": [352, 208, 416]},
            {"center_rc": [128, 78]},
        ):
            data = (
                json.dumps({**self.spec, **change}, sort_keys=True, indent=2) + "\n"
            ).encode()
            with (
                self.subTest(change=change),
                replace(path, data),
                self.assertRaisesRegex(ValueError, "compact envelope"),
            ):
                back.read(self.root, digest(data))
        data = (
            json.dumps({**self.spec, "credit": "changed"}, sort_keys=True, indent=2)
            + "\n"
        ).encode()
        with (
            replace(path, data),
            self.assertRaisesRegex(ValueError, "reconstructed compact field"),
        ):
            back.read(self.root, digest(data))

    def test_local_volume_interior_padding_and_metadata(self):
        folder = self.root / "ct.zarr"
        # (5,3,6) is a partially populated 64^3 tile of a 352 x 208 x 400 crop.
        for key, offset in (("0.0.0", 0), ("5.3.6", -1)):
            p = folder / key
            data = bytearray(p.read_bytes())
            data[offset] ^= 1
            with self.subTest(key=key), replace(p, data), self.assertRaises(ValueError):
                back.read(self.root, self.pin)
        path = folder / ".zattrs"
        with (
            replace(path, path.read_bytes() + b" "),
            self.assertRaisesRegex(ValueError, "layout"),
        ):
            back.read(self.root, self.pin)
        misplaced = folder / "unexpected"
        try:
            misplaced.write_bytes(b"extra")
            with self.assertRaisesRegex(ValueError, "layout"):
                back.read(self.root, self.pin)
        finally:
            misplaced.unlink(missing_ok=True)

    def test_mixed_starters_and_broken_inputs(self):
        for name in ("local.tifxyz/x.tif", "ct.zarr/meta.json"):
            with (
                replace(self.root / name, (self.other / name).read_bytes()),
                self.assertRaises(ValueError),
            ):
                back.read(self.root, self.pin)
        for edit in (
            self.other / "saved.tifxyz",
            self.other / "surfaces.vcobj",
            self.root / "field.json",
        ):
            with self.subTest(edit=edit.name), self.assertRaises(ValueError):
                back.apply(
                    self.root, edit, self.pin, include_rim=True, output=self.dest
                )
            self.assertFalse(self.dest.exists())
        with self.assertRaisesRegex(ValueError, "Incomplete source cache"):
            back.read(self.root, self.pin, cache=self.work / "empty")
        with replace(self.store, b"Not a project"), self.assertRaises(ValueError):
            example.pristine(self.folder, "134")

    def test_rejected_paths_leave_inputs_intact(self):
        for dest in (
            self.root / "output",
            self.edit / "output",
            self.work / "missing" / "result",
        ):
            with self.assertRaises(ValueError):
                back.apply(self.root, self.edit, self.pin, output=dest)
            self.assertFalse(dest.exists())
        for path in (self.store, self.edit, self.root):
            link = self.work / "alias"
            link.symlink_to(path, target_is_directory=path.is_dir())
            try:
                with self.assertRaises(ValueError):
                    back.apply(self.root, link, self.pin, output=self.dest)
            finally:
                link.unlink()
        for cache in (self.root, self.folder, self.edit):
            with self.assertRaises(ValueError):
                back.apply(
                    self.root, self.edit, self.pin, output=self.dest, cache=cache
                )
        self.assertFalse(self.dest.exists())

    def test_store_sidecars_refused_and_preserved(self):
        for suffix in ("-owner", "-wal", "-journal", "-shm"):
            extra = Path(str(self.store) + suffix)
            try:
                with extra.open("xb") as f:
                    f.write(b"busy")
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    example.pristine(self.folder, "134")
                with self.assertRaises(ValueError):
                    back.fine_return.local_edit(self.spec, self.store)
                self.assertEqual(extra.read_bytes(), b"busy")
            finally:
                extra.unlink(missing_ok=True)

    def test_motion_and_precision_rejections(self):
        for kind in ("lost", "over", "invalid"):
            moved = self.ref.copy()
            if kind == "lost":
                moved[2, 2, 0] = np.nextafter(moved[2, 2, 0], np.float32(np.inf))
                expected = "disappears"
            elif kind == "over":
                moved[2, 2, 0] += 4.25
                expected = "four voxels"
            else:
                moved[2, 2, 0] = -1
                expected = "out-of-bounds"
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, expected):
                back.apply(self.root, self.make_edit(moved), self.pin, output=self.dest)
            self.assertFalse(self.dest.exists())

    def test_interrupted_second_placement_publishes_nothing(self):
        write = back.fine_return._write
        calls = []

        def interrupted(dest, frames):
            calls.append(dest.name)
            if len(calls) == 2:
                raise OSError("second write interrupted")
            write(dest, frames)

        with (
            patch.object(back.fine_return, "_write", side_effect=interrupted),
            self.assertRaisesRegex(OSError, "second write interrupted"),
        ):
            back.apply(self.root, self.store, self.pin, output=self.dest)
        self.assertEqual(set(calls), {"axial", "profile"})
        self.assertEqual(list(self.work.iterdir()), [])

    def test_bad_edit_metadata_and_trimmed_grid(self):
        export = self.work / "wrong.tifxyz"
        shutil.copytree(self.edit, export)
        meta = field.read_doc(export / "meta.json")
        for change in (
            {"scale": [0.05, 0.05]},
            {"tiff_dimensions": [5, 4]},
            {"origin": [0, 0]},
            {"uuid": "incorrect"},
        ):
            field.store_doc(export / "meta.json", {**meta, **change})
            with self.assertRaises(ValueError):
                back.apply(
                    self.root, export, self.pin, include_rim=True, output=self.dest
                )
        field.store_doc(export / "meta.json", meta)
        tifffile.imwrite(export / "x.tif", self.ref[:-1, :, 0])
        with self.assertRaises(ValueError):
            back.apply(self.root, export, self.pin, include_rim=True, output=self.dest)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
