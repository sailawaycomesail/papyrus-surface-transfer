# SPDX-License-Identifier: MIT
"""Offline checks using two published PHerc0211 projects and a small constructed grid."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

import field_join as fj
import field_return as fr
from field_project import files, grid_files, write_volume
from project_check import BASE, members


def tree(directory):
    return {
        str(p.relative_to(directory)): fr.h(p.read_bytes())
        for p in directory.rglob("*")
        if p.is_file()
    }


class Published(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.root = Path(t.name)
        first = cls.root / "seed"
        pair = cls.root / "pair"
        members(BASE / "PHerc0211-field.zip", first)
        members(BASE.parent / "locator/PHerc0211-pair.zip", pair)
        cls.first = first
        cls.other = pair / "locator"
        cls.near = pair / "nearest"
        cls.parts = []
        for label, field, filename in [
            ("a", first, "brush.tifxyz"),
            ("b", cls.other, "brush.tifxyz"),
            ("c", first, "example-edit.tifxyz"),
            ("base", cls.other, "surfaces.vcobj"),
        ]:
            out = cls.root / label
            edit = field / filename
            fr.return_edit(field, edit, out, include_rim=True)
            cls.parts.append((field, out, edit))

    def test_two_real_strokes(self):
        a, b = self.parts[:2]
        inputs = [tree(p) for p in (a[0], b[0], a[1], b[1])]
        with TemporaryDirectory() as t:
            root = Path(t)
            one = fj.join([a, b], root / "one")
            two = fj.join([b, a, b], root / "two")
            self.assertEqual(one, two)
            self.assertEqual(tree(root / "one"), tree(root / "two"))
            self.assertEqual(one, fr.read_doc(root / "one/join.json"))
            self.assertEqual(one["status"], "ok")
            self.assertEqual(
                one["xyz_sha256"],
                "dc73df7fd6ac08c7ff59ad64d4dc9107d7ab92da6912fc7ec7a74b3d1540db94",
            )
            self.assertEqual(
                (one["changed"], one["affected_cells"], one["shared_cells"]),
                (162, 200, 0),
            )
            expected = fr.load_field(a[0])[1].copy()
            # Independent lift of the two nonoverlapping local exports.
            for field, _, edit in (a, b):
                spec, _, _, before = fr.load_field(field)
                after, _ = fr.read_grid(edit, [9, 9])
                r, c = spec["grid_origin_rc"]
                expected[r : r + 9, c : c + 9] += after.astype("f8") - before
            actual, meta = fr.read_grid(
                root / "one" / one["directory"], list(expected.shape[:2])
            )
            self.assertEqual(meta["uuid"] + ".tifxyz", one["directory"])
            self.assertEqual(actual.tobytes(), expected.tobytes())
            self.assertEqual(int((actual == -1).all(-1).sum()), 3380)
            self.assertEqual(inputs, [tree(p) for p in (a[0], b[0], a[1], b[1])])

    def test_direct_and_returned(self):
        a, b = self.parts[:2]
        fields = [(x[0], x[2]) for x in (a, b)]
        self.assertEqual(fj.join_fields(fields, include_rim=True), fj.join([a, b]))
        with self.assertRaisesRegex(ValueError, "outer controls"):
            fj.join_fields(fields)
        with self.assertRaisesRegex(ValueError, "Incomplete outer neighbors"):
            fj.join_fields(
                [fields[0], (self.near, self.near / "brush.tifxyz")], include_rim=True
            )

    def test_conflict_never_writes_partial_result(self):
        a, _, c, _ = self.parts
        with TemporaryDirectory() as t:
            dest = Path(t) / "rejected"
            report = fj.join([c, a], dest)
            self.assertEqual(report, fj.join([a, c]))
            self.assertFalse(dest.exists())
            self.assertEqual(report["status"], "conflict")
            self.assertIsNone(report["xyz_sha256"])
            self.assertIsNone(report["directory"])
            (conflict,) = report["conflicts"]
            self.assertEqual(conflict["parent_rc"], [42, 149])
            self.assertEqual(len(conflict["options"]), 2)

    def test_two_local_values_one_returned_position(self):
        first = self.parts[2]
        with TemporaryDirectory() as t:
            second = shutil.copytree(first[2], Path(t) / "another.tifxyz")
            path = second / "z.tif"
            z = tifffile.imread(path)
            z[4, 4] = np.nextafter(z[4, 4], np.float32(np.inf))
            tifffile.imwrite(path, z, metadata=None)
            dest = Path(t) / "rounded"
            fr.return_edit(first[0], second, dest)
            result = fj.join([first, (first[0], dest, second)])
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["changed"], 1)
            self.assertEqual(result["pre_rounding_differences"], 1)
            self.assertEqual(result["pre_rounding_differences_rc"], [[42, 149]])

    def test_unchanged_store_and_duplicates(self):
        c, base = self.parts[2:]
        unchanged = fj.join([base, base])
        self.assertEqual(unchanged["xyz_sha256"], unchanged["parent_xyz_sha256"])
        self.assertEqual(unchanged["changed"], 0)
        same = fj.join([c, c])
        self.assertEqual(len(same["parts"]), 1)
        self.assertEqual(same["changed"], 1)
        self.assertEqual(fj.join([base, c, base])["xyz_sha256"], same["xyz_sha256"])

    def test_machine_decisions(self):
        a, b, c, _ = self.parts

        def run(code, args, status):
            stream = StringIO()
            with redirect_stdout(stream):
                self.assertEqual(fj.main([str(x) for x in args]), code)
            self.assertEqual(json.loads(stream.getvalue())["status"], status)

        run(0, ["--field", a[0], a[2], "--field", b[0], b[2], "--include-rim"], "ok")
        run(1, ["--part", *a, "--part", *c], "conflict")
        run(2, ["--part", *a], "invalid")
        run(2, ["--part", *a, "--part", *b, "--include-rim"], "invalid")

    def test_mismatched_proofs_and_extra_files(self):
        a, b, c, _ = self.parts
        with self.assertRaisesRegex(ValueError, "Wrong surface export"):
            fj.join([a, (b[0], b[1], a[2])])
        with self.assertRaisesRegex(ValueError, "return.json"):
            fj.join([b, (a[0], a[1], c[2])])
        with TemporaryDirectory() as t:
            result = shutil.copytree(a[1], Path(t) / "bad")
            (result / "other.tifxyz").mkdir()
            with self.assertRaisesRegex(ValueError, "single original"):
                fj.join([b, (a[0], result, a[2])])

    def test_mutated_receipts(self):
        a, b = self.parts[:2]
        with TemporaryDirectory() as t:
            result = shutil.copytree(a[1], Path(t) / "bad")
            doc = result / "return.json"
            for key, wrong in [
                ("changed", True),
                ("parent_controls", 1),
                ("max_motion_voxels", 0),
                ("xyz_sha256", "0" * 64),
                ("boundary_moved", False),
                ("edits", []),
                ("surface_uuid", "other"),
            ]:
                report = fr.read_doc(a[1] / "return.json")
                report[key] = wrong
                fr.store_doc(doc, report)
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, "return.json"),
                ):
                    fj.join([b, (a[0], result, a[2])])

    def test_parent_contents_and_metadata(self):
        a, b = self.parts[:2]
        with TemporaryDirectory() as t:
            result = shutil.copytree(a[1], Path(t) / "bad")
            (grid,) = result.glob("*.tifxyz")
            original = fr.read_doc(grid / "meta.json")
            for key, value in [("uuid", "other"), ("scale", [0.1] * 2), ("bbox", [])]:
                fr.store_doc(grid / "meta.json", {**original, key: value})
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, "returned grid"),
                ):
                    fj.join([b, (a[0], result, a[2])])
            fr.store_doc(grid / "meta.json", original)
            path = grid / "x.tif"
            x = tifffile.imread(path)
            for rc in [(0, 0), (51, 6), (42, 149), tuple(np.argwhere(x == -1)[0])]:
                y = x.copy()
                y[rc] += 0.25
                tifffile.imwrite(path, y, metadata=None)
                with (
                    self.subTest(rc=rc),
                    self.assertRaisesRegex(ValueError, "parent bytes"),
                ):
                    fj.join([b, (a[0], result, a[2])])

    def test_identity_and_ct(self):
        a, b = self.parts[:2]
        with TemporaryDirectory() as t:
            field = shutil.copytree(a[0], Path(t) / "copy")
            path = field / "field.json"
            spec = fr.read_doc(path)
            for key, value in [
                ("level", False),
                ("sample", "../../other"),
                ("center_rc", [42, 148]),
                ("target", "other"),
                ("scale", [0.051] * 2),
                ("parent_directory", "../other.tifxyz"),
                ("surface", "other"),
                ("volume", "other"),
                ("origin_xyz", [1] * 3),
                ("parent_files", {}),
            ]:
                fr.store_doc(path, {**spec, key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    fj.join([(field, a[1], a[2]), b])
            fr.store_doc(path, spec)
            raw = field / "ct.zarr/0.0.0"
            with raw.open("r+b") as stream:
                value = stream.read(1)[0]
                stream.seek(0)
                stream.write(bytes([value ^ 1]))
            with self.assertRaisesRegex(ValueError, "CT differs"):
                fj.join([(field, a[1], a[2]), b])

    def test_other_parent(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            members(BASE / "PHerc1447-field.zip", root / "field")
            edit = root / "field/example-edit.tifxyz"
            fr.return_edit(root / "field", edit, root / "return")
            with self.assertRaisesRegex(ValueError, "different parent"):
                fj.join([self.parts[0], (root / "field", root / "return", edit)])

    def test_safe_paths(self):
        a, b = self.parts[:2]
        with TemporaryDirectory() as t:
            path = Path(t)
            for bad in [path, a[0] / "new", a[1] / "new", a[2] / "new"]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    fj.join([a, b], bad)
            link = path / "link"
            try:
                link.symlink_to(a[1], target_is_directory=True)
            except OSError:
                self.skipTest("No link support")
            with self.assertRaises(ValueError):
                fj.join([(a[0], link, a[2]), b])
            with self.assertRaises(ValueError):
                fj.join([a, b], link / "new")
            self.assertFalse((a[1] / "new").exists())


class Interaction(unittest.TestCase):
    """Synthetic 5-voxel spacing makes an unsafe combination easy to inspect."""

    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path = Path(t.name)
        self.field = self.path / "field"
        self.field.mkdir()
        j, i = np.mgrid[:9, :9]
        self.parent = np.stack([20 + 5 * i, 20 + 5 * j, 50 + 0 * i], -1).astype("f4")
        self.ref = self.parent[2:7, 2:7] - np.array([1, 1, 19], "f4")
        a = np.zeros((64, 80, 80), "u1")
        ch = fr.h(a.tobytes())
        uid = "synthetic"
        suffix = "test-scan-sheet-r2-c2-2-" + ch[:12]
        vol = "field-" + suffix
        surf = "local-" + suffix
        scale = [0.2, 0.2]
        grid_files(self.field / "parent.tifxyz", self.parent, scale, uid)
        grid_files(self.field / "local.tifxyz", self.ref, scale, surf)
        write_volume(a, self.field / "ct.zarr", vol, 8.0)
        spec = {
            "format": "villa-field-1",
            "level": 0,
            "sample": "test",
            "target": "scan",
            "segment": "sheet",
            "source_url": "local/",
            "volume": vol,
            "surface": surf,
            "scale": scale,
            "ct_sha256": ch,
            "voxel_um": 8.0,
            "origin_xyz": [1, 1, 19],
            "shape_zyx": list(a.shape),
            "grid_origin_rc": [2, 2],
            "local_shape_rc": [5, 5],
            "parent_shape_rc": [9, 9],
            "center_rc": [4, 4],
            "parent_directory": uid + ".tifxyz",
            "parent_files": files(self.field / "parent.tifxyz"),
            "local_files": files(self.field / "local.tifxyz"),
        }
        self.spec = spec
        fr.store_doc(self.field / "field.json", spec)
        (self.path / "selected").mkdir()
        (self.path / "projects").mkdir()
        manifest = self.path / "selected/test.json"
        fr.store_doc(
            manifest,
            {
                "grids": [
                    {
                        "segment": "sheet",
                        "directory": uid + ".tifxyz",
                        "shape_rc": [9, 9],
                        "scale": scale,
                        "sha256": spec["parent_files"],
                    }
                ]
            },
        )
        binding = {
            "volume": "scan",
            "url": "local",
            "pitch_um": 8.0,
            "shape_zyx": [100] * 3,
            "manifest_sha256": fr.h(manifest.read_bytes()),
        }
        record = self.path / "projects/remote.json"
        fr.store_doc(record, {"samples": {"test": binding}})
        pin = patch.object(fj, "BINDINGS", fr.h(record.read_bytes()))
        pin.start()
        self.addCleanup(pin.stop)

    def part(self, label, *moves):
        data = self.ref.copy()
        for row, col, dx in moves:
            data[row, col, 0] += dx
        edit = self.path / (label + ".tifxyz")
        grid_files(edit, data, self.spec["scale"], fr.numeric_id(self.spec))
        data_json = fr.read_doc(edit / "meta.json")
        data_json.update(
            name=self.spec["surface"],
            coordinates={"volume_uuid": self.spec["volume"], "scale_factor": 1.0},
            tiff_dimensions=[5, 5],
        )
        fr.store_doc(edit / "meta.json", data_json)
        result = self.path / label
        fr.return_edit(self.field, edit, result)
        return self.field, result, edit

    def test_individually_valid_together_reversed_or_collapsed(self):
        for shift in [2.5, 3.0]:
            a = self.part("left" + str(shift), (2, 1, shift))
            b = self.part("right" + str(shift), (2, 2, -shift))
            out = self.path / "refused"
            rep = fj.join([a, b], out, results=self.path)
            self.assertFalse(out.exists())
            self.assertEqual(rep["status"], "unsafe")
            self.assertIsNone(rep["directory"])
            self.assertEqual(rep["shared_cells"], 2)
            self.assertEqual(
                [x["parent_rc"] for x in rep["unsafe_cells"]], [[3, 3], [4, 3]]
            )
            self.assertEqual(
                rep["shared_deformation"]["max_neighbor_delta_voxels"], 2 * shift
            )
            self.assertEqual(rep, fj.join([b, a], results=self.path))
            json.dumps(rep, allow_nan=False)

    def test_shared_move_and_neighbor(self):
        a = self.part("left", (2, 1, 0.5))
        b = self.part("right", (2, 1, 0.5), (2, 2, -0.25))
        c = self.part("third", (2, 3, 0.25))
        report = fj.join([a, b, c], results=self.path)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(len(report["parts"]), 3)
        self.assertEqual(report["changed"], 3)
        self.assertEqual(report["affected_cells"], 8)
        self.assertEqual(len(report["edits"][0]["sources"]), 2)
        self.assertEqual(report["deformation"]["max_neighbor_delta_voxels"], 0.75)
        self.assertEqual(report["deformation"]["worst_edge_rc"], [[4, 3], [4, 4]])

    def test_motion_limit_and_missing_local_frame(self):
        a = self.part("one", (2, 1, 1))
        b = self.part("two", (2, 2, 1))
        path = a[2] / "x.tif"
        x = tifffile.imread(path)
        x[2, 1] += 3.125
        tifffile.imwrite(path, x)
        with self.assertRaisesRegex(ValueError, "four voxels"):
            fj.join([a, b], results=self.path)
        meta = fr.read_doc(a[2] / "meta.json")
        meta["coordinates"]["volume_uuid"] = "another"
        fr.store_doc(a[2] / "meta.json", meta)
        with self.assertRaisesRegex(ValueError, "local volume"):
            fj.join([a, b], results=self.path)


if __name__ == "__main__":
    unittest.main()
