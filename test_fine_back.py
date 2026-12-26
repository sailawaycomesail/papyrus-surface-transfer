# SPDX-License-Identifier: MIT
"""Offline round trips and failure cases using the small shipped field."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID
from zipfile import ZipFile

import field_return as field
import fine_back as back
import fine_kit
import fine_native
import fine_projection as fine
import fine_view
import numpy as np
import shift_return
import tifffile
from local_source import digest

EXPECTED = {
    "fine": "7d64fc705e6d7763129a5b65ea30763c7c2607331ab8dadc233c8b7af5ca3478",
    "historical": "33349e53cfc6aa9739309b29d2fff4eeda9f88481f4a73c1d0df925ee16b83ce",
    "axial": "6fa65a68e05b9e4526a498aeb1f61952da54723640304c4112f83eae35b47ff2",
    "profile": "d1990962c752c41c11f227131baffa2b7315c5fedc0508a0196b0bd996ceb27d",
}


class Motion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.kit = cls.root / "clean"
        cls.field = cls.kit / fine.SAMPLE
        cls.cache = cls.kit / "geometry"
        cls.stroke = cls.field / "example-edit.tifxyz"
        cls.store = cls.field / "surfaces.vcobj"
        with ZipFile(fine_kit.ARCHIVE) as z:
            for base, names in (
                (cls.field, fine_native.files()),
                (cls.cache, fine.PINS),
            ):
                for k in names:
                    path = base / k
                    entry = base.name + "/" + k
                    if z.getinfo(entry).file_size > 1024**2:
                        raise ValueError("Oversized demo member")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(z.read(entry))
        fine.inputs(cls.cache)
        cls.spec, cls.base, _, cls.ref = field.load_field(cls.field)
        cls.edit, cls.hdr = field.read_grid(cls.stroke, [5, 5])

    def setUp(self):
        tmp = TemporaryDirectory(dir=self.root)
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.output = self.dest / "out"

    def emit(self, xyz=None, hdr=None, orientation=1):
        path = self.dest / "copy.tifxyz"
        path.mkdir()
        if xyz is None:
            xyz = self.edit
        for i, k in enumerate("xyz"):
            tifffile.imwrite(
                path / (k + ".tif"),
                xyz[..., i],
                metadata=None,
                photometric="minisblack",
                extratags=[(274, "H", 1, orientation, True)],
            )
        field.store_doc(path / "meta.json", self.hdr if hdr is None else hdr)
        return path

    def rejected(self, edit, regex, method="profile", cache=None, rim=True):
        with self.assertRaisesRegex((ValueError, FileNotFoundError), regex):
            back.apply(
                self.field,
                edit,
                cache or self.cache,
                method,
                include_rim=rim,
                output=self.output,
            )
        self.assertFalse(self.output.exists())

    def test_saved_brush(self):
        for method in back.OPTIONS:
            dest = self.dest / method
            result = back.apply(
                self.field,
                self.stroke,
                self.cache,
                method,
                include_rim=True,
                output=dest,
            )
            self.assertEqual(result["changed"], 25)
            self.assertTrue(result["boundary_moved"])
            self.assertLess(
                result["checks"]["max_december_cycle_fine_voxels"], 0.000691
            )
            seen = set()
            for role, info in result["frames"].items():
                folder = dest / role
                (source,) = folder.glob("*.tifxyz")
                xyz, hdr = field.read_grid(source, [165, 126])
                expected = EXPECTED[method if role == "december" else role]
                self.assertEqual(digest(xyz.tobytes()), expected)
                self.assertEqual(
                    field.read_doc(folder / "return.json")["xyz_sha256"], expected
                )
                self.assertEqual(
                    hdr["coordinates"],
                    {"volume_uuid": info["volume"], "scale_factor": 1.0},
                )
                self.assertEqual(str(UUID(hdr["uuid"])), info["uuid"])
                seen.add(info["uuid"])
            self.assertEqual(len(seen), 3)

    def test_noop_returns_original_bytes(self):
        for method in back.OPTIONS:
            result = back.apply(self.field, self.store, self.cache, method)
            self.assertEqual(result["changed"], 0)
            for info in result["frames"].values():
                self.assertEqual(info["xyz_sha256"], info["original_xyz_sha256"])

    def test_one_interior_edit(self):
        xyz = self.ref.copy()
        xyz[2, 2, 2] += 0.5
        header = self.hdr.copy()
        header.pop("bbox")
        result = back.apply(self.field, self.emit(xyz, header), self.cache, "axial")
        self.assertEqual(result["changed"], 1)
        self.assertFalse(result["boundary_moved"])
        self.assertEqual(result["local_edit"]["edits"][0]["parent_rc"], [85, 75])

    def test_rim_requires_opt_in(self):
        self.rejected(self.stroke, "include-rim", rim=False)

    def test_orientation(self):
        self.rejected(self.emit(orientation=2), "orientation")

    def test_stale_bbox(self):
        self.rejected(self.emit(self.ref), "bounding box")

    def test_wrong_volume(self):
        self.rejected(
            self.emit(
                hdr=self.hdr | {"coordinates": {"volume_uuid": "x", "scale_factor": 1}}
            ),
            "volume frame",
        )

    def test_excessive_stroke(self):
        xyz = self.edit.copy()
        xyz[2, 2, 0] += 4.5
        self.rejected(self.emit(xyz), "exceeds four")

    def test_missing_geometry(self):
        self.rejected(self.stroke, "Missing", cache=self.dest / "no-cache")

    def test_incomplete_store(self):
        link = self.dest / "copy.vcobj"
        link.write_bytes(self.store.read_bytes())
        Path(str(link) + "-shm").touch()
        self.rejected(link, "Close VC3D")

    def test_forbid_cache_overlap(self):
        self.rejected(self.store, "separate", cache=self.kit)

    def test_no_overwriting_even_empty(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "new path"):
            back.apply(self.field, self.store, self.cache, "axial", output=self.output)
        self.assertFalse(list(self.output.iterdir()))

    def test_dangling_link(self):
        link = self.dest / "link"
        link.symlink_to(self.dest / "absent")
        self.rejected(link, "symbolic link")

    def test_invalid_inverse(self):
        _, _, t = fine.inputs(self.cache)
        bad = t | {"deformation": t["deformation"] | {"scale": 1.0}}
        with self.assertRaisesRegex(ValueError, "certify"):
            back.linear_part(bad)

    def test_viewer_replay(self):
        page, h = fine_view.render(self.kit)
        self.assertEqual(page, fine_view.PAGE.read_bytes())
        self.assertEqual(
            h["xy"], "5c7fe31f22ef08426eff23dd34bcb4973d151a007a3f247c6316eb621bdf832e"
        )

    def test_viewer_rejects_fill(self):
        ct = np.ones((3, 4, 5), dtype="u1")
        with self.assertRaisesRegex(ValueError, "leaves"):
            fine_view.sample(ct, np.array([[[4.0, 1.0, 1.0]]]))

    def test_legacy_import_id(self):
        from fine_return import ARCHIVE
        from project_check import members

        members(ARCHIVE, self.dest)
        src = self.dest / fine.SAMPLE / "profile"
        edit = src / "example-edit.tifxyz"
        result = shift_return.handle(src, edit, include_rim=True, output=self.output)
        for k in ("december", "historical"):
            (folder,) = (self.output / k).glob("*.tifxyz")
            xyz, hdr = field.read_grid(folder, [165, 126])
            self.assertEqual(hdr["name"] + ".tifxyz", folder.name)
            self.assertEqual(UUID(hdr["uuid"]).version, 5)
            self.assertEqual(
                digest(xyz.tobytes()),
                result[("december_" if k == "december" else "") + "xyz_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
