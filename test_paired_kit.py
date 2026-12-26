# SPDX-License-Identifier: MIT
"""Fast archive boundary and identity checks. No desktop or network."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import paired_kit as kit
import paired_samples as samples
import paired_start as start


class TestKit(unittest.TestCase):
    def test_inventory(self):
        files = dict(kit.dependencies())
        self.assertEqual(len(files), len(list(kit.dependencies())))
        self.assertTrue(kit.OMIT.isdisjoint(files))
        self.assertEqual(files["README.md"].name, "PAIRED_QUICK.md")
        self.assertTrue(
            {
                "local_ct.py",
                "paired_start.py",
                "paired_review.py",
                "results/paired/samples.zip",
                "results/paired/coarse.json",
                "DATA.md",
                "LICENSE",
            }
            <= files.keys()
        )
        names = kit._project_names()
        self.assertEqual(len(names), 270)
        self.assertEqual(sum(n.endswith(".vcobj") for n in names), 1)
        self.assertEqual(sum("/saved.tifxyz/" in n for n in names), 4)
        self.assertFalse(any("owner" in n or "-wal" in n or "-shm" in n for n in names))
        self.assertTrue(
            all(n.startswith("PHerc0343P/") and ".." not in n for n in names)
        )

    def test_starter_native_centers(self):
        arrays, report = samples.saved_sections(start.FIELD)
        self.assertEqual(report["segment"], "20250904233748")
        self.assertEqual(report["center_rc"], [21, 70])
        for role, expected in [
            ("historical", [80, 66, 64]),
            ("december", [71, 55, 35]),
            ("fine", [86, 64, 58]),
        ]:
            a = arrays[role]
            self.assertEqual(a[:, a.shape[1] // 2, a.shape[2] // 2].tolist(), expected)

    def test_pristine_required(self):
        self.assertRaisesRegex(
            ValueError, "Project changed", start.verify_bytes, {}, {}
        )
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            project = root / "pristine"
            project.mkdir()
            store = project / "surfaces.vcobj"
            store.write_bytes(b"not an actual store")
            (project / "surfaces.vcobj-owner").write_bytes(b"busy")
            with self.assertRaisesRegex(ValueError, "Close VC3D"):
                start.project_bytes(project, project)
            out = root / "old.zip"
            out.write_bytes(b"keep")
            self.assertRaises(ValueError, kit.build, project, out)
            self.assertEqual(out.read_bytes(), b"keep")
            with patch.object(start, "HERE", root):
                self.assertRaises(ValueError, start.run, root / "new")
                self.assertFalse((root / "new").exists())

    def test_reject_unexpected_and_changed(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t) / "nested"
            base.mkdir()
            extra = base / "extra.zip"
            with ZipFile(extra, "x") as z:
                z.writestr("../unexpected", b"x")
            with self.assertRaisesRegex(ValueError, "inventory"):
                kit._audit(extra, {})
            self.assertFalse((base.parent / "unexpected").exists())
            fake = base / "wrong.zip"
            kit._pack(
                fake,
                {**dict.fromkeys(kit._project_names(), b"wrong"), "SHA256SUMS": b""},
            )
            with self.assertRaisesRegex(ValueError, "Project changed"):
                kit._audit(fake, {})

    def test_reproducible_order(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "one.zip", Path(t) / "two.zip"
            kit._pack(a, {"z": b"z", "a": b"a"})
            kit._pack(b, {"a": b"a", "z": b"z"})
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with ZipFile(a) as z:
                self.assertEqual(z.namelist(), ["a", "z"])
                self.assertTrue(
                    all(
                        i.date_time == kit.STAMP and i.external_attr == 0o100644 << 16
                        for i in z.infolist()
                    )
                )


if __name__ == "__main__":
    unittest.main()
