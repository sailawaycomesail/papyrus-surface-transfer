# SPDX-License-Identifier: MIT
"""Rebuild the compact ZIP and check the data-only installer without network access."""

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

import get_grids
import make_field_tools as kit

HERE = Path(__file__).resolve().parent
SAMPLE = "PHerc0211"
NAME, SIZE, DIGEST = get_grids.GRIDS[SAMPLE]
LOCAL = HERE / "results/selected" / NAME


class GridInstaller(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.folder = self.root / "results/selected"
        self.folder.mkdir(parents=True)
        self.dest = self.folder / NAME
        self.enterContext(patch.object(get_grids, "HERE", self.root))
        self.connect = self.enterContext(patch("http.client.HTTPSConnection"))

    def test_offline_and_already_present(self):
        path = get_grids.install(SAMPLE, LOCAL)
        self.assertEqual(path, self.dest)
        self.assertEqual(LOCAL.read_bytes(), path.read_bytes())
        self.assertEqual(get_grids.install(SAMPLE), self.dest)
        self.connect.assert_not_called()

    def test_wrong_or_oversized_source(self):
        bad = self.root / "bad.zip"
        for data in (b"", b"!" * SIZE, LOCAL.read_bytes() + b"extra"):
            with self.subTest(size=len(data)):
                bad.write_bytes(data)
                with self.assertRaises(ValueError):
                    get_grids.install(SAMPLE, bad)
                self.assertEqual(list(self.folder.iterdir()), [])
        self.connect.assert_not_called()

    def test_existing_content_untouched(self):
        self.dest.write_bytes(b"working file")
        with self.assertRaises(ValueError):
            get_grids.install(SAMPLE, LOCAL)
        self.assertEqual(self.dest.read_bytes(), b"working file")
        self.connect.assert_not_called()

    def test_existing_symlink(self):
        try:
            self.dest.symlink_to(self.root / "elsewhere")
        except OSError:
            self.skipTest("Cannot create a symlink on this filesystem")
        with self.assertRaises(ValueError):
            get_grids.install(SAMPLE)
        self.assertTrue(self.dest.is_symlink())
        self.connect.assert_not_called()

    def test_concurrent_writer(self):
        link = os.link

        def intervene(source, target):
            self.dest.write_bytes(b"another writer")
            link(source, target)

        with (
            patch.object(os, "link", side_effect=intervene),
            self.assertRaises(FileExistsError),
        ):
            get_grids.install(SAMPLE, LOCAL)
        self.assertEqual(self.dest.read_bytes(), b"another writer")
        self.assertEqual(list(self.folder.iterdir()), [self.dest])

    def test_unrecognized_sample(self):
        with self.assertRaises(ValueError):
            get_grids.install("../other")
        self.connect.assert_not_called()

    def test_exact_https_request(self):
        client = self.connect.return_value
        response = client.getresponse.return_value.__enter__.return_value
        response.status = 200
        response.getheader.return_value = str(SIZE)
        response.read.side_effect = io.BytesIO(LOCAL.read_bytes()).read
        self.assertEqual(get_grids.install(SAMPLE), self.dest)
        self.connect.assert_called_once_with("raw.githubusercontent.com", timeout=45)
        self.assertEqual(
            client.request.call_args.args,
            (
                "GET",
                "/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/selected/"
                + NAME,
            ),
        )
        self.assertEqual(hashlib.sha256(self.dest.read_bytes()).hexdigest(), DIGEST)

    def test_refuse_redirects_and_changed_body(self):
        response = (
            self.connect.return_value.getresponse.return_value.__enter__.return_value
        )
        for status, length in ((302, SIZE), (200, SIZE + 1), (200, SIZE)):
            with self.subTest(status=status, length=length):
                response.status = status
                response.getheader.return_value = str(length)
                response.read.side_effect = io.BytesIO(b"!" * SIZE).read
                with self.assertRaises(ValueError):
                    get_grids.install(SAMPLE)
                self.assertEqual(list(self.folder.iterdir()), [])


class FieldTools(unittest.TestCase):
    def test_parent_archive_pins(self):
        self.assertEqual(set(get_grids.GRIDS), set(kit.SAMPLES))
        for sample, (name, size, h) in get_grids.GRIDS.items():
            f = HERE / "results/selected" / name
            self.assertEqual(f.stat().st_size, size, sample)
            with f.open("rb") as src:
                self.assertEqual(
                    hashlib.file_digest(src, "sha256").hexdigest(), h, sample
                )

    def test_release_bytes_and_members(self):
        raw = (HERE / kit.DESTINATION).read_bytes()
        self.assertEqual(kit.build(HERE), raw)
        with ZipFile(io.BytesIO(raw)) as z:
            names = z.namelist()
            self.assertEqual(names, sorted(set(names)))
            self.assertEqual(len(names), 127)
            self.assertEqual(
                [n for n in names if n.endswith(".zip")],
                ["results/locator/starters.zip"],
            )
            self.assertEqual(sum(n.endswith(".png") for n in names), 94)
            self.assertFalse(any(".zarr/" in n or ".tifxyz/" in n for n in names))
            pins = []
            for info in z.infolist():
                name = info.filename
                self.assertEqual(info.compress_type, ZIP_STORED)
                self.assertEqual(info.external_attr >> 16, 0o100644)
                self.assertFalse(Path(name).is_absolute() or ".." in Path(name).parts)
                if name == "SHA256SUMS":
                    continue
                source = HERE / ("QUICK_FIELD.md" if name == "README.md" else name)
                data = z.read(name)
                self.assertEqual(
                    hashlib.sha256(data).digest(),
                    hashlib.sha256(source.read_bytes()).digest(),
                    name,
                )
                pins.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")
            self.assertEqual(z.read("SHA256SUMS"), "".join(pins).encode())


if __name__ == "__main__":
    unittest.main()
