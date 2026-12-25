"""Offline checks for the two ready-to-use detector examples."""

import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile

from earlier_bundle import CASES, FILES, check, decode, default_path, pack, verify
from ink_patch import released


def files(case):
    with ZipFile(default_path(case)) as z:
        return {k: z.read(k) for k in FILES}


class ExampleBundles(unittest.TestCase):
    def test_verify_and_repack(self):
        for case in CASES:
            with self.subTest(case=case), TemporaryDirectory() as tmp:
                expected = verify(case)
                folder = Path(tmp) / "crop"
                folder.mkdir()
                data = files(case)
                for k, raw in data.items():
                    (folder / k).write_bytes(raw)
                # Two runs in this environment must be byte-identical. A
                # different zlib build may encode the same six files differently.
                one = Path(tmp) / "a.zip"
                two = Path(tmp) / "b.zip"
                self.assertEqual(pack(case, folder, one), pack(case, folder, two))
                self.assertEqual(one.read_bytes(), two.read_bytes())
                with ZipFile(one) as z, ZipFile(default_path(case)) as ref:
                    self.assertEqual(z.namelist(), ref.namelist())
                    for k in z.namelist():
                        self.assertEqual(z.read(k), ref.read(k))
                self.assertEqual(expected["bytes"], default_path(case).stat().st_size)
                with self.assertRaises(FileExistsError):
                    pack(case, folder, one)
                (folder / "other.txt").write_text("extra")
                with self.assertRaisesRegex(ValueError, "exactly five"):
                    pack(case, folder, Path(tmp) / "extra.zip")

    def test_every_xyz_sample_against_grid(self):
        for case in CASES:
            with self.subTest(case=case):
                src = released(case)
                payload = files(case)
                start = json.loads(payload["patch.json"])["first_model_block_rc"]
                y, x = [
                    np.divmod((np.arange(384) + k * 64 + 0.5) * 7910, 20 * 2399)
                    for k in start
                ]
                r, c = np.ix_(y[0].astype(int), x[0].astype(int))
                dy = y[1][:, None, None] / (20 * 2399)
                dx = x[1][None, :, None] / (20 * 2399)
                points = (1 - dy) * ((1 - dx) * src[r, c] + dx * src[r, c + 1])
                points += dy * ((1 - dx) * src[r + 1, c] + dx * src[r + 1, c + 1])
                np.testing.assert_array_equal(
                    decode("xyz", payload["xyz.tif"]),
                    np.moveaxis(points, -1, 0).astype("<f4"),
                )

    def test_wrong_area_layout_and_values(self):
        raw = files("46527")
        with self.assertRaises(ValueError):
            check("w016", raw)
        with self.assertRaisesRegex(ValueError, "layout"):
            decode("xyz", raw["stack.tif"])
        with self.assertRaisesRegex(ValueError, "Patch metadata"):
            check("46527", {**raw, "patch.json": b"{}"})
        for name, what in [("stack", "CT"), ("xyz", "XYZ"), ("logits", "Logits")]:
            with self.subTest(name=name):
                a = decode(name, raw[name + ".tif"])
                a.flat[0] = 1 if a.flat[0] == 0 else 0
                buf = BytesIO()
                axes = {"stack": "ZYX", "xyz": "CYX", "logits": "YX"}[name]
                tifffile.imwrite(
                    buf, a, photometric="minisblack", metadata={"axes": axes}
                )
                with self.assertRaisesRegex(ValueError, what):
                    check("46527", {**raw, name + ".tif": buf.getvalue()})

    def test_changed_manifest_and_unexpected_member(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "copy.zip"
            with ZipFile(default_path("w016")) as src, ZipFile(path, "w") as dest:
                for info in src.infolist():
                    b = src.read(info)
                    dest.writestr(
                        info, b"{}" if info.filename == "manifest.json" else b
                    )
            with self.assertRaisesRegex(ValueError, "manifest"):
                verify("w016", path)
            with ZipFile(path, "a") as z:
                z.writestr("../other.txt", b"extra")
            with self.assertRaisesRegex(ValueError, "ZIP members"):
                verify("w016", path)


if __name__ == "__main__":
    unittest.main()
