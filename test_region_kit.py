# SPDX-License-Identifier: MIT
"""Exercise the two released ZIPs in disposable directories without VC3D or CT."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import project_check
import region_kit as kits
import region_point


class KitTests(unittest.TestCase):
    def test_exact_replay(self):
        with patch(
            "subprocess.run", side_effect=AssertionError("Expected Python only")
        ):
            result = kits.replay()
        self.assertEqual(
            result["PHerc0343"]["placements"], {"grids": 6, "retained": 119052}
        )
        self.assertEqual(
            result["PHerc0343P"]["placements"], {"grids": 48, "retained": 588390}
        )
        self.assertEqual(
            sum(s["native"]["check"]["wrong_ids_rejected"] for s in result.values()), 54
        )

    def unpack(self, sample):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        archive = kits.REGION / (sample + "-local.zip")
        pins = project_check.members(archive, root)
        with ZipFile(archive) as z:
            (root / "SHA256SUMS").write_bytes(z.read("SHA256SUMS"))
        self.assertEqual(region_point.verify(root), len(pins))
        return root

    def test_all_centers_and_metadata(self):
        for sample in kits.source.SAMPLES:
            root = self.unpack(sample)
            data = json.loads((root / "manifest.json").read_bytes())
            for seg, item in data["segments"].items():
                rc = item["review_center_rc"]
                center = region_point.inspect(root, seg, *rc)
                self.assertTrue(center["clipped_retained"])
                self.assertEqual(center["status"], 2)
                self.assertEqual(rc, center["nearest_clipped_9x9_center_rc"])
                self.assertEqual(len(center["separation_um"]), 3)
                for entry in data["grids"]:
                    if entry["segment"] != seg:
                        continue
                    path = root / "input" / entry["directory"]
                    a, meta = project_check.read_grid(
                        path, item["shape_rc"], entry["sha256"]
                    )
                    self.assertEqual(
                        meta["coordinates"],
                        {"volume_uuid": data["target"], "scale_factor": 1.0},
                    )
                    self.assertEqual(meta["uuid"], path.stem)
                    self.assertEqual(meta["tiff_dimensions"], item["shape_rc"][::-1])
                    self.assertEqual(meta["scale"], [0.05, 0.05])
                    known = (a >= 0).all(-1)
                    self.assertTrue((a[~known] == -1).all())
                    self.assertEqual(
                        meta["bbox"],
                        [a[known].min(0).tolist(), a[known].max(0).tolist()],
                    )
                    self.assertEqual(
                        a[tuple(rc)].tolist(),
                        center["full_xyz_voxels"][entry["method"]],
                    )

    def test_holes_extrapolation_and_corrupted_input(self):
        root = self.unpack("PHerc0343")
        seg = "20261007213123"
        query = region_point.inspect(root, seg, 66, 169)
        self.assertEqual(query["status"], 1)
        self.assertFalse(query["clipped_retained"])
        self.assertEqual(query["nearest_clipped_9x9_center_rc"], [53, 149])
        mask = root / "masks" / seg / "support.tif"
        r, c = np.argwhere(region_point.tifffile.imread(mask) == 0)[0].tolist()
        query = region_point.inspect(root, seg, r, c)
        self.assertTrue(all(v is None for v in query["full_xyz_voxels"].values()))
        self.assertIsNone(query["separation_um"])
        for invalid in [(seg, -1, 0), (seg, 0, 339), ("../", 0, 0)]:
            with self.assertRaises(ValueError):
                region_point.inspect(root, *invalid)
        mask.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Changed file"):
            region_point.inspect(root, seg, 53, 149)
        with self.assertRaisesRegex(ValueError, "Changed file"):
            region_point.verify(root)

    def test_store_identity_and_damage(self):
        root = self.unpack("PHerc0343")
        m = json.loads((root / "manifest.json").read_bytes())
        b = kits.binding(m)
        kits.store_check(root, m, b)
        with self.assertRaisesRegex(ValueError, "volume identity"):
            kits.store_check(root, m, {**b, "url_id": "some-other-volume"})
        # The closed store is immutable. A changed expected XYZ digest
        # must fail even if all native SQLite records remain self-consistent.
        m["grids"][0]["xyz_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "transferred grid"):
            kits.store_check(root, m, b)

    def test_only_pinned_archive_is_accepted(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            shutil.copyfile(kits.REGION / "index.json", d / "index.json")
            (d / "PHerc0343-local.zip").write_bytes(b"changed")
            with (
                patch.object(kits, "REGION", d),
                patch.object(kits, "native", side_effect=AssertionError()),
            ):
                with self.assertRaisesRegex(ValueError, "Changed published ZIP"):
                    kits.replay(Path("unused"))
                (d / "index.json").write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "Changed region index"):
                    kits.replay(Path("unused"))


if __name__ == "__main__":
    unittest.main()
