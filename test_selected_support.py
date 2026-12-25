"""Offline checks of the released masks and non-destructive filtered export."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import selected_support as support
from mesh import load_grid, valid_mask


class SelectedMasks(unittest.TestCase):
    def test_hull_and_two_distinct_ct_lookups(self):
        reg = {
            "points": [
                {"split": "train", "used_for_fit": True, "old_xyz": p}
                for p in [[0, 0, 0], [96, 0, 0], [0, 96, 0], [0, 0, 96]]
            ]
        }
        outsider = {"split": "test", "used_for_fit": False, "old_xyz": [95, 95, 95]}
        reg["points"].append(outsider)
        hull = support.training_hull(reg)
        old = np.array(
            [[[1, 1, 1], [35, 2, 3], [5, 35, 1], [64, 66, 3], [-1, -1, -1]]], np.float32
        )
        new = old.copy()
        new[0, 2] = [65, 3, 3]
        a = np.ones((3, 3, 3), dtype=np.uint8)
        b = a.copy()
        a[0, 0, 1] = 0
        b[0, 0, 2] = 0
        mask = support.flags_for(old, new, hull, a, b)
        np.testing.assert_array_equal(mask, [[15, 11, 7, 13, 0]])
        out = support.restrict(new, mask)
        np.testing.assert_array_equal(out[0, 0], old[0, 0])
        np.testing.assert_array_equal(out[0, 1:], -1)
        self.assertEqual(support.coverage_counts(mask)["status"], "sparse")
        outsider["used_for_fit"] = True
        with self.assertRaises(ValueError):
            support.training_hull(reg)

    def test_all_masks_and_joins(self):
        manifest = support.read(support.ROOT / "masks.json")
        retro = support.read(support.ROOT / "retrospective.json")
        rows = []
        masks = {}
        for sample, scan in manifest["samples"].items():
            self.assertEqual(support.aggregate(scan["grids"]), scan["counts"])
            for row in scan["grids"]:
                mask = support.load_mask(row)
                masks[sample, row["segment"]] = mask
                self.assertTrue(np.isin(mask, [0, 1, 3, 5, 7, 9, 11, 13, 15]).all())
                rows.append(row)
        self.assertEqual(len(rows), 94)
        self.assertEqual(support.aggregate(rows), manifest["counts"])
        self.assertEqual(manifest["counts"]["kept"], 6586167)
        self.assertEqual(manifest["counts"]["sparse"], 12)
        for probe in retro["sites"]:
            code = int(masks[probe["sample"], probe["segment"]][tuple(probe["rc"])])
            self.assertEqual(code, probe["flags"])
            self.assertEqual(code == support.REQUIRED, probe["eligible"])
        self.assertEqual(len(retro["sites"]), 3760)
        self.assertEqual(sum(p["eligible"] for p in retro["sites"]), 3060)

    def test_export_single_grid_and_refuse_overwrite(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "requests.sessions.Session.request",
                side_effect=AssertionError("network"),
            ),
        ):
            folder = Path(tmp) / "first"
            counts = support.export(folder, "PHerc0211")
            self.assertEqual(counts["grids"], 1)
            rec = support.read(folder / "manifest.json")["grids"][0]
            grid, attrs = load_grid(folder / rec["output"])
            info = support.read(support.ROOT / "masks.json")["samples"]["PHerc0211"]
            row = info["grids"][0]
            with ZipFile(support.BUNDLES / info["archive"]) as archive:
                before, old_attrs = support.zip_grid(archive, row)
            keep = support.load_mask(row) == 15
            self.assertEqual(old_attrs["scale"], attrs["scale"])
            np.testing.assert_array_equal(valid_mask(grid), keep)
            np.testing.assert_array_equal(grid[keep], before[keep])
            np.testing.assert_array_equal(
                grid[~valid_mask(before)], before[~valid_mask(before)]
            )
            with self.assertRaises(FileExistsError):
                support.export(folder, "PHerc0211")

    def test_empty_grid_skipped_with_warning(self):
        data = support.read(support.ROOT / "masks.json")
        row = data["samples"]["PHerc0211"]["grids"][0]
        present = support.load_mask(row) > 0
        row["status"] = "empty"
        row["kept"] = 0
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(support, "read", return_value=data),
            patch.object(support, "load_mask", return_value=present.astype(np.uint8)),
        ):
            out = Path(tmp) / "empty"
            with self.assertWarnsRegex(UserWarning, "skipped"):
                counts = support.export(out, "PHerc0211")
            self.assertEqual(counts["empty"], 1)
            self.assertEqual(list(out.rglob("*.tifxyz")), [])
            self.assertIsNone(
                json.loads((out / "manifest.json").read_text())["grids"][0]["output"]
            )

    def test_reject_inconsistent_masks(self):
        with self.assertRaises(ValueError):
            support.restrict(np.zeros((3, 3, 3)), np.zeros((3, 3), np.uint8))
        row = support.read(support.ROOT / "masks.json")["samples"]["PHerc0211"][
            "grids"
        ][0]
        with self.assertRaises(ValueError):
            support.load_mask({**row, "mask_sha256": "0" * 64})


if __name__ == "__main__":
    unittest.main()
