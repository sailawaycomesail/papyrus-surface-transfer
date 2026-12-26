# SPDX-License-Identifier: MIT
"""Check all ten kits against source grids, saved observations and GUI images."""

from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from field_return import h, read_doc
from project_check import BASE, INDEX, members, scan
import remote_project


class PublishedProjects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kits = scan()
        cls.trials = read_doc(BASE / "validation.json")
        cls.reference = read_doc(BASE / "remote.json")
        cls.comparison = read_doc(BASE / "comparison.json")

    def test_released_bytes(self):
        self.assertEqual(self.kits, read_doc(INDEX))
        self.assertEqual(set(self.kits), set(remote_project.SAMPLES))
        self.assertEqual(set(self.kits), set(self.trials["samples"]))
        self.assertEqual(self.trials["pin"], self.comparison["commit"])
        self.assertEqual(self.reference["pin"], self.comparison["commit"])
        self.assertEqual(
            self.trials["application"]["sha256"], self.comparison["appimage_sha256"]
        )

    def test_full_geometry_and_volume_names(self):
        for s, k in self.kits.items():
            with self.subTest(sample=s):
                a = k["full"]
                b = self.trials["samples"][s]["full"]
                ref = self.reference["samples"][s]
                self.assertEqual(a["surfaces"], ref["baseline_catalog_surfaces"])
                self.assertEqual(0, ref["baseline_direct_surfaces"])
                self.assertEqual(a["surfaces"], b["unrelated_targets_rejected"])
                self.assertTrue(b["stale_write_rejected"])
                self.assertEqual(b["history_versions_verified"], 3 * a["surfaces"])
                for key, id_key in [
                    ("tested_with_catalog", "volume"),
                    ("tested_without_catalog", "url_id"),
                ]:
                    r = b[key]
                    self.assertEqual(r["catalog"], id_key == "volume")
                    for name in ("volume_id", "annotation_id"):
                        self.assertEqual(r[name], ref[id_key])
                    for name in ("pitch_um", "sha256", "shape_zyx", "chunk_zyx"):
                        self.assertEqual(r[name], ref[name])
                    self.assertEqual(r["annotation_scale"], 1)
        for k, total in [("surfaces", 94), ("valid", 7496586), ("holes", 4027220)]:
            self.assertEqual(sum(q["full"][k] for q in self.kits.values()), total)

    def test_saved_edits(self):
        rim = 0
        for s, k in self.kits.items():
            with self.subTest(sample=s):
                a = k["field"]
                t = self.trials["samples"][s]["field"]
                self.assertTrue(t["writable"])
                self.assertEqual(t["desktop_volume"], t["native"]["volume"])
                self.assertEqual(t["scale"], t["native"]["scale"])
                for key in ("ct_bytes", "ct_sha256", "controls"):
                    self.assertEqual(a[key], t["native"][key])
                states = t["returned"]
                self.assertEqual(states["initial"], states["restored"])
                for key, count in [
                    ("initial", 0),
                    ("first", 1),
                    ("second", 1),
                    ("brush", a["brush"]["changed"]),
                ]:
                    self.assertTrue(states[key]["store_equal_to_export"])
                    self.assertEqual(states[key]["controls_changed"], count)
                for key, stage in [("brush", "brush"), ("example-edit", "first")]:
                    self.assertEqual(
                        states[stage]["output_xyz_sha256"], a[key]["xyz_sha256"]
                    )
                self.assertNotEqual(states["first"], states["second"])
                self.assertLess(a["brush"]["max_rounding_error_voxels"], 0.001)
                rim += t["brush_border_changed"]
        self.assertEqual(rim, 144)
        self.assertEqual(
            sum(k["field"]["brush"]["changed"] for k in self.kits.values()), 389
        )
        for key, total in [
            ("ct_bytes", 33742848),
            ("controls", 405),
            ("holes", 193201),
            ("parent_positions", 464823),
        ]:
            self.assertEqual(sum(k["field"][key] for k in self.kits.values()), total)

    def test_desktop_pair(self):
        p = self.comparison
        full = self.kits[p["project"]]["full"]
        unlinked, linked = [p["conditions"][name] for name in ("unlinked", "linked")]
        for name in (
            "project_sha256",
            "surface_uuid",
            "surface_manifest_sha256",
            "volume_id",
            "voxel_um",
        ):
            self.assertEqual(unlinked[name], linked[name])
        self.assertEqual(full["project_sha256"], linked["project_sha256"])
        self.assertEqual(full["store_sha256"], linked["store_sha256"])
        self.assertEqual(unlinked["activation_error"]["code"], -32005)
        self.assertTrue(
            unlinked["after_opening_another_copy_with_cached_catalog"]["activated"]
        )
        captures = []
        for name in ("unlinked", "linked"):
            d = p["conditions"][name]
            self.assertEqual(d["bound_at_open"], name == "linked")
            self.assertEqual(d["active_after_request"], name == "linked")
            path = BASE / (name + ".png")
            self.assertEqual(h(path.read_bytes()), d["screenshot_sha256"])
            with Image.open(path) as im:
                captures.append(np.array(im))
        x, y = [
            np.concatenate([im[82:460, 722:1430], im[500:882, 722:1430]])
            for im in captures
        ]
        mask = (np.ptp(x, axis=2) == 0) & (np.ptp(y, axis=2) == 0)
        self.assertEqual(int(mask.sum()), p["display_check"]["gray_in_both"])
        self.assertEqual(int(((x == y).all(axis=2) & mask).sum()), 532035)
        np.testing.assert_array_equal(x[mask], y[mask])

    def test_desktop_full_and_review(self):
        desktop = read_doc(BASE / "desktop.json")
        review = read_doc(BASE / "review.json")
        self.assertEqual(desktop["application"], review["application"])
        self.assertEqual(
            desktop["application"]["appimage_sha256"],
            self.trials["application"]["sha256"],
        )
        self.assertEqual(
            desktop["totals"],
            {"listed": 94, "bound": 94, "writable": 94, "activation_count": 5},
        )
        k = self.kits["PHerc0211"]
        for name in ("project_sha256", "store_sha256"):
            self.assertEqual(k["review"][name], review[name])
        for name in ("listed", "activated", "bound", "writable", "untrimmed_exports"):
            self.assertEqual(review[name], 2)
        self.assertTrue(review["hole_mask_preserved"])
        self.assertTrue(review["all_before_and_after_coordinates_match_return_json"])
        self.assertEqual(review["changed_controls"], k["field"]["brush"]["changed"])
        self.assertEqual(k["review"]["holes"], 2 * k["full"]["holes"])
        self.assertEqual(k["review"]["valid"], 2 * k["full"]["valid"])
        observed = self.trials["samples"]["PHerc0211"]["field"]["returned"]
        for row in review["surfaces"]:
            stage = {"original": "initial", "returned": "brush"}[row["role"]]
            self.assertEqual(row["input_xyz_sha256"], row["export_xyz_sha256"])
            self.assertEqual(
                row["export_xyz_sha256"], observed[stage]["output_xyz_sha256"]
            )
            self.assertEqual(row["holes"], k["full"]["holes"])

    def test_rebuilt_project_counts(self):
        records = read_doc(BASE / "returns.json")
        self.assertEqual(set(records), set(self.kits))
        for s, k in self.kits.items():
            a = records[s]["native"]
            q = records[s]["grid"]
            self.assertEqual(q["directory"], a["returned_surface"] + ".tifxyz")
            self.assertEqual(a["wrong_ids_rejected"], a["surfaces"])
            self.assertEqual(a["surfaces"], k["full"]["surfaces"] + 1)
            self.assertEqual(
                a["slots"],
                k["full"]["valid"]
                + k["full"]["holes"]
                + k["field"]["parent_positions"],
            )
            self.assertEqual(
                a["valid_controls"],
                k["full"]["valid"]
                + k["field"]["parent_positions"]
                - k["field"]["holes"],
            )
            for key in ("changed", "xyz_sha256"):
                self.assertEqual(q[key], k["field"]["brush"][key])

    def test_stage_the_supplied_stroke(self):
        with TemporaryDirectory() as t:
            field = Path(t) / "field"
            members(BASE / "PHerc0211-field.zip", field)
            binding = remote_project.stage("PHerc0211", Path(t))
            edit = field / "brush.tifxyz"
            with self.assertRaisesRegex(ValueError, "different scan"):
                remote_project.stage_return(
                    Path(t), dict(binding, volume="other"), field, edit
                )
            with self.assertRaisesRegex(ValueError, "outer controls"):
                remote_project.stage_return(Path(t), binding, field, edit)
            d = remote_project.stage_return(Path(t), binding, field, edit, True)
            self.assertEqual(d, read_doc(BASE / "returns.json")["PHerc0211"]["grid"])

    def test_reject_an_unedited_store_before_native_launch(self):
        with (
            TemporaryDirectory() as t,
            patch.object(remote_project.subprocess, "run") as launch,
        ):
            field = Path(t) / "field"
            members(BASE / "PHerc0211-field.zip", field)
            out = Path(t) / "destination"
            with self.assertRaisesRegex(ValueError, "No changed controls"):
                remote_project.run(
                    "PHerc0211",
                    out,
                    Path(__file__),
                    return_field=(field, field / "surfaces.vcobj"),
                )
            self.assertFalse(out.exists())
            launch.assert_not_called()

    def test_comparison_does_not_accept_existing_kit(self):
        with self.assertRaisesRegex(ValueError, "new project"):
            remote_project.run(
                "PHerc0211",
                Path("."),
                Path("unused"),
                check_kit=Path("."),
                comparison=True,
            )


if __name__ == "__main__":
    unittest.main()
