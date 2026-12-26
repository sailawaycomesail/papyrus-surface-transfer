# SPDX-License-Identifier: MIT
"""Regression checks for the paired evidence, CT review and checked project return."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import aim_conflict
import aim_push
import aim_replay as ar
import field_return as fr
import join_view as view
import remote_project as rp
from project_check import BASE, members


class Recorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = ar.cases()
        cls.a, cls.b = cls.rows[:2]
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        kit = cls.root / "case"
        members(ar.DATA / "PHerc0211-join.zip", kit)
        cls.fields = [
            (kit / key, kit / key / "brush.tifxyz")
            for key in ("09-locator", "10-locator")
        ]

    def test_placement_and_threshold(self):
        first = ar.comparison(self.a, self.b)
        self.assertTrue(first["matched"])
        self.assertEqual(first["rounded_target_difference_voxels"], 0)
        near, loc = self.rows[8:10]
        result = ar.comparison(near, loc)
        self.assertFalse(result["matched"])
        self.assertFalse(result["nearest"])
        self.assertTrue(result["locator"])
        self.assertTrue(near["unique_target_peak"] and loc["unique_target_peak"])

    def test_aim_refusals(self):
        for key, value in (
            ("hover_xyz", [1, 1, 1]),
            ("peak_count", 2),
            ("projected_target_delta_xyz", [0, 0, 0]),
            ("stopped", False),
            ("central_normal_xyz", [0, 0, 1]),
            ("target_local_xyz", [0, 0, 0]),
            ("single_step", False),
            ("changed_rim", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ar.check_aim({**self.a, key: value})
        with self.assertRaises(ValueError):
            ar.comparison(self.a, self.rows[2])
        with self.assertRaises(ValueError):
            ar.edited({**self.a, "edited_xyz_le_f32": "AAAA"})

    def test_aim_stops_before_edits(self):
        field, _ = self.fields[0]
        spec = fr.read_doc(field / "field.json")
        with patch.object(aim_push, "call") as call:
            with self.assertRaises(ValueError):
                aim_push.aim(None, "field.vcproj", field, spec["grid_origin_rc"])
            call.assert_not_called()
            call.return_value = {"project": {"path": "different"}}
            with self.assertRaises(ValueError):
                aim_push.aim(None, "field.vcproj", field, [16, 294])
            self.assertEqual([a.args[1] for a in call.call_args_list], ["state.get"])

    def test_real_conflicting_edits(self):
        self.assertEqual(aim_conflict.verify()["conflicting_controls"], 68)

    def test_recreate_exports(self):
        for field, edited in self.fields:
            row = next(r for r in self.rows if r["id"] == field.name)
            spec = fr.read_doc(field / "field.json")
            with TemporaryDirectory() as tmp:
                out = Path(tmp) / "edit.tifxyz"
                ar.export(row, spec, out)
                self.assertEqual(
                    fr.read_grid(out, [9, 9])[0].tobytes(),
                    fr.read_grid(edited, [9, 9])[0].tobytes(),
                )
                with self.assertRaises(ValueError):
                    ar.export(row, spec, out)
                with self.assertRaises(ValueError):
                    ar.export(
                        row, {**spec, "segment": "wrong"}, Path(tmp) / "wrong.tifxyz"
                    )

    def test_view_review(self):
        with self.assertRaises(ValueError):
            view.personal(self.fields, False)
        data = view.personal(self.fields, True)
        case = data["sets"][0]
        self.assertEqual(
            (case["changed"], case["cells"], case["conflicts"]), (136, 172, [])
        )
        self.assertEqual(
            case["digest"],
            "52d767f814af7daa56c4251439e77f963ca1d8d03c6784c8eb88bb892d2b48a2",
        )
        a, b = data["views"].values()
        self.assertEqual(a["window"], b["window"])
        self.assertEqual(a["xy"]["window"], b["xy"]["window"])
        self.assertNotEqual(a["original"], a["saved"])
        with TemporaryDirectory() as tmp:
            page = Path(tmp) / "check.html"
            view.write(page, data)
            self.assertNotIn(str(self.root), page.read_text())
            self.assertNotIn("/*DATA*/null", page.read_text())
            with self.assertRaises(FileExistsError):
                view.write(page, data)
            with self.assertRaises(ValueError):
                view.write(Path(tmp) / "bad", {"label": "</script>"})

    def test_shared_contrast(self):
        def field(values):
            return {
                "original": values,
                "saved": values.copy(),
                "xy": values.astype("u1"),
            }

        a, b = (
            field(np.arange(16).reshape(4, 4)),
            field(np.arange(20, 36).reshape(4, 4)),
        )
        view.paired_contrast(a, b)
        self.assertEqual(a["window"], b["window"])
        self.assertEqual(a["original"], a["saved"])
        self.assertNotEqual(a["original"], b["original"])
        self.assertEqual(a["xy"]["shape"], [4, 4])
        flat = field(np.ones((3, 3)))
        with self.assertRaises(ValueError):
            view.paired_contrast(flat, copy.deepcopy(flat))

    def test_native_staging(self):
        with TemporaryDirectory() as tmp, patch.object(rp, "RESULTS", BASE.parent):
            base = Path(tmp)
            binding = rp.stage("PHerc0211", base)
            parts = []
            for idx, (field, edit) in enumerate(self.fields):
                dest = base / f"return-{idx}"
                fr.return_edit(field, edit, dest, include_rim=True)
                parts.append((field, dest, edit))
            report = rp.stage_join(base, binding, parts)
            self.assertEqual(report["changed"], 136)
            self.assertEqual(fr.read_doc(base / "returned-grid.json"), report)
            self.assertEqual(
                fr.read_doc(base / "returned/join.json")["xyz_sha256"],
                report["xyz_sha256"],
            )
            self.assertTrue((base / "input" / report["directory"] / "x.tif").is_file())

    def test_native_guards(self):
        denied = self.root / "never"
        part = (self.root / "fake", self.root / "return", self.root / "edit")
        for opts in (
            {"parts": [part]},
            {"parts": [part, part], "comparison": True},
            {"parts": [part, part], "live": True},
            {"parts": [part, part], "include_rim": True},
            {"parts": [part, part], "return_field": part[:2]},
        ):
            with self.assertRaises(ValueError):
                rp.run("PHerc0211", denied, Path("unused"), **opts)
        with self.assertRaises(ValueError):
            rp.run("PHerc0211", part[0] / "sub", Path("unused"), parts=[part, part])
        self.assertFalse(denied.exists())


if __name__ == "__main__":
    unittest.main()
