# SPDX-License-Identifier: MIT
"""Offline tests of the published demo CT, native stores and actual desktop exports."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import demo_region as demo
import field_return as fr
import numpy as np
import project_check


class DemoTests(unittest.TestCase):
    def unpack(self, sample):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        project_check.members(demo.REGION / (sample + "-offline.zip"), root)
        return root

    def test_archive_and_originals(self):
        with (
            patch.object(
                demo, "native", side_effect=AssertionError("unexpected native call")
            ),
            patch(
                "requests.Session.send",
                side_effect=AssertionError("unexpected request"),
            ),
        ):
            rows = demo.replay()
        self.assertEqual(rows["PHerc0343"]["center_rc"], [53, 149])
        self.assertEqual(rows["PHerc0343P"]["center_rc"], [85, 75])
        for sample, size in (("PHerc0343", 6_339_300), ("PHerc0343P", 4_751_040)):
            pair = rows[sample]["projects"]
            self.assertEqual({p["native"]["ct_bytes"] for p in pair.values()}, {size})
            self.assertEqual(len({p["native"]["ct_sha256"] for p in pair.values()}), 1)
            self.assertEqual(
                len({p["native"]["surface_uuid"] for p in pair.values()}), 2
            )

    def test_boundary_and_local_to_parent(self):
        for sample in demo.SEGMENTS:
            root = self.unpack(sample)
            for method in demo.METHODS:
                with self.subTest(sample=sample, method=method):
                    folder = root / sample / method
                    spec, parent, _, before = fr.load_field(folder)
                    r, c = spec["center_rc"]
                    ring = parent[r - 4 : r + 5, c - 4 : c + 5]
                    self.assertEqual(ring.shape, (9, 9, 3))
                    self.assertTrue((ring >= 0).all())
                    # The former 9x9 editable size does not have an exterior ring.
                    self.assertFalse((parent[r - 5 : r + 6, c - 5 : c + 6] >= 0).all())
                    np.testing.assert_array_equal(
                        before.astype(float) + spec["origin_xyz"], ring[1:-1, 1:-1]
                    )
                    points, meta = fr.read_grid(folder / "example-edit.tifxyz", [7, 7])
                    with self.assertRaisesRegex(ValueError, "outer controls"):
                        fr.apply(spec, parent, before, points, meta)
                    after, report = fr.apply(
                        spec, parent, before, points, meta, include_rim=True
                    )
                    changes = np.zeros(parent.shape[:2], bool)
                    changes[r - 3 : r + 4, c - 3 : c + 4] = True
                    np.testing.assert_array_equal(
                        (after != parent).any(axis=2), changes
                    )
                    target = (points.astype(float) + spec["origin_xyz"]).astype("<f4")
                    np.testing.assert_array_equal(after[changes], target.reshape(-1, 3))
                    self.assertEqual(report["changed"], 49)
                    self.assertTrue(report["boundary_moved"])
                    self.assertAlmostEqual(report["max_motion_voxels"], 0.20, places=5)
                    missing = parent.copy()
                    missing[r - 4, c] = -1
                    with self.assertRaisesRegex(
                        ValueError, "Incomplete outer neighbors"
                    ):
                        fr.apply(spec, missing, before, points, meta, include_rim=True)

    def test_reject_wrong_placement_and_modified_ct(self):
        root = self.unpack("PHerc0343") / "PHerc0343"
        field = root / "profile"
        output = root / "unused"
        wrong = root / "axial" / "example-edit.tifxyz"
        with self.assertRaisesRegex(ValueError, "Wrong surface export"):
            fr.return_edit(field, wrong, output, include_rim=True)
        block = field / "ct.zarr/0.0.0"
        data = bytearray(block.read_bytes())
        data[0] ^= 1
        block.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "CT differs"):
            fr.return_edit(
                field, field / "example-edit.tifxyz", output, include_rim=True
            )
        self.assertFalse(output.exists())

    def test_standalone_helper(self):
        root = self.unpack("PHerc0343P")
        field = "PHerc0343P/axial"

        def run(*args):
            cmd = [sys.executable, "-B", "field_return.py", field, *args]
            return subprocess.check_output(cmd, cwd=root, text=True)

        self.assertIn("49 control positions verified", run("--verify"))
        saved = json.loads(run(field + "/surfaces.vcobj", "untouched"))
        self.assertEqual(saved["changed"], 0)
        example = json.loads(
            run(field + "/example-edit.tifxyz", "result", "--include-rim")
        )
        self.assertEqual(example["changed"], 49)
        self.assertEqual(example, fr.read_doc(root / "result/return.json"))
        (new,) = (root / "result").glob("*.tifxyz")
        duplicate = fr.read_doc(root / field / "field.json")
        array, _ = fr.read_grid(new, duplicate["parent_shape_rc"])
        self.assertEqual(fr.h(array.astype("<f4").tobytes()), example["xyz_sha256"])


if __name__ == "__main__":
    unittest.main()
