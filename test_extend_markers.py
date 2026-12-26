# SPDX-License-Identifier: MIT
"""Reassemble PHerc1447 and exercise the frame, one-row extension and rejection rules."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import extend_markers as ext
import field_return as field
import numpy as np
import prepare_markers as setup

RESULTS = Path(__file__).resolve().parent / "results"
ARCHIVE = RESULTS / "locator/PHerc1447-small.zip"
ROW = RESULTS / "markers/PHerc1447-y2769.u8"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree(root):
    return {
        p.relative_to(root): sha(p.read_bytes()) for p in root.rglob("*") if p.is_file()
    }


class TestExtendMarkers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.prepared = self.base / "ready"
        self.out = self.base / "extended"
        setup.prepare(ARCHIVE, self.prepared)

    def test_copied_ct_is_unchanged_and_edited_frame_is_separate(self):
        snapshot = tree(self.prepared)
        frame = ext.extend(self.prepared, ROW, self.out)
        self.assertEqual(snapshot, tree(self.prepared))
        self.assertEqual(json.loads((self.out / "frame.json").read_bytes()), frame)
        self.assertNotEqual(frame["new_volume"], frame["old_volume"])
        self.assertNotEqual(frame["new_surface"], frame["old_surface"])
        self.assertEqual(frame["origin_xyz"], [4602, 2769, 22225])
        self.assertEqual(frame["old_origin_xyz"], [4602, 2770, 22225])
        self.assertEqual(frame["shape_zyx"], [144, 113, 144])
        self.assertEqual(frame["voxel_um"], 8.64)
        self.assertFalse(list(self.out.rglob("*.vcobj")))
        before = field.volume(
            self.prepared / "project", field.read_doc(self.prepared / "field.json")
        )
        after = field.volume(self.out, {**frame, "volume": frame["new_volume"]})
        self.assertEqual(before.tobytes(), after[:, 1:, :].tobytes())
        self.assertEqual(after[:, 0, :].tobytes(), ROW.read_bytes())
        old, _ = field.read_grid(self.prepared / "inputs/local.tifxyz", [5, 5])
        new, m = field.read_grid(self.out / "local.tifxyz", [5, 5])
        np.testing.assert_array_equal(
            old.astype(float) + frame["old_origin_xyz"],
            new.astype(float) + frame["origin_xyz"],
        )
        self.assertEqual(
            m["coordinates"], {"volume_uuid": frame["new_volume"], "scale_factor": 1}
        )
        self.assertEqual(m["uuid"], frame["new_surface"])
        with self.assertRaises(FileExistsError):
            ext.extend(self.prepared, ROW, self.out)

    def test_changed_row_or_frame_cannot_be_used(self):
        bad = self.base / "random.u8"
        bad.write_bytes(bytes(20736))
        with self.assertRaisesRegex(ValueError, "Y=2769"):
            ext.extend(self.prepared, bad, self.out)
        self.assertFalse(self.out.exists())
        path = self.prepared / "inputs/local.tifxyz/meta.json"
        meta = field.read_doc(path)
        meta["coordinates"]["volume_uuid"] = "different"
        field.store_doc(path, meta)
        with self.assertRaisesRegex(ValueError, "reference grid changed"):
            ext.extend(self.prepared, ROW, self.out)
        self.assertFalse(self.out.exists())

    def test_refuse_output_inside_original(self):
        snapshot = tree(self.prepared)
        for dest in (
            self.prepared / "added",
            self.prepared / "project" / "ct.zarr" / "added",
        ):
            with self.assertRaisesRegex(ValueError, "outside the original inputs"):
                ext.extend(self.prepared, ROW, dest)
        self.assertEqual(snapshot, tree(self.prepared))

    def test_source_receipt(self):
        rec = field.read_doc(ROW.with_name("source.json"))
        self.assertEqual(rec["supplement_sha256"], sha(ROW.read_bytes()))
        self.assertEqual(rec["expanded_zyx_sha256"], ext.EXPANDED)
        self.assertEqual(
            rec["source"],
            field.read_doc(self.prepared / "field.json")["source_url"] + "0/",
        )
        rows = rec["already_decoded_chunks"]
        expected = {
            (z, y, x)
            for z in range(347, 350)
            for y in range(43, 46)
            for x in range(71, 75)
        }
        self.assertEqual({tuple(r["chunk_zyx"]) for r in rows}, expected)
        self.assertEqual(len(rows), 36)
        self.assertEqual(sum(r["supports_added_row"] for r in rows), 12)
        self.assertTrue(
            all(r["supports_added_row"] == (r["chunk_zyx"][1] == 43) for r in rows)
        )


if __name__ == "__main__":
    unittest.main()
