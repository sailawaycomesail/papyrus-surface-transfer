"""Offline tests for local CT exports, native sections and comparison masks."""

import base64
import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import continuous
import reader
import reader_sections as sections


def export(folder, width=7):
    """Use the actual TIFF writer on an asymmetric crop with one missing ray."""
    z, y, x = np.indices((21, 13, 17))
    block = (z * 11 + y * 3 + x).astype("u1")
    crop = np.s_[2:10, 4 : 4 + width]
    geom = np.ones(block.shape[1:], bool)
    geom[crop][-1, -1] = False
    block[:, ~geom] = 0
    stack = block[(slice(None), *crop)]
    valid = geom[crop]
    use = valid.copy()
    use[0, 0] = False  # A geometric ray can have no contributing windows.
    xyz = np.stack([a[crop] for a in (x[0], y[0], z[0] + 30)]).astype("<f4")
    xyz[:, ~valid] = np.nan
    score = np.where(use, 0.5, np.nan).astype("<f4")
    isolated = np.where(valid, 0.25, np.nan).astype("<f4")
    isolated[1, 0] = np.nan
    planes = {
        "context": block,
        "context-support": geom.astype("u1") * 255,
        "support": use.astype("u1") * 255,
        "surface": stack[10],
        "coverage": use.astype("u1") * 4,
        "xyz": xyz,
        "score": score,
        "spread": score / 2,
        "isolated": isolated,
        "ink": use.astype("u1") * 127,
    }
    axes = {"context": "ZYX", "xyz": "CYX"}
    receipt = {
        "mode": "local",
        "case": "46527",
        "sample": "PHerc0814",
        "volume": "20261223201937",
        "origin_rc": [102, 204],
        "shape_rc": [8, width],
        "ct_plane": 10,
        "ct_offsets_voxels": continuous.DEPTH.tolist(),
        "window_px": 128,
        "stride_px": 64,
        "weights_sha256": continuous.WEIGHTS,
        "augmentation": "D4 mean logit" if width == 1 else "none",
        "supported_pixels": int(use.sum()),
        "comparison_pixels": int(use.sum()) - 1,
        "input": {
            "context_rc": [100, 200, 13, 17],
            "arrays": {
                "stack": continuous.digest(block),
                "support": continuous.digest(geom),
            },
        },
        "arrays": {
            k: continuous.save(folder, k, a, axes.get(k, "YX"))
            for k, a in planes.items()
        },
    }
    continuous.write_json(folder / "map.json", receipt)
    return receipt, planes


class LocalReader(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def run_reader(self):
        args = [
            "reader.py",
            "--from-export",
            str(self.root),
            "--output",
            str(self.root / "read.html"),
        ]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
            reader.main()

    def test_non_square_crop_exact_embedding_and_no_overwrite(self):
        _, a = export(self.root)
        header, data = reader.local(self.root)
        self.assertEqual(header["method"], reader.SINGLE)
        expected = a["context"][:, 2:10, 4:11]
        np.testing.assert_array_equal(data["stack"], expected)
        np.testing.assert_array_equal(data["support"], a["support"] == 255)
        self.assertTrue(np.isfinite(data["xyz"][:, 0, 0]).all())
        self.assertTrue(np.isnan(data["blended"][0, 0]))
        self.run_reader()
        out = self.root / "read.html"
        html = out.read_bytes()
        self.assertNotIn(str(self.root).encode(), html)
        self.assertIn(b">" + base64.b64encode(expected.tobytes()) + b"</script>", html)
        with self.assertRaises(FileExistsError):
            self.run_reader()
        self.assertEqual(out.read_bytes(), html)

    def test_single_column_tiff_and_d4(self):
        _, a = export(self.root, width=1)
        header, data = reader.local(self.root)
        self.assertEqual(header["method"], reader.D4)
        self.assertEqual(data["xyz"].shape, (3, 8, 1))
        np.testing.assert_array_equal(data["stack"], a["context"][:, 2:10, 4:5])

    def test_context_required_and_bad_receipts_leave_no_page(self):
        meta, _ = export(self.root)
        for change, reason in [
            ({"arrays": {}}, "--context"),
            ({"mode": "published"}, "--context"),
            ({"origin_rc": [99, 204]}, "outside its context"),
            ({"shape_rc": [8, True]}, "Out-of-bounds"),
            ({"weights_sha256": "wrong"}, "model settings"),
        ]:
            with self.subTest(reason=reason):
                (self.root / "map.json").write_text(json.dumps(meta | change))
                with self.assertRaisesRegex(ValueError, reason):
                    self.run_reader()
                self.assertFalse((self.root / "read.html").exists())

    def test_changed_bytes_and_inconsistent_rehashed_tiffs(self):
        for key, value, fresh, reason in [
            ("surface", 0, False, "Changed local TIFF"),
            ("surface", 0, True, "CT plane"),
            ("coverage", 10, True, "Coverage mismatch"),
            ("xyz", np.inf, True, "Invalid coordinates"),
            ("score", 1.1, True, "Invalid blended"),
            ("ink", 128, True, "byte encoding"),
            ("context-support", 0, True, "Context input"),
        ]:
            with self.subTest(key=key, fresh=fresh), TemporaryDirectory() as d:
                p = Path(d)
                meta, planes = export(p)
                a = planes[key].copy()
                a[..., 2, 0] = value
                (p / (key + ".tif")).unlink()
                info = continuous.save(p, key, a, meta["arrays"][key]["axes"])
                if fresh:
                    meta["arrays"][key] = info
                    (p / "map.json").write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, reason):
                    reader.local(p)


class Sections(unittest.TestCase):
    def test_intersections_half_open_edges_holes_and_clipping(self):
        y, x = np.indices((3, 4))
        mesh = np.stack([x + 10, y + 20, x + 3], -1)
        ok = np.ones_like(x, bool)

        def lines(z):
            return sections.trace(mesh, ok, np.array([10, 20, z]), 3).reshape(-1, 2, 2)

        half = lines(3.5)
        np.testing.assert_array_equal(half[..., 0], 3.5)
        np.testing.assert_allclose(
            np.sort(half[..., 1].ravel()), [3, 3.5, 3.5, 4, 4, 4.5, 4.5, 5]
        )
        self.assertEqual(len(lines(4)), 2)
        ok[0, 0] = False
        self.assertEqual(len(lines(4)), 1)
        self.assertEqual(len(lines(3)), 0)
        self.assertEqual(len(sections.trace(mesh, ok, np.array([100, 20, 4]), 3)), 0)

    def test_missing_anchor_xyz_rounding_and_trace_offsets(self):
        y, x = np.indices((8, 12))
        xyz = np.stack([100.5 + x, 208.5 + y, 305 + y], -1).astype("f4")
        ok = np.ones_like(x, bool)
        ok[2, 3] = False
        xyz[~ok] = 0
        methods = sections.LAYOUTS[1:]
        vol = Mock()
        vol.box.return_value = np.zeros((1, 161, 161), "u1")
        anchors, arrays = sections.collect(
            dict.fromkeys(methods, xyz), dict.fromkeys(methods, ok), vol
        )
        self.assertEqual(anchors[0], {"local_rc": [2, 3], "index": None})
        self.assertEqual(anchors[4]["index"], 3)
        self.assertEqual(anchors[4]["center_xyz"], [106, 212, 309])
        np.testing.assert_array_equal(vol.box.call_args_list[3].args[0], [309, 132, 26])
        self.assertEqual(arrays["xy"].shape, (8, 161, 161))
        for m in methods:
            end = 0
            for entry in anchors[1:]:
                start, count = entry["segments"][m]
                self.assertEqual(start, end)
                end += count
            self.assertEqual(end, len(arrays["trace_" + m]))
        ok[:] = False
        with self.assertRaisesRegex(ValueError, "No supported anchor"):
            sections.collect(
                dict.fromkeys(methods, xyz), dict.fromkeys(methods, ok), vol
            )
        self.assertEqual(vol.box.call_count, 8)

    def test_archived_edge_rejects_wrong_xyz_and_trace_offsets(self):
        root, key = reader.ROOT, "46527-edge"
        row = next(r for r in reader.read(root, "index.json") if r["id"] == key)
        with np.load(root / (key + ".npz"), allow_pickle=False) as f:
            a = {k: f[k] for k in ("support", "xyz", "stack")}
        entry = reader.read(root, "sections.json")[key]
        reader.section_data(root, row.copy(), a.copy(), entry)
        for change, reason in [
            ({"center_xyz": [0, 0, 0]}, "XY location"),
            ({"segments": {"smooth": [-1, 1]}}, "Misaligned trace"),
        ]:
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                first, *rest = entry["anchors"]
                bad = entry | {"anchors": [first | change, *rest]}
                reader.section_data(root, row.copy(), a.copy(), bad)

    def test_correlations_use_only_common_rays_and_half_tile_cutoff(self):
        mask = np.zeros((64, 128), bool)
        mask[:32] = True
        mask[0, -1] = False
        ref = np.arange(21 * mask.size, dtype="u1").reshape((21, *mask.shape))
        smooth = ref.copy()
        smooth[:, ~mask] = 0
        axial = ref.copy()
        axial[10] = 255 - ref[10]
        out = sections.assessment(
            {"previous": ref, "unchanged": 255 - ref, "smooth": smooth, "axial": axial},
            mask,
        )
        self.assertEqual(out["common"], 4095)
        self.assertEqual([a["local_rc"] for a in out["tiles"]], [[0, 0]])
        self.assertEqual(out["tiles"][0]["common"], 2048)
        self.assertEqual(out["smooth"]["stack"], 1)
        self.assertEqual(out["unchanged"]["stack"], -1)
        self.assertEqual(out["axial"]["plane_10"], -1)
        self.assertGreater(out["axial"]["stack"], 0.8)
        self.assertIsNone(sections.correlation(ref, ref, mask & False))
        self.assertIsNone(sections.correlation(ref, np.zeros_like(ref), mask))


if __name__ == "__main__":
    unittest.main()
