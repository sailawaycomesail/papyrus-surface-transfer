"""Offline PHerc0009B export checks with generated rays and scalar values."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import tifffile

import nine_export as ne
import nine_render as render
from mesh import load_grid
from ray_villa import native


def example(method="guard"):
    r, c = np.indices((128, 128), dtype=float)
    p = np.stack([r + 64.25, c + 160.5, r * 0 + 190.75], axis=-1)
    n = np.zeros_like(p)
    n[..., 2] = 1
    ok = np.ones((127, 127), bool)
    ok[7, 42] = False
    valid = np.ones((128, 128), bool)
    valid[7:9, 42:44] = False
    valid[-1, 22] = False
    array = np.broadcast_to(
        np.arange(21, dtype="u1")[:, None, None], (21, 128, 128)
    ).copy()
    array[:, ~valid] = 0
    array[:, 2, 3] = 0
    frame = p, n, ok, valid
    box = render.box_limits([frame])
    rep = {
        "method": method,
        "origin_rc": [512, 128],
        "valid": int(valid.sum()),
        "volume": render.OLD if method == "previous" else render.DEC,
        "depth_um": render.DEPTH_UM.tolist(),
        "chunks_zyx": box,
        "chunks": {",".join(map(str, k)): "a" * 64 for k in render.chunks(box)},
    }
    return rep, array, frame


class ExportTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(
            patch("requests.Session.request", side_effect=AssertionError("No network"))
        )

    def test_exact_files_depth_and_missing_semantics(self):
        dst = self.root / "out"
        report, stack, frame = example()
        saved = ne.export(dst, report, stack, frame)
        self.assertEqual(saved, json.loads((dst / "map.json").read_text()))
        self.assertEqual(saved["plane10_offset_um"], 1.2005)
        self.assertAlmostEqual(saved["depth_voxels"][10], 1.2005 / 8.64)
        self.assertEqual(saved["all_zero_valid_rays"], 1)
        self.assertEqual(saved["control_grid"], "smooth")
        self.assertEqual(saved["volume"], render.DEC)
        self.assertEqual(
            set(saved["files"]),
            {
                "xyz.tif",
                "stack.tif",
                "normal.tif",
                "plane10.tif",
                "valid.tif",
                "quad_ok.tif",
            },
        )
        grid, meta = load_grid(dst / saved["dense_grid"])
        self.assertEqual(meta["scale"], [1, 1])
        np.testing.assert_array_equal(tifffile.imread(dst / "plane10.tif"), stack[10])
        np.testing.assert_array_equal(tifffile.imread(dst / "stack.tif"), stack)
        np.testing.assert_array_equal(
            tifffile.imread(dst / "xyz.tif"), grid.transpose(2, 0, 1)
        )
        p, n, ok, valid = frame
        self.assertTrue((grid[~valid] == -1).all())
        np.testing.assert_array_equal(grid[valid], p[valid].astype("f4"))
        np.testing.assert_array_equal(
            tifffile.imread(dst / "normal.tif"),
            (n * valid[..., None]).transpose(2, 0, 1),
        )
        np.testing.assert_array_equal(tifffile.imread(dst / "valid.tif"), valid)
        np.testing.assert_array_equal(tifffile.imread(dst / "quad_ok.tif"), ok)
        with self.assertRaisesRegex(ValueError, "new output"):
            ne.export(dst, report, stack, frame)

    def test_scan_and_lattice_combinations(self):
        for method in ne.METHODS:
            info = ne.sidecar(*example(method))
            if method in ("previous", "unchanged"):
                self.assertEqual(info["control_grid"], "previous")
            else:
                self.assertEqual(
                    info["control_grid"], "axial" if method == "axial" else "smooth"
                )
            self.assertEqual(
                info["volume"], render.OLD if method == "previous" else render.DEC
            )

    def test_inconsistent_stack_and_metadata_refused_before_write(self):
        dst = self.root / "out"
        report, a, frame = example()
        for key, value in [
            ("valid", 1),
            ("volume", render.OLD),
            ("method", "unrecognized"),
            ("chunks", {}),
            ("depth_um", [0.0] * 21),
            ("origin_rc", [-1, 4]),
        ]:
            with self.assertRaises(ValueError):
                ne.export(dst, {**report, key: value}, a, frame)
            self.assertFalse(dst.exists())
        for array in [a[:20], a.astype("f4"), a + 1]:
            with self.assertRaises(ValueError):
                ne.export(dst, report, array, frame)
            self.assertFalse(dst.exists())
        frame[3][7, 42] = True
        with self.assertRaisesRegex(ValueError, "incident"):
            ne.export(dst, report, a, frame)

    def test_partial_output_is_never_published(self):
        with (
            patch.object(ne, "save_grid", side_effect=OSError("mock write failure")),
            self.assertRaises(OSError),
        ):
            ne.export(self.root / "out", *example())
        self.assertFalse(list(self.root.iterdir()))

    @skipUnless(
        os.environ.get("PITCH_VILLA_BINARY"), "Requires the native Villa bridge"
    )
    def test_dense_native_readback(self):
        dst = self.root / "out"
        info = ne.export(dst, *example())
        folder = dst / info["dense_grid"]
        xyz = load_grid(folder)[0]
        valid = tifffile.imread(dst / "valid.tif").astype(bool)
        rec = native(os.environ["PITCH_VILLA_BINARY"], folder, xyz, valid)
        self.assertEqual(rec["valid_vertices"], info["valid_pixels"])
        self.assertEqual(rec["holes"], 5)
        self.assertGreater(rec["additional_integer_gaps"], 0)


class PublishedTests(TestCase):
    def fixture(self):
        from hashlib import sha256
        from itertools import product

        from nine_export import ng

        self.enterContext(
            patch("requests.Session.request", side_effect=AssertionError("No network"))
        )
        self.enterContext(patch.object(ng, "SHAPE", (65, 70)))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "fields").mkdir()
        reg = {
            "target_shape_zyx": [4096, 4096, 4096],
            "points": [
                {
                    "old_xyz": list(q),
                    "new_xyz": [q[0] + 1, q[1] + 2, q[2] + 3],
                    "used_for_fit": True,
                    "split": "train",
                }
                for q in product((100.0, 600.0), repeat=3)
            ],
        }
        reader = ng.checked
        self.enterContext(
            patch.object(
                ng,
                "checked",
                side_effect=lambda p, h: reg if h == ng.REGISTRATION else reader(p, h),
            )
        )
        self.source = [128, 128]
        origin = self.source
        key = ne.name(origin)
        i, j = np.indices(ng.SHAPE, dtype="f4")
        base = np.stack([4 * i + 10, 4 * j + 20, i * 0 + 188.25], axis=-1)
        self.grids = ne.project(base, reg)
        self.frames = render.geometry(self.grids, origin)
        controls = self.root / "controls.npz"
        ne.controls(controls, [{"origin": origin}], self.grids)
        self.enterContext(
            patch.object(ne, "CONTROLS_SHA", sha256(controls.read_bytes()).hexdigest())
        )
        ct = np.broadcast_to(
            np.arange(len(render.ORDER), dtype="u1")[:, None, None, None],
            (len(render.ORDER), 21, 128, 128),
        ).copy()
        ct[render.ORDER.index("raw")] = ct[render.ORDER.index("native")]
        valid = np.ones((len(render.ORDER), 128, 128), bool)
        path = self.root / "fields" / (key + ".npz")
        np.savez_compressed(path, ct=ct, valid=valid)
        self.raw = path.read_bytes()
        self.item = {
            "file": "fields/" + key + ".npz",
            "origin": origin,
            "sha256": sha256(self.raw).hexdigest(),
            "ct": ne.digest(ct),
            "valid": ne.digest(valid),
        }
        ledger = {
            k: {",".join(map(str, t)): "d" * 64 for t in render.chunks(v)}
            for k, v in render.boxes(self.frames).items()
        }
        study = self.root / "study.json"
        study.write_text(
            json.dumps(
                {"order": list(render.ORDER), "fields": [self.item], "inputs": ledger}
            )
        )
        self.enterContext(
            patch.object(ne, "STUDY_SHA", sha256(study.read_bytes()).hexdigest())
        )

    def test_all_methods_recover_global_geometry_and_volume(self):
        self.fixture()
        for key in ne.METHODS:
            report, stack, frame = ne.published(self.source, key, self.root)
            self.assertTrue((stack == render.ORDER.index(key)).all())
            for got, expected in zip(frame, self.frames[key], strict=True):
                np.testing.assert_array_equal(got, expected)
            target = ne.export(self.root / key, report, stack, frame)
            self.assertEqual(target["input"]["field_sha256"], self.item["sha256"])
            self.assertEqual(target["input"]["index"], render.ORDER.index(key))
        with self.assertRaisesRegex(ValueError, "registered"):
            ne.published([256, 256], "guard", self.root)

    def test_corrupt_or_mismatched_source_fails_closed(self):
        self.fixture()
        with self.assertRaisesRegex(ValueError, "field file"):
            ne.published_data(self.item, self.raw + b"broken", self.frames)
        with self.assertRaisesRegex(ValueError, "hash"):
            ne.published_data({**self.item, "valid": "x"}, self.raw, self.frames)
        self.frames["guard"][3][7, 8] = False
        with self.assertRaisesRegex(ValueError, "mask"):
            ne.published_data(self.item, self.raw, self.frames)
        (self.root / "controls.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "control archive"):
            ne.published(self.source, "guard", self.root)


class ArchiveTests(TestCase):
    def test_checked_example_archive_and_corruption(self):
        raw = (ne.ROOT / "example.zip").read_bytes()
        ne.check_example(raw)
        with self.assertRaisesRegex(ValueError, "archive"):
            ne.check_example(raw[:-1])

    def test_published_export_matches_without_ct_cache(self):
        with (
            patch(
                "requests.Session.request",
                side_effect=AssertionError("Network forbidden"),
            ),
            patch.object(ne.ct, "fetch", side_effect=AssertionError("No raw data")),
        ):
            raw = ne.example()
        self.assertEqual(raw, (ne.ROOT / "example.zip").read_bytes())
