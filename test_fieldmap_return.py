# SPDX-License-Identifier: MIT
"""Deterministic edits of the released XYZ controls. No CT, GUI or network."""

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import field_project
import field_return as field
import fieldmap_geometry as engine
import fieldmap_return as api
import fine_back
import fine_projection as fine
import numpy as np
import tifffile
from field_return import require
from local_source import digest

ROOT = engine.ROOT


def fake(root, g, rc):
    """A deterministic placeholder identity. Never encode a CT value or claim native trial."""
    origin, dims = g.envelope(rc)
    a = g.original["fine"]
    ref = (a[engine.square(g.shape, rc, 2)].astype(float) - origin).astype("<f4")
    require(
        (ref.astype(float) + origin == a[engine.square(g.shape, rc, 2)]).all(),
        "Lossy factory translation",
    )
    tag = api.identifier(g.segment, rc, a)
    marker = digest(("SYNTHETIC_NO_CT_" + tag).encode())
    vid = api.volume(marker, origin)
    root.mkdir()
    pm = fine.write_grid(
        root / "parent.tifxyz",
        a,
        f"{g.segment}-base-on-{fine.FINE}",
        fine.FINE,
        engine.FINE,
    )
    field_project.grid_files(root / "local.tifxyz", ref, engine.FINE, tag)
    spec = {
        "format": "villa-field-1",
        "sample": fine.SAMPLE,
        "segment": g.segment,
        "target": fine.FINE,
        "level": 0,
        "method": "base",
        "voxel_um": 2.215,
        "shape_zyx": dims,
        "origin_xyz": origin,
        "ct_sha256": marker,
        "grid_origin_rc": [v - 2 for v in rc],
        "center_rc": rc,
        "parent_shape_rc": list(g.shape),
        "local_shape_rc": [5, 5],
        "volume": vid,
        "surface": tag,
        "scale": engine.FINE,
        "parent_directory": pm["uuid"] + ".tifxyz",
        "parent_files": field_project.files(root / "parent.tifxyz"),
        "local_files": field_project.files(root / "local.tifxyz"),
        "synthetic_only": True,
        "credit": "Synthetic geometry test. No CT. " + api.NOTICE,
    }
    field.store_doc(root / "field.json", spec)
    return spec, ref, digest((root / "field.json").read_bytes())


def motion(ref, key):
    q = ref.copy()
    if key == "identity":
        return q
    if key == "interior":
        q[2, 2, 2] += 0.125
    elif key == "taper":
        y, x = np.indices((5, 5), dtype=float) - 2
        q = (ref + np.exp(-(y * y + x * x)[:, :, None] / 4) * [0.4, -0.2, 0.3]).astype(
            "<f4"
        )
    else:
        raise ValueError("Unknown synthetic motion")
    return q


class EditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = TemporaryDirectory()
        cls.addClassCleanup(cls.base.cleanup)
        cls.temp = Path(cls.base.name)
        cls.net = patch(
            "socket.socket.connect", side_effect=AssertionError("No network")
        )
        cls.net.start()
        cls.addClassCleanup(cls.net.stop)
        cls.allowed = engine.geometry(ROOT, fine.SEG)
        cls.area = cls.temp / "field"
        _, _, cls.pin = fake(cls.area, cls.allowed, [85, 75])
        cls.spec, cls.parent, cls.pm, cls.ref = field.load_field(cls.area)

    def write(self, tag, moved, **changes):
        q = self.temp / (tag + ".tifxyz")
        meta = fine.write_grid(
            q, moved, self.spec["surface"], self.spec["volume"], self.spec["scale"]
        )
        if changes:
            meta.update(changes)
            (q / "meta.json").unlink()
            field.store_doc(q / "meta.json", meta)
        return q

    def direct(self, q, **kw):
        return api.apply(self.area, q, ROOT, self.pin, "profile", **kw)

    def test_expected_preserved_noop(self):
        v = self.direct(self.write("no-op", self.ref))
        self.assertEqual(v["changed"], 0)
        for k, q in v["frames"].items():
            self.assertEqual(q["xyz_sha256"], q["original_xyz_sha256"])
            self.assertEqual(q["max_stored_motion_voxels"], 0)
            self.assertEqual(q["volume"], engine.VOLUME[k])

    def test_wrong_pin_target_and_format(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            api.read(self.area, ROOT, "0" * 64)
        for k, x in {
            "uuid": "different",
            "name": "other",
            "coordinates": {"volume_uuid": fine.FINE, "scale_factor": 1.0},
            "scale": engine.COARSE,
            "tiff_dimensions": [6, 5],
            "origin": [0, 0, 0],
            "bbox": [[0, 0, 0], [1, 1, 1]],
        }.items():
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.direct(self.write("bad-" + k, self.ref, **{k: x}))

    def test_orientation_tag(self):
        q = self.write("flip", self.ref)
        tifffile.imwrite(
            q / "x.tif",
            self.ref[..., 0].copy(),
            metadata=None,
            extratags=[(274, "H", 1, 3, False)],
        )
        with self.assertRaisesRegex(ValueError, "orientation"):
            self.direct(q)

    def test_disappearing_and_excessive_edits(self):
        x = self.ref.copy()
        x[2, 2, 0] = np.nextafter(x[2, 2, 0], np.float32(np.inf))
        with self.assertRaisesRegex(ValueError, "disappears"):
            self.direct(self.write("tiny", x))
        x = self.ref.copy()
        x[1, 1, 2] += np.float32(4.01)
        with self.assertRaisesRegex(ValueError, "exceeds four"):
            self.direct(self.write("too-far", x))

    def test_wrong_frames(self):
        with self.assertRaisesRegex(ValueError, "Wrong surface export"):
            self.direct(self.write("wrong-name", self.ref, name="wrong"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            api.read(self.area, ROOT, fine_back.FIELD_PIN)
        with self.assertRaisesRegex(ValueError, "Unknown segment"):
            engine.geometry(ROOT, "00000000000000")
        with self.assertRaisesRegex(ValueError, "Unsupported method"):
            engine.project(self.allowed, [85, 75], self.parent, "affine")

    def test_strict_halo_and_guard(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.allowed.validate([0, 0])
        altered = copy.copy(self.allowed.original)
        a = altered["profile"].copy()
        a[81, 71] = -1
        altered["profile"] = a
        with self.assertRaisesRegex(ValueError, "surround"):
            replace(self.allowed, original=altered).validate([85, 75])
        with self.assertRaisesRegex(ValueError, "outer controls"):
            self.direct(self.write("taper", motion(self.ref, "taper")))

    def test_overshoot_fails_outside_patch(self):
        a = self.parent.copy()
        a[82, 75, 0] += 0.25
        with self.assertRaisesRegex(ValueError, "outside the selected"):
            engine.project(self.allowed, [85, 75], a, "profile")
        a = self.parent.copy()
        a[85, 75, :] = -1
        with self.assertRaisesRegex(ValueError, "Changed support"):
            engine.project(self.allowed, [85, 75], a, "profile")

    def test_collapse_and_loss(self):
        a = self.parent.copy()
        a[85, 75] = a[85, 76]
        x = a[81:90, 71:80]
        with self.assertRaisesRegex(ValueError, "Collapsed"):
            field.check_faces(self.parent[81:90, 71:80], x)
        changed = np.zeros(a.shape[:2], bool)
        changed[85, 75] = True
        with self.assertRaisesRegex(ValueError, "Motion lost"):
            engine.check_update(
                self.parent, self.parent.copy(), changed, np.s_[81:90, 71:80], "fine"
            )

    def test_hull_boundary(self):
        # The pre-edit geometry passes. A small outward change can leave the fit hull.
        center = [19, 79]
        g = self.allowed
        hull, _ = engine.coverage()
        a = g.original["fine"]
        p = g.original["historical"][18, 81].astype(float)
        distances = -(hull[:, :3] @ p + hull[:, 3])
        n = hull[np.argmin(distances), :3]
        self.assertTrue(0.16 < distances.min() < 0.17)
        g.validate(center)
        inward, outward = a.copy(), a.copy()
        inward[18, 81] -= n
        outward[18, 81] += n
        for m in engine.METHODS:
            with self.subTest(method=m):
                engine.project(g, center, inward, m)
                with self.assertRaisesRegex(ValueError, "Outside December fit hull"):
                    engine.project(g, center, outward, m)

    def test_all_parents(self):
        self.assertEqual(len(engine.SEGMENTS), 8)
        controls = 0
        for seg in engine.SEGMENTS:
            with self.subTest(segment=seg):
                g = engine.geometry(ROOT, seg)
                src = g.original
                mask = (src["fine"] >= 0).all(-1)
                controls += int(mask.sum())
                self.assertTrue(np.array_equal(mask, (src["historical"] >= 0).all(-1)))
                for key in engine.METHODS:
                    self.assertFalse(((src[key] >= 0).all(-1) & ~mask).any())
        self.assertEqual(controls, 111650)

    def test_recognize_valid_rim(self):
        edit = self.write("include", motion(self.ref, "taper"))
        result = self.direct(edit, include_rim=True)
        self.assertEqual(result["changed"], 25)
        self.assertTrue(result["boundary_moved"])

    def test_hull_coverage(self):
        hull, v = engine.coverage()
        with (
            patch.object(engine, "coverage", return_value=(hull, np.zeros_like(v))),
            self.assertRaisesRegex(ValueError, "listed historical"),
        ):
            self.allowed.validate([85, 75])
        shifted = self.allowed.fine_hull.copy()
        shifted[:, 3] += 1e6
        with self.assertRaisesRegex(ValueError, "fine fit hull"):
            replace(self.allowed, fine_hull=shifted).validate([85, 75])

    def test_no_overwrite_and_metadata(self):
        q = self.write("solo", motion(self.ref, "interior"))
        dest = self.temp / "result"
        v = self.direct(q, output=dest)
        self.assertEqual(v["changed"], 1)
        self.assertFalse(v["boundary_moved"])
        self.assertEqual(len({r["uuid"] for r in v["frames"].values()}), 3)
        with self.assertRaisesRegex(ValueError, "new path"):
            self.direct(q, output=dest)
        with self.assertRaisesRegex(ValueError, "Separate output"):
            self.direct(q, output=q / "overlap")


if __name__ == "__main__":
    unittest.main()
