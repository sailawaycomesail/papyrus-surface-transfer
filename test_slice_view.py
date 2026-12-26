# SPDX-License-Identifier: MIT
"""Local checks of all published view addresses, projections and score directions."""

import base64
import unittest
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from scipy.spatial import Delaunay

import local_v2

import local_source as source
import slice_render as render
import slice_view as view


class TestSections(unittest.TestCase):
    def test_named_axes_and_common_center(self):
        # Different gradients on X, Y and Z expose transposition or an incorrect cut.
        z, y, x = np.ogrid[:64, :64, :64]
        cube = ((x + 2 * y + 3 * z) % 253).astype(np.uint8)
        b = np.pad(cube, ((64, 64), (0, 0), (0, 0)))
        fit = {m + "_xyz": np.eye(4) for m in render.METHODS}
        idx = np.array([4, 3, 2])
        center = idx[::-1] * 64 + [31, 28, 36]
        a = render.sections(cube, b, idx, center, fit)
        self.assertEqual(a.shape, (4, 3, 33, 33))
        for method in a:
            for cut, expected in zip(
                method,
                [
                    cube[36, 12:45, 15:48],
                    cube[20:53, 28, 15:48],
                    cube[20:53, 12:45, 31],
                ],
                strict=True,
            ):
                np.testing.assert_array_equal(cut, expected)
        fit["axial_xyz"][2, 3] = 0.25
        moved = render.sections(cube, b, idx, center, fit)
        self.assertEqual(
            moved[2, 0, 16, 16],
            round(0.75 * cube[36, 28, 31] + 0.25 * cube[37, 28, 31]),
        )
        fit["affine_xyz"][0, 3] = 16
        with self.assertRaisesRegex(ValueError, "bounds"):
            render.sections(cube, b, idx, center, fit)

    def test_trilinear_corner_support(self):
        cube = np.arange(8, dtype="u1").reshape(2, 2, 2)
        self.assertEqual(
            render.interpolate(cube, np.array([[0.25, 0.5, 0.75]]))[0], 4.25
        )
        for xyz in ([-0.1, 0, 0], [0.5, 1, 0], [1, 0.5, 0.5], [0, 0, np.nan]):
            with self.assertRaisesRegex(ValueError, "bounds"):
                render.interpolate(cube, np.array([xyz]))
        with self.assertRaisesRegex(ValueError, "affine"):
            render.transform(np.eye(3), [0, 0, 0])

    def test_locked_training_regions(self):
        row = {
            "zyx_start": [128, 192, 256],
            "zyx_shape": [256, 128, 256],
            "shard": [0, 0, 0],
        }
        train = {"fit": {"kept_indices": [0]}, "rows": [{"row": {"ijk": [1, 3, 7]}}]}
        self.assertEqual(render.region(row, train)[0], (128, 192, 256))
        for change in (
            {"zyx_start": [0, 768, 832]},
            {"zyx_start": [1, 192, 256]},
            {"shard": [0, 0, 1]},
        ):
            with self.assertRaisesRegex(ValueError, "region"):
                render.region({**row, **change}, train)

    def test_integrity_and_no_fetch(self):
        result = view.run(render.ROOT, verify=True)
        self.assertEqual(result["preview.png"], view.PREVIEW)
        page = (render.ROOT / "compare.html").read_bytes()
        with self.assertRaisesRegex(ValueError, "Unexpected compare"):
            view.embedded("compare", page.replace(b"PHerc0343", b"PHerc0344"))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            view.payload("surfaces", {"data": "</script>"})
        with self.assertRaisesRegex(ValueError, "cache"):
            view.run(render.ROOT, fetch=True, verify=True)


def read(name):
    return view.embedded(name, (render.ROOT / (name + ".html")).read_bytes())


class TestArchive(unittest.TestCase):
    def test_reserved_sites(self):
        held = read("compare")
        tests = source.load("testing")
        missing = []
        for sample, record in held.items():
            self.assertEqual(len(record["rows"]), 64)
            self.assertEqual(
                record["all"], render.performance(tests[sample]["summary"]["overall"])
            )
            for i, (shown, truth) in enumerate(
                zip(record["rows"], tests[sample]["rows"], strict=True)
            ):
                self.assertEqual(shown["id"], i + 1)
                np.testing.assert_array_equal(shown["position"], np.rint(truth["xyz"]))
                self.assertEqual(shown["rc"], truth["match"]["row"]["rc"])
                self.assertEqual(shown["segment"], truth["match"]["row"]["segment"])
                for key, field in (("corr", "correlation"), ("error", "error")):
                    self.assertEqual(
                        shown[key], [truth[field][m] for m in render.METHODS]
                    )
                pixels = np.frombuffer(
                    base64.b64decode(shown["bb"], validate=True), np.uint8
                ).reshape(4, 3, 33, 33)
                self.assertTrue((np.ptp(pixels[:, :, 16, 16], axis=1) == 0).all())
                if shown["state"] != "ok":
                    self.assertFalse(pixels[0].any())
                    self.assertEqual(shown["corr"], [None] * 3)
                    self.assertEqual(shown["error"], [None] * 3)
                    missing.append((sample, i + 1))
        self.assertEqual(missing, [("PHerc0343P", 57)])

    def test_geometry_only_center_order(self):
        """Reconstruct candidate centers independently from source controls and fits."""
        fragment_sizes = local_v2.sizes()
        training = source.load("training")
        for sample, study in render.plan()["samples"].items():
            t = training[sample]
            kept = [t["rows"][i]["old_xyz"] for i in t["fit"]["kept_indices"]]
            hull = Delaunay(np.array(kept))
            for segment, record in study.items():
                grid = source.grid(sample, segment).astype(float)
                good = (grid >= 0).all(-1)
                pts = grid[good]
                ok = hull.find_simplex(pts) >= 0
                if sample == local_v2.SAMPLE:
                    indices = (pts[:, ::-1] // 128).astype(int)
                    ok &= fragment_sizes[tuple(indices.T)] == 128**3
                good[good] = ok
                centers = np.argwhere(
                    minimum_filter(good, size=9, mode="constant", cval=0)
                )
                self.assertEqual(len(centers), record["count"])
                distance = np.sum(
                    (2 * centers - (np.array(good.shape) - 1)) ** 2, axis=1
                )
                order = centers[np.argsort(distance, kind="stable")]
                for rank, (r, c) in enumerate(order, 1):
                    p = grid[r - 4 : r + 5, c - 4 : c + 5]
                    z, a = [
                        render.transform(t["fit"][m + "_xyz"], p)
                        for m in ("axial", "affine")
                    ]
                    span = np.vstack([p, z, a, a.astype("f4")]).reshape(-1, 3)
                    start = ((np.floor(span.min(0)) - 32) // 64 * 64)[::-1].astype(int)
                    end = ((np.ceil(span.max(0)) + 32) // 64 * 64 + 64)[::-1].astype(
                        int
                    )
                    if np.any(start // 1024 != (end - 1) // 1024):
                        continue
                    selected = record["selected"]
                    self.assertEqual(rank, selected["rank"])
                    self.assertEqual([r, c], selected["rc"])
                    self.assertEqual(start.tolist(), selected["zyx_start"])
                    self.assertEqual((end - start).tolist(), selected["zyx_shape"])
                    render.region(selected, t)
                    break
                else:
                    self.fail("No complete center in the training shard")

    def test_crossings_and_grids(self):
        fields = read("surfaces")
        training = source.load("training")
        plan = render.plan()
        count = 0
        self.assertEqual(len(fields), 9)
        for key, field in fields.items():
            s, g = key.split("/")
            row = plan["samples"][s][g]["selected"]
            poses = render.placements(s, g, row, training[s]["fit"])
            np.testing.assert_array_equal(field["controls"], poses)
            origin = np.array(row["zyx_start"])[::-1]
            self.assertEqual(field["zh"], [round(poses[i][4, 4, 2]) for i in (0, 3)])
            for i, grid in enumerate(poses):
                verts = grid - origin
                height = field["zh"][int(i > 0)] - origin[2]
                lines = render.lines(verts, height)
                self.assertEqual(lines, field["lines"][i])
                self.assertEqual(len(lines), field["n_lines"][i])
                render.verify_plane(verts, render.surface(verts, 20), lines, height)
                count += len(lines)
            for png, shape in zip(
                field["flat"] + field["cuts"],
                [[161, 161]] * 5 + [field["shape"]] * 2,
                strict=True,
            ):
                image = Image.open(BytesIO(base64.b64decode(png, validate=True)))
                self.assertEqual(image.mode, "L")
                self.assertEqual(list(np.asarray(image).shape), shape)
        self.assertEqual(count, 802)

    def test_ranking_reversals(self):
        fragment = read("compare")["PHerc0343P"]["all"]
        self.assertEqual(fragment["count"], 63)
        self.assertGreater(fragment["corr"][2], fragment["corr"][1])
        surfaces = read("surfaces")
        frag = {
            k: r["corr"] for k, r in surfaces.items() if k.startswith("PHerc0343P/")
        }
        self.assertEqual(len(frag), 8)
        self.assertTrue(all(scores[2] > scores[3] for scores in frag.values()))
        self.assertEqual(
            [k.split("/")[1] for k, r in frag.items() if r[4] < r[2]],
            ["20250902170435", "20250902170441"],
        )


if __name__ == "__main__":
    unittest.main()
