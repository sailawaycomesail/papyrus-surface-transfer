"""Integration checks on the fixed roster, renderers, example bundles and XY traces."""

import json
import tempfile
import unittest
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import tifffile

from inspect_surface import OPEN, get_grid
from pitch_plan import read
from ray_examples import examples
from ray_fields import METHODS, depths, frames, surface
from ray_plan import PRIOR, ROOT, intersects, rect
from ray_render import (
    FREEZE_SHA,
    export,
    footprint,
    geometry,
    render,
    roster,
)
from ray_sections import paths
from ray_study import restore


class Roster(unittest.TestCase):
    def test_protocol(self):
        raw = (ROOT / "freeze.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), FREEZE_SHA)
        files = json.loads(raw)
        self.assertEqual(len(files), 127)
        for name, want in files.items():
            self.assertEqual(
                sha256((ROOT.parents[1] / name).read_bytes()).hexdigest(), want, name
            )

    def test_disjoint_footprints(self):
        plan = read(ROOT / "plan.json")
        fine = plan["fine"]
        old = read(PRIOR / "plan.json")["segments"]
        grids = roster()
        self.assertEqual(len(grids), 94)
        self.assertEqual(sum(len(v["sites"]) for v in grids.values()), 279)
        self.assertEqual(
            [k for k, s in grids.items() if not s["sites"]],
            ["PHerc1447/20250502180708"],
        )
        for name, row in grids.items():
            blocks = []
            key = name.split("/")[1]
            if name.startswith("PHerc0814/") and key in old:
                blocks.extend(v["cells_rc"] for v in old[key]["sites"])
                blocks.append(fine[key]["vertices_rc"])
            for s in row["sites"]:
                box = s["vertices_rc"]
                self.assertEqual(box, rect(s["origin_rc"], np.array(row["step_rc"])))
                self.assertFalse(any(intersects(box, b) for b in blocks))
                blocks.append(box)

    def test_reserved_inputs(self):
        sites = list(read(ROOT / "plan.json")["fine"].values())
        pilot = read(ROOT / "history.json")["pilot_fine_zyx"]
        self.assertEqual((len(sites), len(pilot)), (7, 52))
        for a, b in combinations(sites, 2):
            self.assertFalse(intersects(a["chunks_zyx"], b["chunks_zyx"]))
        self.assertFalse(
            any(intersects(a["chunks_zyx"], [p, p]) for a in sites for p in pilot)
        )
        prior = set(read(PRIOR / "history.json")["layer_keys"])
        prior.update(
            s["layer"]
            for v in read(PRIOR / "plan.json")["segments"].values()
            for s in v["sites"]
        )
        layers = [k for s in sites for k in s["layers"]]
        self.assertEqual(len(layers), 10)
        self.assertEqual(len(set(layers) - prior), 10)


class Render(unittest.TestCase):
    def test_real_crop_seams(self):
        sample, key, origin, *_ = next(examples())
        spec = roster()[sample + "/" + key]
        _, g, _, codes = get_grid(sample, key)
        d = depths(spec["voxel_um"])

        def crop(offset, size):
            start = np.array(origin) + offset
            x = surface(g, codes, start, spec["step_rc"], side=size)
            return dict(frames(x, d))

        base = crop([0, 0], 128)
        self.assertGreater((~base["guard"][3]).sum(), 0)
        self.assertGreater(np.max(np.abs(base["guard"][1] - base["native"][1])), 0)
        for row, col in ((0, 1), (23, 28), (32, 32)):
            subset = crop([row, col], 96)
            for key in METHODS:
                for i, (src, got) in enumerate(
                    zip(base[key], subset[key], strict=True)
                ):
                    want = src[row : row + len(got), col : col + len(got)]
                    if i < 2:
                        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13)
                    else:
                        np.testing.assert_array_equal(got, want)

    def test_chunk_corner_and_volumetric_limit(self):
        p = np.array([[[63.0, 63.0, 63.0], [0.0, 0.0, 0.0]]])
        n = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
        mask = np.array([[True, False]])
        chunks = footprint(p, n, mask, [-1, 0, 1], [128] * 3)
        self.assertEqual(chunks, [list(q) for q in np.ndindex(2, 2, 2)])
        with self.assertRaisesRegex(ValueError, "leaves"):
            footprint(p, n, ~mask, [-1, 0, 1], [128] * 3)
        with self.assertRaisesRegex(ValueError, "No admissible"):
            footprint(p, n, mask & ~mask, [-1, 1], [128] * 3)

    def test_malformed_addresses_before_network(self):
        sample, key, o, *_ = next(examples())
        with patch("ct.fetch", side_effect=AssertionError("Network access")):
            for origin in ((-1, 0), (0, 0), (float(o[0]), o[1]), (10**100, 1)):
                with self.assertRaises(ValueError):
                    render(sample, key, origin, fetch=True)
            with self.assertRaises(ValueError):
                render(sample, key, o, method="unknown", fetch=True)
            with self.assertRaises(ValueError):
                render(sample, key, o, workers=8, fetch=True)

    def test_halo_obstruction(self):
        rr, cc = np.indices((180, 180))
        g = np.stack([cc, rr, rr * 0 + 50], axis=-1)
        codes = np.full((179, 179), OPEN)
        self.assertEqual(surface(g, codes, (20, 20), (1, 1)).shape, (156, 156, 3))
        codes[6, 6] = 0
        with self.assertRaisesRegex(ValueError, "Blocked"):
            surface(g, codes, (20, 20), (1, 1))

    def test_physical_offsets_and_masked_export(self):
        s, k, o, *_ = next(examples())
        meta, p, n, ok, v = geometry(s, k, o)
        self.assertEqual(meta["depth_um"][10], 1.1995)
        np.testing.assert_allclose(
            np.diff(meta["depth_voxels"]) * meta["voxel_um"], 9.596
        )
        self.assertTrue((~v).any())
        stack = np.zeros((21, 128, 128), np.uint8)
        stack[:, v] = np.arange(21)[:, None]
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "crop"
            record = export(out, (meta, stack, p, n, ok, v))
            self.assertEqual(record["valid_pixels"], int(v.sum()))
            for image, target in (("normal", 0), ("xyz", -1)):
                a = tifffile.imread(out / (image + ".tif"))
                self.assertTrue((a[:, ~v] == target).all())
            np.testing.assert_array_equal(
                tifffile.imread(out / "plane10.tif"), stack[10]
            )
            with self.assertRaisesRegex(ValueError, "new output"):
                export(out, None)

    def test_zip(self):
        with ZipFile(ROOT / "examples.zip") as z:
            m = json.loads(z.read("manifest.json"))
            self.assertEqual(len(m["examples"]), 5)
            self.assertEqual(
                sum(x["verified_uint8"] for x in m["examples"].values()), 1698963
            )
            self.assertEqual(set(z.namelist()), set(m["sha256"]) | {"manifest.json"})
            for name, want in m["sha256"].items():
                self.assertEqual(sha256(z.read(name)).hexdigest(), want)

    def test_pixel_phase(self):
        original = np.broadcast_to(np.arange(64, dtype="u1") * 4, (21, 64, 64))
        restored = restore(original)
        self.assertEqual(restored.shape, (21, 256, 256))
        self.assertIs(restore(restored), restored)
        np.testing.assert_array_equal(restored[0, 0, :8], [0, 0, 1, 2, 3, 4, 5, 6])

    def test_axial_cut(self):
        y, x = np.indices((5, 6))
        g = np.stack([x, y, y + 10], axis=-1)
        for z in (12, 12.5):
            segments = np.array(list(paths(g, z)))
            np.testing.assert_allclose(segments[:, :, 1], z - 10)
            self.assertAlmostEqual(np.abs(np.diff(segments[:, :, 0], axis=1)).sum(), 5)
        self.assertEqual(list(paths(g, 17)), [])
