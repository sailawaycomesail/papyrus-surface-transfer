"""Offline checks on transfer, selection, frozen sample geometry and replay."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile
from field_test import (
    CLEARANCE,
    MAX_COMPONENT,
    OUT,
    PAIRS,
    PER_SEGMENT,
    prior_centers,
    verify_observations,
)
from mesh import RESULTS, load_grid, read_registration, save_grid
from register import MIN_NCC
from scipy.spatial import cKDTree
from score_field import SAMPLES, all_results, read
from selection import choose
from transfer import mapping, move, pairs, transfer


class Transfers(unittest.TestCase):
    def test_all_pairs(self):
        self.assertEqual(len(pairs()), 13)
        for sample, (old, new) in pairs().items():
            reg, model, f = mapping(sample)
            self.assertEqual((reg["old_id"], reg["new_id"]), (old, new))
            self.assertIn(model, ["affine", "smooth"])
            x = np.array(
                [p["old_xyz"] for p in reg["points"] if p["used_for_fit"]], np.float32
            )
            grid = x[:, None, :]
            y, stats = move(grid, reg, f)
            self.assertEqual(stats["retained"], len(x))
            np.testing.assert_allclose(y[:, 0], f(x), rtol=1e-6)
            af = mapping(sample, force_affine=True)[-1]
            np.testing.assert_allclose(
                af(x), np.c_[x, np.ones(len(x))] @ np.array(reg["matrix"]).T, atol=1e-5
            )

    def test_roundtrip_and_mask(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            source = folder / "source.tifxyz"
            dest = folder / "demo.tifxyz"
            sample = "PHerc0139"
            reg, _, f = mapping(sample)
            p = np.array(reg["points"][0]["old_xyz"], dtype=np.float32)
            x = np.tile(p, (2, 3, 1))
            x[0, 0] = -1
            x[0, 1] = np.nan
            x[0, 2] = 1e6
            save_grid(
                source,
                np.nan_to_num(x, nan=-1),
                {"scale": [0.05, 0.05], "format": "tifxyz", "type": "seg"},
                {"bbox": [p.tolist(), p.tolist()]},
            )
            mask = np.array([[1, 1, 1], [255, 0, 255]], np.uint8)
            tifffile.imwrite(source / "mask.tif", mask)
            self.assertRaises(ValueError, transfer, sample, reg["new_id"], source, dest)
            info = transfer(sample, reg["old_id"], source, dest)
            self.assertEqual((info["retained"], info["outside_source"]), (2, 1))
            out, meta = load_grid(dest)
            self.assertEqual(meta["papyrus_transfer"]["target_volume"], reg["new_id"])
            self.assertTrue((out[0] == -1).all() and (out[1, 1] == -1).all())
            np.testing.assert_allclose(out[1, 0], f(x[1, :1])[0], rtol=1e-6)
            self.assertRaises(ValueError, transfer, sample, reg["old_id"], source, dest)
            self.assertRaises(
                ValueError,
                transfer,
                sample,
                reg["old_id"],
                dest,
                folder / "again.tifxyz",
            )
            tifffile.imwrite(source / "mask.tif", np.ones((3, 2), np.uint8))
            self.assertRaises(
                ValueError,
                transfer,
                sample,
                reg["old_id"],
                source,
                folder / "bad.tifxyz",
            )
            self.assertRaises(ValueError, move, x[:1], reg, f)

    def test_holdout_cannot_change_choice(self):
        for sample in PAIRS:
            reg = read_registration(sample)
            before = choose(reg)
            for p in reg["points"]:
                if not p["used_for_fit"]:
                    p["new_xyz"] = [1e7] * 3
            self.assertEqual(before, choose(reg))
            leak = next(p for p in reg["points"] if p["split"] == "test")
            leak["used_for_fit"] = True
            self.assertRaises(ValueError, choose, reg)

    def test_archives(self):
        counts = Counter()
        for sample in SAMPLES:
            folder = RESULTS / "selected"
            record = json.loads((folder / (sample + ".json")).read_text())
            with ZipFile(folder / record["archive"]) as z:
                self.assertEqual(json.loads(z.read("manifest.json")), record)
                for item in record["grids"]:
                    self.assertEqual(item["opposed_or_collapsed_normals"], 0)
                    for k, h in item["sha256"].items():
                        self.assertEqual(
                            sha256(z.read(item["directory"] + "/" + k)).hexdigest(), h
                        )
                    counts.update({k: item[k] for k in ("retained", "triangles")})
                    counts["grids"] += 1
        self.assertEqual(
            counts, {"grids": 94, "retained": 7496586, "triangles": 14715610}
        )

    def test_separation_and_acceptance(self):
        n = 0
        for sample in SAMPLES:
            meta, rows, x, _ = read(sample)
            n += len(rows)
            self.assertEqual(
                set(Counter(p["segment"] for p in meta["sites"]).values()),
                {PER_SEGMENT},
            )
            centers = (
                prior_centers(sample)
                if sample in PAIRS
                else [p["old_xyz"] for p in mapping(sample)[0]["points"]]
            )
            self.assertGreater(cKDTree(centers).query(x)[0].min(), CLEARANCE)
            self.assertLessEqual(
                np.abs(np.array([p["xyz"] for p in meta["sites"]]) - x).max(),
                MAX_COMPONENT,
            )
            used = set()
            for r in rows:
                z, y, x0 = r["block_zyx"]
                for dz in (-1, 0, 1):
                    code = (z + dz, y, x0)
                    self.assertNotIn(code, used)
                    used.add(code)
                self.assertEqual(
                    r["reliable"], r["peak"] >= MIN_NCC and not r["boundary"]
                )
        self.assertEqual(n, 3760)

    def test_replay_and_scores(self):
        a = json.loads((OUT / "PHerc0139-ct.json").read_text())
        a["observations"] = a["observations"][:1]
        verify_observations(a, a)
        for field in ("reliable", "texture", "peak", "boundary"):
            b = deepcopy(a)
            row = b["observations"][0]
            if field == "texture":
                row[field]["affine"] = -1
            else:
                row[field] = not row[field]
            with self.assertRaises((ValueError, AssertionError)):
                verify_observations(a, b)
        ref = json.loads((OUT / "summary.json").read_text())
        data = all_results()
        for name in ("original_three", "additional_two"):
            for k in ("attempted", "reliable", "texture_paired"):
                self.assertEqual(data[name]["overall"][k], ref[name]["overall"][k])
            for k, v in ref[name]["overall"]["distances"].items():
                for metric, x in v.items():
                    self.assertAlmostEqual(
                        x, data[name]["overall"]["distances"][k][metric], places=5
                    )
