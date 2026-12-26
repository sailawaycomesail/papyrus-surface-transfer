# SPDX-License-Identifier: MIT
"""Reproducibility and boundary checks for the geometry-only field map."""

import io
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fieldmap_geometry as geom
import fieldmap_index as m
import fine_back
import numpy as np
import shift_return
from fine_reader import prepare
from scipy.spatial import ConvexHull, Delaunay


def invalid_cells(grid, original):
    """Independent four-corner winding check on tiny test fixtures."""

    def winding(g):
        p = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], axis=2).astype(
            float
        )
        return np.cross(np.roll(p, -1, axis=2) - p, np.roll(p, 1, axis=2) - p)

    n = winding(grid)
    ref = winding(original)
    return (
        (np.linalg.norm(n, axis=-1) <= 0.01).any(axis=-1)
        | (np.sum(n * ref, axis=-1) <= 0).any(axis=-1)
        | ((n @ n.swapaxes(-2, -1)) <= 0).any(axis=(2, 3))
    )


def flat(dx=10, dy=10, dz=0, x0=1000):
    row, col = np.indices((15, 17))
    g = np.stack([x0 + col * dx, 1000 + row * dy, 1000 + row * dz], -1).astype("<f4")
    return {k: g.copy() for k in m.ROLES}


def identity(h=5000):
    anchors = np.array(list(product([0, h], repeat=3)))
    t = {
        "transformation_matrix": np.eye(3, 4),
        "deformation": {
            "centre": [0, 0, 0],
            "scale": 1.0,
            "control_points": anchors,
            "weights": np.zeros((8, 3)),
            "affine": np.zeros((4, 3)),
        },
    }
    return Delaunay(anchors), t


class Static(unittest.TestCase):
    def test_lattice_and_box_phase(self):
        g = flat()
        flags, low, shape, _ = m.classify(g, *identity())
        self.assertEqual(int((flags == 0).sum()), 7 * 9)
        np.testing.assert_array_equal(flags[:4], 1)
        np.testing.assert_array_equal(flags[:, 13:], 1)
        self.assertEqual(low[7, 8].tolist(), [969, 1023, 1033])
        self.assertEqual(shape[7, 8].tolist(), [64, 96, 96])
        self.assertEqual(low[1, 2].tolist(), [-1, -1, -1])
        self.assertFalse(shape[1, 2].any())
        self.assertEqual(int(flags[2, 2]), 1)
        self.assertTrue(shape[2, 2].all())

    def test_distinct_missing_gates(self):
        g = flat()
        for z in g.values():
            z[3, 4] = -1
        flags, low, dims, _ = m.classify(g, *identity())
        self.assertEqual(int(flags[7, 8]), 2 | 4 | 8 | 16)
        self.assertEqual(int(flags[8, 8]), 0)
        self.assertTrue((low[5, 6] == -1).all())
        self.assertTrue((dims[5, 6] == 0).all())
        self.assertTrue((low[7, 8] >= 0).all())
        g = flat()
        g["axial"][4, 4] = -1
        flags, *_ = m.classify(g, *identity())
        self.assertEqual(int(flags[7, 8]), 4)

    def test_bad_faces(self):
        for key, bit in (
            ("historical", 128),
            ("axial", 256),
            ("profile", 512),
            ("fine", 1024),
        ):
            with self.subTest(role=key):
                g = flat()
                g[key][7, 8] = g[key][7, 9]
                flags, *_ = m.classify(g, *identity())
                self.assertTrue(flags[7, 8] & bit)
                oracle = invalid_cells(g[key], g["historical"])
                np.testing.assert_array_equal(
                    oracle, m.bad_cells(g["historical"], g[key])
                )

    def test_hull_and_t2_agreement(self):
        g = flat()
        g["fine"][3, 4, 2] += 0.125
        flags, _, _, rec = m.classify(g, *identity())
        self.assertEqual(int(flags[7, 8]), 32)
        self.assertEqual(rec["mismatched_controls"], 1)
        flags, *_ = m.classify(flat(), *identity(1119))
        self.assertTrue(flags[7, 8] & 64)
        self.assertEqual(int(flags[7, 7]), 0)

    def test_capacity_and_outside(self):
        for g, rc, bit in (
            (flat(dx=100, dy=100, dz=100), (7, 8), 4096),
            (flat(dx=160), (7, 8), 8192),
            (flat(x0=0), (7, 4), 2048),
        ):
            with self.subTest(bit=bit):
                flags, *_ = m.classify(g, *identity())
                self.assertEqual(int(flags[rc]), bit)

    def test_malformed_holes(self):
        g = flat()["fine"]
        for x in ([-1, 0, -1], [1, np.nan, 1], [1, np.inf, 1]):
            g[0, 0] = x
            with self.assertRaises(ValueError):
                m.valid(g)

    def test_advisories_are_composable(self):
        old = flat()["historical"]
        shape = np.full(old.shape, 400, dtype="<i4")
        self.assertLess(400**3, m.SIZE_LIMIT)
        self.assertGreater(448**3, m.SIZE_LIMIT)
        low = np.full_like(shape, 127)
        eligible = np.zeros(old.shape[:2], bool)
        eligible[7, 8:10] = True
        # Five columns around (7,8) touch x=1060, exactly one voxel from this plane.
        hull = ConvexHull(np.array(list(product([1059, 3000], [0, 3000], [0, 3000]))))
        chunks, warning = m.cautions(old, low, shape, eligible, hull)
        self.assertEqual(int(chunks[7, 8]), 5**3)
        self.assertEqual(int(warning[7, 8]), 3)
        self.assertEqual(int(warning[7, 9]), 2)
        self.assertFalse(chunks[~eligible].any())
        self.assertFalse(warning[~eligible].any())


def compare_all():
    """Optional slower cross-check against per-address envelopes and source plans."""
    a = m.load()
    totals = {"eligible": 0, "refused": 0}
    for s in m.SEGMENTS:
        g = geom.geometry(m.ROOT, s)
        flags = a["flags_" + s]
        for rc in np.ndindex(flags.shape):
            try:
                origin, dims = g.envelope(list(rc))
            except ValueError:
                if flags[rc] == 0:
                    raise
                totals["refused"] += 1
                continue
            low = origin[::-1]
            stop = [x + y for x, y in zip(low, dims)]
            chunks = prepare([(low, stop)])["chunk_count"]
            if (
                flags[rc] != 0
                or low != a["lower_zyx_" + s][rc].tolist()
                or dims != a["shape_zyx_" + s][rc].tolist()
                or chunks != a["chunks_" + s][rc]
            ):
                raise ValueError(f"Planner differs at {s} {rc}")
            totals["eligible"] += 1
    return totals


class Release(unittest.TestCase):
    def test_hull_warning_radius(self):
        inv, b = fine_back.linear_part(m.transform())
        slope = max(shift_return.slope_bound(m.SAMPLE, k) for k in ("axial", "profile"))
        self.assertLess(slope, 1)
        # Coordinate magnitudes <8192 imply at most 2^-12 per component on storing
        # float32 historical / December values. Account for both endpoints.
        e = np.sqrt(3) * 2**-12
        solve = 4 * np.linalg.norm(inv, 2) / (1 - b) + 1e-9
        bound = solve + 2 * e + 2 * e / (1 - slope) + 1e-7
        self.assertEqual(np.ceil(bound * 1000) / 1000, m.CLEARANCE)

    def test_archive_is_logical_not_compressor_specific(self):
        a = np.arange(4, dtype="<i4")
        desc = m.describe({"values": a})
        for encode in (np.savez, np.savez_compressed):
            member = io.BytesIO()
            encode(member, values=a)
            saved = m._decode(member.getvalue(), desc)
            np.testing.assert_array_equal(saved["values"], a)
        # Identical bytes alone cannot authenticate type or shape.
        for altered in (a.reshape(2, 2), a.view("<f4"), a + 1):
            member = io.BytesIO()
            np.savez(member, values=altered)
            with self.assertRaises(ValueError):
                m._decode(member.getvalue(), desc)
        member = io.BytesIO()
        np.savez(member, values=a, extra=a)
        with self.assertRaises(ValueError):
            m._decode(member.getvalue(), desc)

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                m.write(path)
            self.assertEqual(list(path.iterdir()), [])

    def test_all_planning_rows(self):
        saved = m.load()
        metadata = m.metadata()
        self.assertLess((m.ROOT / "index.npz").stat().st_size, 3_000_000)
        self.assertEqual(len(saved), 41)
        self.assertEqual(saved["segments"].tolist(), list(m.SEGMENTS))
        for seg in m.SEGMENTS:
            flags = saved["flags_" + seg]
            low = saved["lower_zyx_" + seg]
            shape = saved["shape_zyx_" + seg]
            chunks = saved["chunks_" + seg]
            warnings = saved["caution_" + seg]
            live = flags == 0
            row = metadata["segments"][seg]
            self.assertEqual(row["eligible"], int(live.sum()))
            self.assertEqual(row["refused"], sum(row["first_reason"].values()))
            for a in (low, shape, chunks, warnings):
                self.assertFalse(a[~live].any())
            self.assertTrue((shape[live] % 16 == 0).all())
            self.assertTrue((shape[live].prod(axis=1) <= 64 * 1024**2).all())
            self.assertTrue(((low + shape)[live] <= m.DIMS).all())
            self.assertTrue((low[live] >= 0).all())
            self.assertTrue((chunks[live] > 0).all())
            self.assertTrue((warnings <= 3).all())
            padded = np.ceil(shape[live] / 64).astype(int).prod(axis=1) * 64**3
            np.testing.assert_array_equal(
                (warnings[live] & 2) != 0, padded > 64 * 1024**2
            )

    def test_picker_matches_individual_field_planning(self):
        saved = m.load()
        for seg in m.SEGMENTS:
            g = geom.geometry(m.ROOT, seg)
            sites = np.argwhere(saved["flags_" + seg] == 0)
            for i in (0, len(sites) // 2, -1):
                r, c = sites[i].tolist()
                with self.subTest(segment=seg, row=r, col=c):
                    origin, shape = g.envelope([r, c])
                    np.testing.assert_array_equal(
                        origin[::-1], saved["lower_zyx_" + seg][r, c]
                    )
                    np.testing.assert_array_equal(
                        shape, saved["shape_zyx_" + seg][r, c]
                    )
                    lo = np.asarray(origin[::-1])
                    plan = prepare([(lo, lo + shape)])
                    self.assertEqual(plan["chunk_count"], saved["chunks_" + seg][r, c])
                    self.assertEqual(
                        plan["bytes_upper"], 241 + 128**3 * plan["chunk_count"]
                    )

    def test_real_boundary_cases(self):
        z = m.load()
        s = "20250902170441"
        self.assertEqual(int(z["caution_" + s][19, 79]), 1)
        self.assertEqual(int(z["flags_" + s][85, 75]), 0)
        self.assertEqual(int(z["chunks_" + s][85, 75]), 36)
        self.assertEqual(z["lower_zyx_" + s][85, 75].tolist(), [9835, 4176, 7829])
        self.assertEqual(z["shape_zyx_" + s][85, 75].tolist(), [384, 240, 336])
        self.assertEqual(int(z["flags_20250904233748"][74, 33]), 4096)

    def test_full_offline_regeneration(self):
        with patch(
            "requests.Session.request", side_effect=AssertionError("Unexpected request")
        ):
            totals = m.verify()
        self.assertEqual(totals["addresses"], 160820)
        self.assertEqual(totals["eligible"], 59682)
        self.assertEqual(totals["mismatched_controls"], 0)
        self.assertEqual(totals["matched_t2"], 111650)
        self.assertEqual(totals["near_hull"], 17)
        self.assertEqual(totals["padded_over_limit"], 1025)
        self.assertEqual(totals["neither_caution"], 58640)


if __name__ == "__main__":
    unittest.main()
