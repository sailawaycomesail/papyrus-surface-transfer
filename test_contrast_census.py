# SPDX-License-Identifier: MIT
"""Test motion bounds, native reconstruction and the complete PHerc0343P roster."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import contrast_census as census
import numpy as np
from contrast_census import raw, signature

CENTER = [10, 10, 10]


def single(dx, dy=0, dz=0):
    a = np.full((13, 13, 13), 31, dtype="u1")
    a[6 + dz, 6 + dy, 6 + dx] = 32
    return a


class TestMotion(unittest.TestCase):
    def test_exact_tangency(self):
        # The changed ordinate is five away. At four away its tent has zero weight.
        q = signature(CENTER, CENTER, single(5))
        self.assertFalse(q["flat"])
        self.assertEqual(q["motion"], "fixed")
        self.assertEqual(q["positive_corner_bounds"], [31, 31])

    def test_ball_edge(self):
        q = signature(CENTER, CENTER, single(4))
        self.assertEqual(q["motion"], "variable")
        self.assertEqual(q["integer_bounds"], [31, 32])
        self.assertEqual(q["witnesses"][1]["xyz"], [14, 10, 10])

    def test_fractional_support(self):
        # A corner with positive weight near the edge may itself lie beyond four.
        q = signature(CENTER, [10.5, 10, 10], single(5))
        self.assertEqual(q["positive_corner_bounds"], [31, 32])
        self.assertEqual(q["integer_bounds"], [31, 31])
        self.assertEqual(q["motion"], "undetermined")

    def test_euclidean_and_not_axis_box(self):
        q = signature(CENTER, CENTER, single(4, 4, 4))
        self.assertEqual(q["motion"], "fixed")

    def test_wrong_address(self):
        with self.assertRaises(ValueError):
            signature(CENTER, [10, 11, 10], single(1))

    def test_wrong_type_shape_or_precision(self):
        for cube in (single(1)[:, :, :-1], single(2).astype(float), None):
            with self.assertRaises(ValueError):
                signature(CENTER, CENTER, cube)
        for p in (10, [10, 10, 10.1], [10, 10, np.nan], [10, 10]):
            with self.assertRaises(ValueError):
                signature(CENTER, p, single(0))

    def test_cell_union_and_axis_order(self):
        center = [13, 16, 19]
        for q in (0, 1, 32767, 32768):
            p = [19 + q / 2**16, 15.75, 12.5]
            actual, integer = census.motion_masks(center, p)
            np.testing.assert_array_equal(actual, census.cell_support(center, p))
            zz, yy, xx = np.ogrid[7:20, 10:23, 13:26]
            d2 = (xx - p[0]) ** 2 + (yy - p[1]) ** 2 + (zz - p[2]) ** 2
            np.testing.assert_array_equal(integer, d2 <= 16)
            self.assertTrue(actual[integer].all())
            self.assertFalse(actual[[0, -1]].any())

    def test_tent_at_one_unit_in_last_place(self):
        p = [10 + 1 / 2**16, 10, 10]
        signal = signature(CENTER, p, single(5))
        self.assertEqual(signal["motion"], "undetermined")
        # At a shift of exactly four, the last corner has a small positive weight.
        shift = p[0] + 4 - 14
        value = (1 - shift) * 31 + shift * 32
        self.assertGreater(value, 31)
        self.assertEqual(signal["positive_corner_bounds"], [31, 32])
        self.assertEqual(
            signature(CENTER, [10 - 1 / 2**16, 10, 10], single(5))["motion"], "fixed"
        )


class NativeReader(unittest.TestCase):
    def test_native_bounds(self):
        keys = census._keys([122, 122, 122], [135, 135, 135])
        self.assertEqual(len(keys), 8)
        self.assertIn(raw.PREFIX + "1/1/1", keys)
        self.assertEqual(
            census._keys([0, 0, 0], [128, 128, 128]), {raw.PREFIX + "0/0/0"}
        )
        with self.assertRaises(ValueError):
            census._keys([-1, 0, 0], [10, 10, 10])

    @patch.object(
        raw.Reader, "_download", side_effect=AssertionError("Unexpected download")
    )
    def test_seam_digests_and_missing_chunk(self, unused):
        header = b" " * raw.HEADER_BYTES
        with (
            TemporaryDirectory() as directory,
            patch.object(raw, "HEADER_PIN", census.digest(header)),
        ):
            dest = Path(directory) / raw.PREFIX
            (dest / "0/0").mkdir(parents=True)
            (dest / ".zarray").write_bytes(header)
            meta = {"addresses": [{"zyx": [23, 47, 127]}], "sha256": {}}
            z, y, x = np.ogrid[:128, :128, :128]
            for i in range(2):
                key = f"0/0/{i}"
                block = (3 * z + 5 * y + 7 * (x + 128 * i)).astype("u1")
                meta["sha256"][key] = census.digest(block.tobytes())
                block.tofile(dest / key)
            z, y, x = np.ogrid[17:30, 41:54, 121:134]
            expected = (3 * z + 5 * y + 7 * x).astype("u1")
            np.testing.assert_array_equal(
                census.from_cache(meta, directory)[0], expected
            )
            block[-1, -1, -1] ^= (
                1  # Even outside this crop, the complete block must match.
            )
            block.tofile(dest / "0/0/1")
            with self.assertRaisesRegex(OSError, "SHA-256 mismatch"):
                census.from_cache(meta, directory)
            (dest / "0/0/1").unlink()
            with self.assertRaises(FileNotFoundError):
                census.from_cache(meta, directory)


class Census(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.cubes, cls.result = census.load()

    def test_counts_and_display(self):
        parts = self.result["summary"]["all"]
        self.assertEqual(parts["controls"]["motion"], {"fixed": 19, "variable": 203})
        self.assertEqual(parts["triggers"]["flat"], 4)
        self.assertEqual(parts["newly_complete"]["flat"], 10)
        self.assertEqual(parts["previously_unresolved"]["flat"]["any"], 9)
        f = parts["fields"]["flat"]
        self.assertEqual(
            [f[k] for k in ("any", "center", "slots", "all")], [56, 15, 308, 0]
        )
        self.assertIn(
            "9 of 25 flat", census.field_text(self.result, "20250511003658", 128, 78)
        )
        self.assertIn(
            "0 of 25 flat", census.field_text(self.result, "20250904233748", 21, 70)
        )
        with self.assertRaisesRegex(ValueError, "Outside"):
            census.field_text(self.result, "20250511003658", 0, 0)

    def test_independent_rounding_and_crops(self):
        different = []
        visits = set()
        for f in self.meta["fields"]:
            s, r, c = f["name"]
            lo, shape, _ = census.build.plan(s, [r, c])
            self.assertEqual(list(lo[::-1]), f["origin_zyx"])
            self.assertEqual(list(shape), f["shape_zyx"])
            grid = census.idx.grids(s)["fine"]
            for j, k in enumerate(f["addresses"]):
                rc = (r + j // 5 - 2, c + j % 5 - 2)
                p = grid[rc].tolist()
                native = [round(v - o) + o for v, o in zip(p, lo, strict=True)]
                self.assertEqual(self.meta["addresses"][k]["zyx"], native[::-1])
                if native != list(map(round, p)):
                    different.append((s, rc, p[2], native[2]))
                visits.add((s, rc, k))
        self.assertEqual(len(visits), 223)
        self.assertEqual(different, [("20250511003658", (124, 83), 12466.5, 12467)] * 4)

    def test_selection_ignores_newly_complete_cubes(self):
        changed = self.cubes.copy()
        fresh = np.array([not q["prior_complete"] for q in self.meta["addresses"]])
        self.assertTrue(fresh.any())
        changed[fresh] = 31
        self.assertEqual(
            census.digest(census.encoded(census.roster(changed))), census.ROSTER_PIN
        )

    def test_detect_changes(self):
        changed = self.cubes.copy()
        changed[0, 0, 0, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "Cube bytes"):
            census.analyze(self.meta, changed)
        meta = deepcopy(self.meta)
        meta["fields"][0]["control_ids"][0] += 1
        with self.assertRaisesRegex(ValueError, "Inconsistent input fields"):
            census._link(meta, self.cubes)


if __name__ == "__main__":
    unittest.main()
