# SPDX-License-Identifier: MIT
"""Synthetic witnesses and replay of independently selected fine CT fields."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import contrast_holdout as h


class TestControlCubes(unittest.TestCase):
    def test_local_rounding(self):
        # In native XYZ, 24.5 would ordinarily round to 24. Subtracting
        # the chosen odd crop origin first gives 23.5 -> 24 -> 25.
        xyz = np.full((5, 5, 3), 24.5, np.float32)
        got = h.centers(xyz, np.array([0, 1, 2]), np.array([64] * 3))
        np.testing.assert_array_equal(got, np.tile([24, 25, 24], (25, 1)))
        with self.assertRaises(ValueError):
            h.centers(xyz, np.array([0, 1, 2]), np.array([28] * 3))

    def test_chunk_boundary_needs_all_eight(self):
        # A uniform prefix, even at a nonzero value, is insufficient.
        positions = [[128] * 3] * 25
        data = np.full(h.SHAPE, 31, np.uint8)
        partial = h.greedy(data, positions, limit=7)
        self.assertEqual(partial["status"], "unresolved")
        self.assertEqual(partial["decision"], ["unknown"] * 25)
        self.assertEqual(partial["inspected_zyx"][0], [1, 1, 1])
        full = h.greedy(data, positions)
        self.assertEqual(full["inspected_zyx"][-1], [0, 0, 0])
        self.assertEqual(full["decision"], ["flat"] * 25)
        data[:, 0, 0, 0] = 30
        self.assertEqual(h.greedy(data, positions)["status"], "variation throughout")
        data[:, -1, -1, -1] = 32
        self.assertEqual(h.greedy(data, positions)["inspected_zyx"], [[1, 1, 1]])

    def test_priority_tie_and_center_miss(self):
        positions = [[10, 10, 10]] * 12 + [[10, 10, 266]] * 12 + [[10, 10, 128]]
        data = np.zeros(h.SHAPE, np.uint8)
        data[12:, 0, 0, 0] = 1
        row = {
            "segment": "s",
            "center_rc": [4, 4],
            "rounded_zyx": positions,
            "full_chunks": 5,
            "support_chunks": 3,
        }
        got = h.score(row, data)
        self.assertTrue(got["greedy_correct"])
        self.assertFalse(got["center_correct"])
        self.assertEqual(got["constant_zero"], 12)
        self.assertEqual(got["greedy"]["inspected_zyx"], [[0, 0, 0]])
        self.assertEqual(got["greedy"]["decision"][12], "unknown")
        self.assertEqual(got["chunks"]["full_if_center_passes"], 5)
        self.assertEqual(got["chunks"]["full_if_greedy_passes"], 1)
        # Equal completions, intersections and voxels. Lexical ZYX wins.
        positions[-1] = [128, 128, 128]
        positions[:12] = [[10, 10, 522]] * 12
        other = h.greedy(data, positions, limit=1)
        self.assertEqual(other["inspected_zyx"], [[0, 0, 2]])
        self.assertEqual(other["status"], "unresolved")

    def test_reject(self):
        a = np.zeros(h.SHAPE, np.uint8)
        p = [[128] * 3] * 25
        self.assertEqual(h.greedy(a, p, limit=0)["inspected_zyx"], [])
        for args in [
            (a[:24], p),
            (a.astype(float), p),
            (a, [[1] * 3] * 25),
            (a, p[1:]),
            (a, np.array(p).astype(float)),
        ]:
            with self.assertRaises(ValueError):
                h.greedy(*args)
        for cap in [1.5, True, -1]:
            with self.assertRaises(ValueError):
                h.greedy(a, p, limit=cap)

    def test_canonical_archive(self):
        plan = {"rows": [{"segment": "a"}]}
        arrays = {"a": np.zeros(h.SHAPE, np.uint8)}
        blob = h.archive(plan, arrays)
        np.testing.assert_array_equal(h.unpack(plan, blob)["a"], arrays["a"])
        with self.assertRaises(ValueError):
            h.unpack(plan, blob + b"footer")
        with self.assertRaises(ValueError):
            h.unpack({**plan, "seed": "changed"}, blob)


class TestLockedGeometry(unittest.TestCase):
    def test_history_matches_published_pins(self):
        import contrast_probe

        released = contrast_probe.known_pins()
        self.assertEqual(
            h.sha(h.pack(released).rstrip()),
            h.load("lock.json")["inputs"]["history_object_map_including_header"],
        )
        old = {h.raw._key(c) for c in h.load("history.json")["chunks_zyx"]}
        self.assertEqual(old | {h.raw.HEADER}, set(released))

    def test_saved_decisions(self):
        got = h.verify()
        self.assertEqual((got["fields"], got["controls"]), (8, 200))
        self.assertEqual(got["greedy_wrong_or_unresolved"], 0)
        self.assertEqual(got["greedy_control_errors"], 0)

    def test_missing_cache_does_not_fetch(self):
        with (
            TemporaryDirectory() as empty,
            patch(
                "requests.Session.get",
                side_effect=AssertionError("Unexpected network call"),
            ),
        ):
            with self.assertRaises(FileNotFoundError):
                h.verify(cache=empty)
            with self.assertRaises(ValueError):
                h.verify(cache=empty, fetch=True, max_mib=1)
            with self.assertRaises(ValueError):
                h.verify(cache=empty, fetch=True, max_mib=321)

    def test_separation(self):
        plan = h.make_plan(h.load("history.json"))
        self.assertEqual((plan["support_chunks"], plan["full_chunks"]), (125, 376))
        for row in plan["rows"]:
            for key in (
                "distance_prior",
                "distance_reserved",
                "distance_previous_selection",
            ):
                if row[key] is not None:
                    self.assertGreaterEqual(row[key], 2)
            self.assertEqual(
                sorted(map(list, h.support(row["rounded_zyx"]))), row["chunks_zyx"]
            )


def witness_bound():
    """Post hoc certificate. No calls to the planner or greedy implementation."""
    plan = h.load("plan.json")
    report = h.load("report.json")
    data = h.unpack(plan, (h.ROOT / "cubes.zip").read_bytes())
    dims = tuple((n + 127) // 128 for n in h.raw.SHAPE)
    offsets = np.indices((13, 13, 13)).reshape(3, -1).T - 6
    covered = set()
    inspected = set()
    records = []
    for row, result in zip(plan["rows"], report["rows"], strict=True):
        segment = row["segment"]
        h.require(
            segment == result["segment"] and row["center_rc"] == result["center_rc"],
            "Site mismatch",
        )
        blocks = np.asarray(result["greedy"]["inspected_zyx"])
        chosen = np.ravel_multi_index(blocks.T, dims)
        h.require(
            len(set(chosen)) == len(chosen) and inspected.isdisjoint(chosen),
            "Reused chunk",
        )
        inspected.update(chosen)
        needed = []
        for slot, point in enumerate(row["rounded_zyx"]):
            # Map all 2,197 voxels directly by native integer division.
            linear = np.ravel_multi_index(((point + offsets) // 128).T, dims)
            needed.append(set(linear))
            observed = data[segment][slot].reshape(-1)[np.isin(linear, chosen)]
            h.require(
                observed.size >= 2 and observed.min() < observed.max(),
                "No variation witness",
            )
            h.require(
                [int(observed.min()), int(observed.max())]
                == result["greedy"]["observed_range"][slot],
                "Observed range mismatch",
            )
        # A disjoint packing gives a lower bound even if it is not maximal.
        pack = []
        for slot in sorted(range(25), key=lambda j: len(needed[j])):
            if covered.isdisjoint(needed[slot]):
                pack.append(slot)
                covered.update(needed[slot])
        records.append(
            {
                "segment": segment,
                "center_rc": row["center_rc"],
                "slots": pack,
                "lower_bound": len(pack),
                "witnessed_upper_bound": len(chosen),
            }
        )
    return {
        "analysis": "Post hoc. Eight selected all-varying fields only, cold whole native chunks and two observed unequal bytes required per cube.",
        "construction": "In mesh order, sort by increasing number of intersecting chunks, then row-major slot (0..24). Retain a slot only if its complete chunk set is disjoint from every retained set.",
        "lower_bound": sum(len(r["slots"]) for r in records),
        "witnessed_upper_bound": len(inspected),
        "rows": records,
        "report_sha256": h.sha((h.ROOT / "report.json").read_bytes()),
    }


class TestExploratoryBound(unittest.TestCase):
    def test_disjoint_witnesses(self):
        certificate = witness_bound()
        self.assertEqual(certificate, h.load("bound.json"))
        self.assertEqual(certificate["lower_bound"], 93)
        self.assertEqual(certificate["witnessed_upper_bound"], 93)
        for row in certificate["rows"]:
            self.assertEqual(row["lower_bound"], row["witnessed_upper_bound"])


if __name__ == "__main__":
    unittest.main()
