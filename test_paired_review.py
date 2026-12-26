# SPDX-License-Identifier: MIT
"""Independent review checks against the saved grids, crops and known flat region."""

import base64
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import field_return as field
import numpy as np
import paired_review as review
import paired_samples as samples
from local_source import digest


class PairedReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.info = samples.manifest()
        cls.files = samples.members(cls.info)
        samples.unpack(cls.root, cls.files)
        cls.site = cls.info["sites"][1]
        cls.source = cls.root / cls.site["id"]
        cls.edit = cls.source / "push-48.tifxyz"
        cls.expected = cls.site["field_sha256"]

    def test_examples(self):
        self.assertEqual(len(self.info["sites"]), 10)
        self.assertEqual(sum(len(s["edits"]) for s in self.info["sites"]), 12)
        self.assertEqual(len({s["field_sha256"] for s in self.info["sites"]}), 10)
        self.assertEqual(self.site["center"], [21, 70])
        for s in self.info["sites"]:
            cuts = samples.planes(self.files, s)
            self.assertEqual(set(cuts), set(review.ROLES))
            for k, cut in cuts.items():
                self.assertEqual(list(cut.shape), [3, *s["planes"][k]["shape"]])
                self.assertEqual(
                    np.diff(s["planes"][k]["z"]).tolist(),
                    [4, 4] if k == "fine" else [1, 1],
                )
                if k != "fine":
                    self.assertEqual(
                        digest(cut.tobytes()), s["coarse"]["planes"][k]["sha256"]
                    )

    def test_coordinate_system(self):
        cuts, receipt = samples.saved_sections(self.expected)
        self.assertEqual(
            [
                cuts[k][:, cuts[k].shape[1] // 2, cuts[k].shape[2] // 2].tolist()
                for k in review.ROLES
            ],
            [[86, 64, 58], [80, 66, 64], [71, 55, 35]],
        )
        review.verify_sections(receipt, self.site["planes"])
        receipt["planes"]["december"]["origin_zyx"][2] += 1
        with self.assertRaisesRegex(ValueError, "origin"):
            review.verify_sections(receipt, self.site["planes"])
        with self.assertRaisesRegex(ValueError, "cache"):
            samples.saved_sections("0" * 64)

    def test_masked_region(self):
        # The fine scan is entirely nonzero here. Exactly nine controls have no local texture.
        masked = []
        for site in self.info["sites"]:
            for k in ["base"] + ["push-" + str(e["pairs"]) for e in site["edits"]]:
                b = np.frombuffer(
                    self.files[site["id"] + "/" + k + "-cubes.u8"], dtype="u1"
                ).reshape(25, 13, 13, 13)
                ranges = review.support([b, b])[0]
                flat = [i for i, (lo, hi) in enumerate(ranges) if lo == hi]
                if flat:
                    self.assertEqual(flat, [2, 3, 4, 7, 8, 9, 10, 11, 12])
                    self.assertTrue((b[flat] == 31).all())
                    masked.append((site["center"], k))
        self.assertEqual(masked, [([128, 78], "base"), ([128, 78], "push-48")])

    def test_native_axis_order(self):
        z, y, x = np.indices((25, 22, 45))
        block = (x + y * 3 + z * 5).astype("u1")
        ref = np.tile([13.5, 10.5, 12.1], (5, 5, 1))
        sample = review.cubes(block, ref)
        self.assertTrue(np.array_equal(sample[0], block[6:19, 4:17, 8:21]))
        spec = {"shape_zyx": list(block.shape), "origin_xyz": [12, 14, 16]}
        view = review.fine_section(block, spec, ref + spec["origin_xyz"])
        self.assertTrue(np.array_equal(view, block[[8, 12, 16], :21, :29]))
        ref[0, 4, 0] = 5
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            review.cubes(block, ref)

    def test_packages(self):
        q = review.prepare(self.source, self.edit, self.expected, include_rim=True)
        data = q[4]
        self.assertEqual(data["gap"]["above_both"], 2)
        self.assertEqual(data["moved"], 25)
        self.assertLess(data["cycle"], 0.003)
        for method, encoded in data["zip"].items():
            raw = base64.b64decode(encoded, validate=True)
            self.assertEqual(digest(raw), data["sha"][method])
            with ZipFile(io.BytesIO(raw)) as z, TemporaryDirectory() as tmp:
                self.assertEqual(len(z.namelist()), 16)
                self.assertEqual(z.namelist(), sorted(set(z.namelist())))
                self.assertIn(b"CC BY-NC", z.read("READ-ME.txt"))
                for role in review.ROLES:
                    report = json.loads(z.read(role + "/return.json"))
                    slot = report["frames"][role]
                    name = role + "/" + slot["name"] + ".tifxyz"
                    path = Path(tmp) / name
                    path.mkdir(parents=True)
                    for part in field.COMPONENTS:
                        (path / part).write_bytes(z.read(name + "/" + part))
                    grid, meta = field.read_grid(path, q[0]["parent_shape_rc"])
                    self.assertEqual(
                        meta["coordinates"]["volume_uuid"], review.geo.VOLUME[role]
                    )
                    self.assertEqual(
                        digest(grid.tobytes()),
                        self.site["edits"][0]["frames"][method][role],
                    )

    def test_deny_before_acquisition(self):
        out = self.root / "missing"
        with patch("paired_ct.read") as read:
            for args in (
                {"fetch": True},
                {"fetch": True, "cache": self.root / "cache", "max_mib": 33},
                {"max_mib": 5},
                {"cache": self.source / "cache"},
            ):
                with self.assertRaises(ValueError):
                    review.review(self.source, self.edit, self.expected, out, **args)
            with self.assertRaises(ValueError):
                review.review(
                    self.source, self.edit, "0" * 64, out, cache=self.root / "data"
                )
            with self.assertRaisesRegex(ValueError, "include-rim"):
                review.review(
                    self.source, self.edit, self.expected, out, cache=self.root / "data"
                )
            with self.assertRaises(ValueError):
                review.review(
                    self.source,
                    self.edit,
                    self.expected,
                    self.source / "review",
                    include_rim=True,
                )
            read.assert_not_called()
        self.assertFalse(out.exists())

    def test_refuse_tampering(self):
        info = samples.manifest()
        with self.assertRaises(ValueError):
            review.archive({"../escape": b""})
        with self.assertRaises(ValueError):
            review.archive({"/outside": b""})
        info["files"]["README.txt"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            samples.members(info)
        with self.assertRaises(ValueError):
            review.page([{"id": "</script>"}])
        with self.assertRaises(ValueError):
            review.page([{"id": "trial"}, {"id": "trial"}])


if __name__ == "__main__":
    unittest.main()
