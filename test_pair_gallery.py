"""Regression tests for the self-contained reader example and catalog selections."""

import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import pair_gallery as g


class Gallery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (g.DATA / "open.html").read_bytes()
        doc = json.loads(cls.html.split(b"const data=", 1)[1].split(b";\n", 1)[0])
        cls.rows = doc["fields"]
        cls.origins = {(r["y"], r["x"]): r for r in cls.rows}
        cls.sets = doc["sets"]

    def test_complete(self):
        self.assertEqual(len(self.rows), 78)
        self.assertEqual(len(self.origins), 78)
        self.assertEqual(sum(r["totals"][0] == 0 for r in self.rows), 32)
        self.assertEqual(
            np.sum([r["totals"] for r in self.rows], axis=0).tolist(),
            [212212, 1101570, 786840, 177666],
        )

    def test_view_counts(self):
        for row in self.rows:
            cover = np.frombuffer(
                base64.b64decode(row["coverage"], validate=True), dtype=np.uint8
            )
            self.assertEqual(cover.size, 4096)
            self.assertLess(int(cover.max()), 125)
            self.assertEqual(
                [int(((cover // d) % 5).sum()) for d in (1, 5, 25)], row["totals"][:3]
            )
            self.assertEqual(len(base64.b64decode(row["image"], validate=True)), 16384)

    def test_two_controls(self):
        self.assertEqual(self.origins[g.EXAMPLE]["totals"], [6842, 16384, 16384, 6842])
        self.assertEqual(self.origins[g.BLANK]["totals"], [0, 16384, 16384, 0])
        self.assertLess(self.origins[g.PARTIAL]["totals"][1], 16384)
        for ori in (g.EXAMPLE, g.BLANK):
            row = self.origins[ori]
            self.assertEqual(
                np.array_equal(g.raster(row, False), g.raster(row, True)),
                ori == g.BLANK,
            )

    def test_exact_build(self):
        self.assertEqual(g.gallery(self.rows), self.html)
        self.assertIn(b"default-src 'none'", self.html)
        self.assertNotIn(b"%%DATA%%", self.html)

    def test_code_paths(self):
        self.assertEqual(len(self.sets), 16)
        self.assertEqual(self.sets, g.catalog_rows())
        self.assertEqual(len({s["sample"] for s in self.sets}), 5)
        self.assertEqual(
            [s["segment"] for s in self.sets if s["flag"]], ["20251223230000"]
        )
        for row in self.sets:
            code = row["code"]
            compile(code, "selector", "exec")
            self.assertIn("catalog.samples.get", code)
            self.assertIn("include_superseded=True", code)
            self.assertIn('volume="' + row["volume"] + '"', code)
            self.assertIn('label_set="20260918"', code)
            self.assertNotIn("-t2.zarr", code)

    def test_escape(self):
        self.assertNotIn(b"</script><script>", g.gallery([{"x": "</script><script>"}]))

    def test_group_counts(self):
        a = np.zeros((128, 128), dtype=np.uint8)
        a[1:3, 1:3] = 255
        packed = g.aggregate(a)
        self.assertEqual(int(packed.sum()), 4)
        self.assertTrue((packed[:2, :2] == 1).all())
        a[0, 0] = 1
        with self.assertRaises(ValueError):
            g.aggregate(a)

    def test_texture(self):
        a = np.full((109, 128, 128), 255, dtype=np.uint8)
        a[46:63] = 50
        a[46:63, 0, 0] = 115
        a[46:63, 1, 1] = 180
        self.assertEqual(g.texture(a)[:2, :2].tolist(), [[128, 0], [0, 255]])

    def test_read_local(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "part").write_bytes(b"data")
            self.assertEqual(g.read_local(p, "part", g.sha(b"data")), b"data")
            with self.assertRaises(ValueError):
                g.read_local(p, "part", g.sha(b"other"))

    def test_refuse_paths(self):
        with tempfile.TemporaryDirectory() as d:
            for key in ["../x", "/absolute", "file:abc", "a\\b"]:
                with self.assertRaises(ValueError):
                    g.read_local(Path(d), key, "x")
