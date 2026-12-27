# SPDX-License-Identifier: MIT
"""Offline controls. No scan downloads, optional imports or existing cache required."""

import contextlib
import io
import json
import math
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import range_recovery as rr

import bounded_ct as bc


class Plan(unittest.TestCase):
    def test_all_crop_outcomes_and_prior_blocks(self):
        rows = bc.cases()
        pairs = {
            (rr.key(c["q"]), rr.file_name(s)): c for s in rr.plan() for c in s["cases"]
        }
        self.assertEqual((len(rows), len(pairs)), (23, 29))
        crops, blocks = 0, 0
        for key, row in rows.items():
            self.assertEqual(rr.key(i // 128 for i in row["origin_zyx"]), key)
            self.assertEqual(row["available"], any(s["exact"] for s in row["sources"]))
            self.assertEqual(row["whole"], any(s["whole"] for s in row["sources"]))
            for s in row["sources"]:
                prior = pairs.pop((key, s["range"]))
                self.assertEqual(s["whole"], prior["exact"])
                self.assertEqual(s["exact"], s["candidate_sha256"] == row["sha256"])
                if s["whole"]:
                    self.assertTrue(s["exact"])
                crops += s["exact"]
                blocks += s["whole"]
        self.assertFalse(pairs)
        self.assertEqual((crops, blocks), (17, 9))
        self.assertEqual(sum(r["whole"] for r in rows.values()), 7)
        extra = {k for k, r in rows.items() if r["available"] and not r["whole"]}
        self.assertEqual(
            extra,
            {"13/16/14", "26/16/25", "26/16/26", "27/16/26", "27/17/27", "28/16/24"},
        )
        for k in extra:
            with self.assertRaises(rr.Refused):
                rr.choices(rr.plan(), k)

    def test_refused_before_download(self):
        denied = [k for k, r in bc.cases().items() if not r["available"]]
        self.assertEqual(len(denied), 10)
        with patch.object(rr, "read_range") as get:
            for key in [*denied, "../26/16/26", "26/016/26", "26/16/26/", "", None]:
                with self.assertRaises(rr.Refused):
                    bc.recover(".", key, fetch=True)
            get.assert_not_called()

    def test_real_examples_include_the_original_vertices(self):
        matches = {}
        with patch.object(rr, "read_range") as get:
            for key, row in bc.cases().items():
                if row["available"]:
                    cube = bc.fixture(key)
                    self.assertEqual(cube.sha256, row["sha256"])
                    self.assertEqual(cube.origin_zyx, tuple(row["origin_zyx"]))
                    matches[key] = cube.sample(row["xyz"][::-1])
                    self.assertEqual(matches[key], row["exact_value"])
                else:
                    with self.assertRaises(rr.Refused):
                        bc.fixture(key)
            get.assert_not_called()
        self.assertEqual(len(matches), 13)
        self.assertEqual(matches[bc.EXAMPLE], 66.84953262988711)

    def test_all_63869_neighbor_values_using_integer_weights(self):
        # Integer offsets preserve each vertex's fractional part. Compute the
        # eight exact weights once and defer division until the final sum.
        count = 0
        strides = (64**2, 64, 1)
        for key, row in bc.cases().items():
            if not row["available"]:
                continue
            cube = bc.fixture(key)
            point = row["xyz"][::-1]
            ratios = [
                (p - o).as_integer_ratio()
                for p, o in zip(point, cube.origin_zyx, strict=True)
            ]
            base = [n // d for n, d in ratios]
            self.assertTrue(all(8 <= i <= 54 for i in base))
            weights = [(d - n % d, n % d) for n, d in ratios]
            denominator = math.prod(d for n, d in ratios)
            taps = []
            for bits in product((0, 1), repeat=3):
                offset = sum(i * s for i, s in zip(bits, strides, strict=True))
                weight = math.prod(
                    pair[i] for pair, i in zip(weights, bits, strict=True)
                )
                taps.append((offset, weight))
            for shift in product(range(-8, 9), repeat=3):
                index = sum(
                    (i + d) * s for i, d, s in zip(base, shift, strides, strict=True)
                )
                total = sum(cube.data[index + a] * w for a, w in taps)
                zyx = tuple(p + d for p, d in zip(point, shift, strict=True))
                self.assertEqual(cube.sample(zyx), total / denominator)
                count += 1
        self.assertEqual(count, 63869)

    def test_changed_manifest(self):
        with (
            patch.object(Path, "read_bytes", return_value=b"{}"),
            self.assertRaises(rr.Refused),
        ):
            bc.cases()

    def test_cache_priority_and_error(self):
        with TemporaryDirectory() as d, patch.object(rr, "build_opener") as http:
            cache = Path(d).resolve()
            with self.assertRaisesRegex(rr.Refused, "Missing range"):
                bc.recover(cache)
            with patch.object(rr, "read_range", side_effect=rr.Refused("test")) as get:
                with self.assertRaises(rr.Refused):
                    bc.recover(cache, fetch=True)
                self.assertEqual(get.call_args.args[0]["size"], 8 << 20)
                (cache / "6-4-6-67108864.raw").write_bytes(b"short")
                with self.assertRaises(rr.Refused):
                    bc.recover(cache, fetch=True)
                self.assertEqual(get.call_args.args[0]["size"], 32 << 20)
            with self.assertRaisesRegex(rr.Refused, "wrong size"):
                bc.recover(cache, fetch=True)
            http.assert_not_called()

    def test_eight_octants(self):
        raw = b"".join(
            bytes([4 * (z // 64) + 2 * (y // 64) + x]) * 64
            for z in range(128)
            for y in range(128)
            for x in range(2)
        )
        q = (2, 3, 4)
        for i in range(8):
            start = [
                128 * a + 64 * ((i >> b) & 1) for a, b in zip(q, (2, 1, 0), strict=True)
            ]
            self.assertEqual(bc._crop(raw, q, start), bytes([i]) * bc.N)
        with self.assertRaises(rr.Refused):
            bc._crop(raw, q, [256, 385, 512])
        with self.assertRaises(rr.Refused):
            bc._crop(raw[:-1], q, [256, 384, 512])

    def test_corrupt_or_mutable_bytes(self):
        for data in [bytes(bc.N), bytes(bc.N - 1), bytearray(bc.N)]:
            with self.assertRaises(rr.Refused):
                bc.Cube(bc.EXAMPLE, data)


class SyntheticCube(unittest.TestCase):
    """Use a known asymmetric field in the example's exact octant."""

    @classmethod
    def setUpClass(cls):
        cls.data = bytes(
            (11 * z + 5 * y + 3 * x) % 256
            for z in range(64)
            for y in range(64)
            for x in range(64)
        )

    def setUp(self):
        self.row = bc.cases()[bc.EXAMPLE]
        self.row.update(
            sha256=rr.sha(self.data), xyz=[3395.75, 2114.5, 3329.25], exact_value=37.5
        )
        mock = patch.object(bc, "cases", return_value={bc.EXAMPLE: self.row})
        mock.start()
        self.addCleanup(mock.stop)
        self.c = bc.Cube(bc.EXAMPLE, self.data)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_coordinates_and_last_faces(self):
        self.assertEqual(self.c.origin_zyx, (3328, 2112, 3392))
        self.assertEqual(self.c.local_zyx((3329, 2114, 3395)), (1, 2, 3))
        self.assertEqual(self.c.value((3329, 2114, 3395)), 30)
        self.assertEqual(self.c.sample((3329.25, 2114.5, 3395.75)), 37.5)
        self.assertEqual(self.c.sample((3391, 2175, 3455)), self.data[-1])
        self.assertEqual(
            self.c.sample((3391, 2175, 3454.25)),
            0.75 * self.data[-2] + 0.25 * self.data[-1],
        )
        self.assertEqual(self.c.sample(self.c.origin_zyx), self.data[0])

    def test_no_fill_clamp_wrap_or_rounding_outside(self):
        for axis, origin in enumerate(self.c.origin_zyx):
            for p in [
                math.nextafter(origin, -math.inf),
                math.nextafter(origin + 63, math.inf),
                math.nan,
                math.inf,
                -math.inf,
                True,
                "",
                None,
                -1,
                64,
                10**200,
            ]:
                point = list(self.c.origin_zyx)
                point[axis] = p
                with self.assertRaises(rr.Refused):
                    self.c.sample(point)
        for point in [(3328, 2112), (3328, 2112, 3392, 1), None, (0, 0, 0)]:
            with self.assertRaises(rr.Refused):
                self.c.local_zyx(point)
        with self.assertRaises(rr.Refused):
            self.c.value((3328, 2112, 3392.5))

    def test_lossy_scalar_comparison_cannot_wrap_to_the_next_row(self):
        class RoundedComparison(float):
            # Emulate a half-precision scalar rounding the upper limit to 3456.
            def __le__(self, other):
                return float(self) <= 2 * round(other / 2)

        x = RoundedComparison(3456)
        self.assertLessEqual(x, 3455)
        with self.assertRaises(rr.Refused):
            self.c.sample((3328, 2112, x))

    def test_standalone_and_tampering(self):
        folder = self.root / "cube"
        bc.save(self.c, folder)
        self.assertEqual({p.name for p in folder.iterdir()}, {"cube.u8", "cube.json"})
        self.assertEqual(bc.load(folder), self.c)
        with self.assertRaises(rr.Refused):
            bc.save(self.c, folder)
        meta = folder / "cube.json"
        saved = meta.read_bytes()
        doc = json.loads(saved)
        self.assertEqual(doc["last_zyx_inclusive"], [3391, 2175, 3455])
        doc["origin_zyx"][0] += 1
        meta.write_bytes(bc._encode(doc))
        with self.assertRaises(rr.Refused):
            bc.load(folder)
        meta.write_bytes(saved)
        (folder / "cube.u8").write_bytes(b"\x01" + self.data[1:])
        with self.assertRaises(rr.Refused):
            bc.load(folder)

    def test_no_native_writes_or_traversal(self):
        store = self.root / "masked.zarr"
        store.mkdir()
        for dest in (
            store / "0",
            self.root / ".." / "new",
            self.root / "missing" / "new",
        ):
            with self.assertRaises(rr.Refused):
                bc.save(self.c, dest)
        self.assertFalse(list(store.iterdir()))

    def test_packed_example_and_damaged_copies(self):
        folder = self.root / "bounded/26-16-26"
        archive = self.root / "results/bounded/cube-kit.zip"
        archive.parent.mkdir(parents=True)
        meta = bc._metadata(bc.EXAMPLE, self.row)

        def pack(header, data):
            with ZipFile(archive, "w") as z:
                z.writestr("bounded/26-16-26/cube.json", header)
                z.writestr("bounded/26-16-26/cube.u8", data)

        with patch.object(bc, "ROOT", self.root):
            for header, data in [
                (meta[:-1] + b"!", self.data),
                (meta, self.data[:-1]),
                (meta, bytes(bc.N)),
            ]:
                pack(header, data)
                with self.assertRaises(rr.Refused):
                    bc.fixture()
            pack(meta, self.data)
            self.assertEqual(bc.fixture(), self.c)
            self.assertFalse(folder.exists())
            folder.mkdir(parents=True)
            with self.assertRaises(rr.Refused):
                bc.fixture()

    def test_cli_on_synthetic_range(self):
        slab = next(s for s in rr.plan() if rr.file_name(s) == "13-8-13-0.raw")
        raw = bytearray(slab["size"])
        for i in range(64 * 64):
            a = ((i // 64) * 256 + 64 + i % 64) * 256 + 64
            raw[a : a + 64] = self.data[i * 64 : (i + 1) * 64]
        slab["sha256"] = rr.sha(raw)
        c = next(x for x in slab["cases"] if rr.key(x["q"]) == bc.EXAMPLE)
        c["candidate_sha256"] = rr.sha(rr.extract(slab, raw, c["q"]))
        self.assertNotEqual(c["candidate_sha256"], c["reference_sha256"])
        self.row["sources"] = self.row["sources"][:1]
        cache = self.root / "ranges"
        cache.mkdir()
        (cache / rr.file_name(slab)).write_bytes(raw)
        out = self.root / "26-16-26"
        with (
            patch.object(rr, "plan", return_value=[slab]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            bc.main(["--cache", str(cache), "--out", str(out)])
            bc.main(["--check", str(out)])
            bc.main(["--check-all", str(self.root)])
            self.assertEqual(bc.load(out), self.c)
            self.row["sha256"] = rr.sha(bytes(bc.N))
            with self.assertRaises(rr.Refused):
                bc.recover(cache)

    def test_cli_preflight(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            patch.object(rr, "read_range") as get,
        ):
            for args in [
                ["--check", "example", "--fetch"],
                ["--list", "--fetch"],
                ["--out", "out"],
                ["--fetch", "--cache", str(self.root), "--out", str(self.root)],
                [
                    "--fetch",
                    "--cache",
                    str(self.root / "new" / "cache"),
                    "--out",
                    str(self.root / "new"),
                ],
                ["--fetch", "--cache", str(self.root), "--key", ""],
            ]:
                with self.assertRaises(SystemExit):
                    bc.main(args)
            get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
