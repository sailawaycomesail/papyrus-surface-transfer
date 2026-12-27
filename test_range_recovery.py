"""Offline tests of the PHerc0343P byte-range reproduction and refusal rules."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import range_points as rp
import range_recovery as rr


class Manifest(unittest.TestCase):
    def test_layout(self):
        rows = rr.plan()
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({rr.file_name(s) for s in rows}), 12)
        self.assertEqual(sum(r["size"] for r in rows), 176160768)
        self.assertEqual(len({rr.key(s["outer"]) for s in rows}), 11)
        for r in rows:
            m = r["m"]
            self.assertIn(m, (2, 4))
            self.assertEqual(r["size"], 128**3 * m**2)
            self.assertEqual(r["end"], r["begin"] + r["size"] - 1)
            self.assertLess(r["end"], (128 * m) ** 3)
            self.assertEqual(r["source"], [c["q"] for c in r["cases"]])
            for c in r["cases"]:
                self.assertEqual([x // m for x in c["q"]], r["outer"])
                self.assertEqual((c["q"][0] % m) * r["size"], r["begin"])

    def test_counts(self):
        rows = [c for r in rr.plan() for c in r["cases"]]
        self.assertEqual(len(rows), 29)
        self.assertEqual(len({rr.key(c["q"]) for c in rows}), 23)
        self.assertEqual(sum(c["exact"] for c in rows), 9)
        self.assertEqual(len({rr.key(c["q"]) for c in rows if c["exact"]}), 7)
        self.assertEqual(sum(c["different"] for c in rows), 19056608)
        self.assertEqual(sum(c["both_nonzero_different"] for c in rows), 0)
        for c in rows:
            self.assertEqual(c["exact"], c["reference_sha256"] == c["candidate_sha256"])
            self.assertEqual(c["exact"], c["different"] == 0)
            self.assertEqual(
                c["different"], c["reference_only_zeros"] + c["candidate_only_zeros"]
            )
            self.assertFalse(c["first_bytes_equal"] or c["adjacent_x_equal"])

    def test_native_digests_agree_across_sources(self):
        refs = {}
        for r in rr.plan():
            for c in r["cases"]:
                k = rr.key(c["q"])
                self.assertEqual(
                    refs.setdefault(k, c["reference_sha256"]), c["reference_sha256"]
                )

    def test_refuse_each_unmatched_source(self):
        rows = rr.plan()
        refused = 0
        for s in rows:
            for c in s["cases"]:
                if not c["exact"]:
                    with self.assertRaises(rr.Refused):
                        rr.choices(rows, rr.key(c["q"]), 128 * s["m"])
                    refused += 1
        self.assertEqual(refused, 20)

    def test_unknown(self):
        for k in ["13/8/13", "26/17/27", "26/17/26/..", "26/017/26", "../0/26/17/26"]:
            with self.assertRaises(rr.Refused):
                rr.choices(rr.plan(), k)

    def test_changed_plan(self):
        with (
            patch.object(Path, "read_bytes", return_value=b"{}"),
            self.assertRaises(rr.Refused),
        ):
            rr.plan()

    def test_list_only(self):
        stream = io.StringIO()
        with (
            patch.object(rr, "build_opener", side_effect=AssertionError),
            contextlib.redirect_stdout(stream),
        ):
            rr.main(["--list"])
        self.assertEqual(len(stream.getvalue().splitlines()), 7)
        self.assertIn("26/17/26 from 13/8/13", stream.getvalue())

    def test_example(self):
        a, b = rr.choices(rr.plan(), rr.EXAMPLE)
        self.assertEqual([s["size"] for s, c in [a, b]], [2**23, 2**25])
        self.assertEqual(rr.file_name(a[0]), "13-8-13-0.raw")
        self.assertEqual(rr.choices(rr.plan(), rr.EXAMPLE, 512), [b])


class Files(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.slab = rr.plan()[0]
        self.slab.update(size=4, begin=8, end=11, sha256=rr.sha(b"okay"))
        self.file = self.dir / rr.file_name(self.slab)

    def test_cache(self):
        self.file.write_bytes(b"okay")
        with patch.object(rr, "build_opener", side_effect=AssertionError):
            self.assertEqual(rr.read_range(self.slab, self.dir, True), b"okay")
            self.file.write_bytes(b"FAIL")
            with self.assertRaises(rr.Refused):
                rr.read_range(self.slab, self.dir, True)
            self.assertEqual(self.file.read_bytes(), b"FAIL")

    def test_offline_default(self):
        with (
            patch.object(rr, "build_opener", side_effect=AssertionError),
            self.assertRaises(rr.Refused),
        ):
            rr.read_range(self.slab, self.dir)
        self.assertFalse(self.file.exists())

    def test_missing_or_wrong_length(self):
        for data in [b"", b"OK", b"okay!"]:
            self.file.write_bytes(data)
            with self.assertRaises(rr.Refused):
                rr.local(self.file, 4, rr.sha(b"okay"))

    def test_symlinks(self):
        other = self.dir / "original"
        other.write_bytes(b"okay")
        self.file.symlink_to(other)
        with self.assertRaises(rr.Refused):
            rr.read_range(self.slab, self.dir)
        with self.assertRaises(rr.Refused):
            rr.deposit(self.file, b"FAIL")
        self.assertEqual(other.read_bytes(), b"okay")

    def test_exclusive_output(self):
        rr.deposit(self.file, b"first")
        with self.assertRaises(FileExistsError):
            rr.deposit(self.file, b"second")
        self.assertEqual(self.file.read_bytes(), b"first")
        self.assertEqual(list(self.dir.iterdir()), [self.file])

    def test_refuse_existing_destination(self):
        with (
            patch.object(rr, "verified_block", side_effect=AssertionError),
            self.assertRaises(rr.Refused),
        ):
            rr.restore(self.dir, rr.EXAMPLE, self.dir)
        new = self.dir / "new"
        with self.assertRaises(rr.Refused):
            rr.restore(new / "cache", rr.EXAMPLE, new)
        self.assertFalse(new.exists())

    def test_verify_before_output(self):
        target = self.dir / "new"
        with (
            patch.object(rr, "read_range", return_value=bytes(2**23)),
            self.assertRaises(rr.Refused),
        ):
            rr.restore(self.dir, rr.EXAMPLE, target)
        self.assertFalse(target.exists())

    def test_write_exactly_one(self):
        target = self.dir / "new"
        with patch.object(rr, "verified_block", return_value=b"verified"):
            rr.restore(self.dir, rr.EXAMPLE, target)
        expected = target / rr.PREFIX / rr.EXAMPLE
        self.assertEqual(expected.read_bytes(), b"verified")
        self.assertEqual([p for p in target.rglob("*") if p.is_file()], [expected])

    def response(
        self,
        body=b"okay",
        status=206,
        span="bytes 8-11/16777216",
        target=None,
        encoding="identity",
    ):
        res = io.BytesIO(body)
        res.status = status
        res.geturl = lambda: target or rr.BASE + rr.key(self.slab["outer"])
        res.headers = {"Content-Range": span, "Content-Encoding": encoding}
        return res

    def test_bounded_get(self):
        with patch.object(rr, "build_opener") as op:
            op.return_value.open.return_value = self.response()
            self.assertEqual(rr.read_range(self.slab, self.dir, True), b"okay")
            request = op.return_value.open.call_args.args[0]
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(request.get_header("Range"), "bytes=8-11")
            self.assertEqual(request.get_header("Accept-encoding"), "identity")
        self.assertEqual(self.file.read_bytes(), b"okay")

    def test_unsafe_responses(self):
        for r in [
            self.response(status=200),
            self.response(body=b"short"),
            self.response(body=b"x"),
            self.response(body=b"oops"),
            self.response(target="https://example.invalid/"),
            self.response(span="bytes 8-11/2097152"),
            self.response(span="bytes 7-10/16777216"),
            self.response(encoding="gzip"),
        ]:
            with patch.object(rr, "build_opener") as op:
                op.return_value.open.return_value = r
                with self.assertRaises(rr.Refused):
                    rr.read_range(self.slab, self.dir, True)
            self.assertFalse(self.file.exists())

    def test_redirects(self):
        with self.assertRaises(rr.Refused):
            rr.NoRedirect().redirect_request(None, None, 301, None, None, None)

    def test_cli_rejects_invalid_modes(self):
        for args in (
            ["--all", "--out", "dir"],
            ["--list", "--fetch"],
            ["--key", "26/17/26"],
            ["--all", "--edge", "256"],
            ["--plate", "png", "--cache", "demo"],
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as got,
            ):
                rr.main(args)
            self.assertEqual(got.exception.code, 2)


class Geometry(unittest.TestCase):
    def test_extract_opposite_corner(self):
        # A real 8 MiB layout with four distinguishable subblocks and varying Z.
        raw = b"".join(
            (bytes([k]) * 128 + bytes([255 - k]) * 128) * 128
            + (bytes([k + 1]) * 128 + bytes([254 - k]) * 128) * 128
            for k in range(128)
        )
        s = {"outer": [3, 2, 1], "begin": 2**23, "m": 2}
        out = rr.extract(s, raw, [7, 5, 3])
        self.assertEqual(out, b"".join(bytes([254 - k]) * 128**2 for k in range(128)))
        for q in [[6, 5, 3], [8, 5, 3], [7, 3, 3], [7, 5, 4]]:
            with self.assertRaises(rr.Refused):
                rr.extract(s, raw, q)
        with self.assertRaises(rr.Refused):
            rr.extract(s, raw[:-1], [7, 5, 3])

    def test_plan_summary(self):
        d = json.loads(rr.MANIFEST.read_bytes())
        self.assertEqual(d["origin"], rr.BASE)
        for m in (2, 4):
            cases = [c for s in rr.plan() if s["m"] == m for c in s["cases"]]
            summary = d["summary"][str(m)]
            self.assertEqual(summary["n"], len(cases))
            for name in summary.keys() - {"n"}:
                self.assertEqual(sum(row[name] for row in cases), summary[name])


class SurfaceControls(unittest.TestCase):
    def test_original_roster(self):
        items = rp.controls()
        self.assertEqual(len(items), 23)
        good = [p for p in items.values() if p["verified_replacement"]]
        self.assertEqual(len(good), 7)
        self.assertEqual(len({p["segment"] for p in good}), 5)
        self.assertEqual(items[rr.EXAMPLE]["rc"], [132, 99])
        self.assertAlmostEqual(items[rr.EXAMPLE]["exact_value"], 94.1656, places=4)

    def test_coordinate_order(self):
        b = bytearray(rr.N)
        b[(10 * 128 + 20) * 128 + 30] = 128
        p = {"key": "2/3/4", "xyz": [542.25, 404.5, 266.75]}
        self.assertEqual(rp.scalar(b, p), 12)

    def test_eight_corners(self):
        pos = [80.5, 40.5, 20.5]
        b = bytearray(rr.N)
        for i in range(8):
            b[((20 + i // 4) * 128 + 40 + i // 2 % 2) * 128 + 80 + i % 2] = i
        self.assertEqual(rp.scalar(b, {"key": "0/0/0", "xyz": pos}), 3.5)

    def test_insufficient_context(self):
        for x in [7.75, 119, 127.5, 128, 256]:
            with self.assertRaises(rr.Refused):
                rp.scalar(bytes(rr.N), {"key": "0/0/0", "xyz": [x, 12, 16]})

    def test_corrupted_point_index(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "vertices.json"
            p.write_bytes(rp.POINTS.read_bytes() + b" ")
            with patch.object(rp, "POINTS", p), self.assertRaises(rr.Refused):
                rp.controls()

    def test_full_hash_before_reader(self):
        with (
            patch.object(rr, "verified_block", return_value=bytes(rr.N)),
            patch.object(rp, "villa") as native,
            self.assertRaises(rr.Refused),
        ):
            rp.replay(".", use_villa=True)
        native.assert_not_called()
