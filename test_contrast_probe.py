# SPDX-License-Identifier: MIT
"""Synthetic bytes on real public geometry. All HTTP access is mocked."""

import contextlib
import io
import json
import shlex
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import contrast_probe as p
import fine_reader as f

META = json.dumps(
    {
        "shape": list(f.SHAPE),
        "chunks": [128] * 3,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": None,
        "zarr_format": 2,
        "dtype": "|u1",
    },
    indent=2,
).encode()
FIELD = ("20250511003658", [47, 86])  # geometry only, no earlier object pins
KNOWN = ("20250511003658", [128, 78])
FIXED = b"\x1f" * f.CHUNK_BYTES
RAMP = bytes(range(128)) * (f.CHUNK_BYTES // 128)


class Response:
    def __init__(self, data):
        self.status_code = 200
        self.data = data
        self.raw = self
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, amount, *, decode_content):
        if decode_content or amount not in (
            int(self.headers["Content-Length"]),
            int(self.headers["Content-Length"]) + 1,
        ):
            raise AssertionError("Unexpected read")
        return self.data[:amount]


class ProbeTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cache = self.root / "private cache"
        self.calls = []
        self.block = FIXED
        self.assertEqual(p.digest(META), f.HEADER_PIN)
        self.net = self.enterContext(
            patch.object(f.requests.Session, "get", autospec=True, side_effect=self.get)
        )

    def get(self, session, url, **options):
        self.assertFalse(session.trust_env)
        self.assertTrue(url.startswith(f.BASE + f.PREFIX))
        self.assertFalse(options["allow_redirects"])
        self.assertTrue(options["stream"])
        self.assertEqual(options["headers"], {"Accept-Encoding": "identity"})
        key = url.removeprefix(f.BASE)
        self.calls.append(key)
        return Response(META if key == f.HEADER else self.block)

    def test_plan_ties_and_parent(self):
        a = p.plan(FIELD[0], [125, 81])
        b = p.plan(FIELD[0], [125, 82])
        self.assertEqual(a["rounded_zyx"][9], [12466, 6219, 8648])
        self.assertEqual(b["rounded_zyx"][8], [12467, 6219, 8648])
        self.assertEqual(a["parent_xyz_sha256"], b["parent_xyz_sha256"])
        self.assertNotEqual(a["local_xyz_sha256"], b["local_xyz_sha256"])
        self.assertEqual(a["origin_xyz"], [8295, 6118, 12362])
        self.assertEqual(b["origin_xyz"], [8373, 6106, 12353])
        cold = p.plan(*KNOWN, self.cache)
        self.assertEqual(
            (cold["probe"]["missing_bytes"], cold["probe"]["required_mib"]),
            (15 * f.CHUNK_BYTES + 241, 31),
        )
        self.assertEqual(cold["full_build"]["required_mib"], 97)
        self.assertEqual(cold["outside_pins"], [])
        self.assertFalse(self.cache.exists())
        self.net.assert_not_called()

    def test_gate_inputs(self):
        for args in (
            ("no", [47, 86]),
            (FIELD[0], [-1, 0]),
            (FIELD[0], [47.0, 86]),
            (FIELD[0], [True, 86]),
            (FIELD[0], [0, 1]),
            (FIELD[0], [47]),
        ):
            with self.assertRaises(ValueError):
                p.plan(*args)
        for kwargs in (
            {"fetch": True},
            {"fetch": True, "max_mib": False},
            {"fetch": True, "max_mib": 0},
            {"fetch": True, "max_mib": 1.5},
            {"max_mib": 1},
            {"fetch": 1, "max_mib": 3},
            {"complete": 1},
        ):
            with self.assertRaises(ValueError):
                p.run(*FIELD, self.cache, **kwargs)
        with self.assertRaises(ValueError):
            p.run(*FIELD, None, fetch=True, max_mib=2)
        self.net.assert_not_called()

    def test_inventory_and_optional_pins(self):
        self.assertEqual(len(p.known_pins()), 886)
        absent = p.plan(*FIELD)["outside_pins"]
        self.assertEqual(len(absent), 12)
        known = {k: p.digest(FIXED) for k in absent}
        self.assertEqual(p.plan(*FIELD, extra_pins=known)["outside_pins"], [])
        for key in (
            "",
            f.PREFIX + "1/2/3/4",
            f.PREFIX + "1/2/03",
            f.PREFIX + "200/1/1",
            f.PREFIX + "../1/2",
            f.HEADER,
        ):
            with self.assertRaises(ValueError):
                p.known_pins({key: "a" * 64})
        with self.assertRaises(ValueError):
            p.known_pins({absent[0]: "A" * 64})
        with self.assertRaises(OSError):
            p.run(
                *FIELD,
                self.cache,
                fetch=True,
                max_mib=3,
                extra_pins={k: "a" * 64 for k in absent},
            )
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.cache / self.calls[1]).exists())

    def test_observe_partial_and_absent(self):
        parts, _ = p.layout(*FIELD)
        slot, key = next(
            (i, k)
            for i, d in enumerate(parts)
            if len(d) > 1
            for k, s in d.items()
            if s[2].stop - s[2].start > 1
        )
        for data, decision in ((RAMP, "varying"), (FIXED, "unknown")):

            def getter(k, data=data):
                return (data, p.digest(data)) if f._key(key) == k else None

            result = p.probe(*FIELD, getter, complete=True)
            control = result["controls"][slot]
            self.assertEqual(control["coverage"], "partial")
            self.assertEqual(control["decision"], decision)
            self.assertLess(control["observed_voxels"], 2197)
            self.assertEqual(len(result["absent_zyx"]), 11)
            for kind in ("min", "max"):
                z, y, x = control[kind + "_zyx"]
                self.assertEqual(control[kind], x % 128 if data is RAMP else 31)
                self.assertEqual([z // 128, y // 128, x // 128], list(key))
        requests = []
        unseen = p.probe(*FIELD, lambda k: requests.append(k), cap=2)
        self.assertEqual(len(set(requests)), 2)
        self.assertEqual((unseen["stop"], unseen["status"]), ("budget", "unresolved"))
        self.assertEqual(unseen["observed_range"], [None] * 25)
        self.assertEqual(unseen["decision"], ["unknown"] * 25)
        with self.assertRaises(ValueError):
            p.probe(*FIELD, lambda _: (FIXED, "0" * 64))
        with self.assertRaises(ValueError):
            p.probe(*FIELD, lambda _: (FIXED[:-1], p.digest(FIXED[:-1])))

    def test_positive_evidence(self):
        expected = p.digest(RAMP)
        varied = p.probe(*FIELD, lambda _: (RAMP, expected))
        self.assertEqual(varied["decision"], ["varying"] * 25)
        self.assertEqual(varied["status"], "variation throughout")
        self.assertTrue(any(r["coverage"] == "partial" for r in varied["controls"]))
        for i, record in enumerate(varied["controls"]):
            self.assertEqual(record["control_rc"], [45 + i // 5, 84 + i % 5])
            self.assertLess(record["min"], record["max"])
            for kind in ("min", "max"):
                point = record[kind + "_zyx"]
                self.assertEqual(record[kind], point[2] % 128)
                self.assertTrue(
                    all(
                        abs(a - b) <= 6
                        for a, b in zip(point, record["rounded_zyx"], strict=True)
                    )
                )
                self.assertIn([n // 128 for n in point], varied["inspected_zyx"])
        flat = p.probe(*FIELD, lambda _: (FIXED, p.digest(FIXED)), complete=True)
        self.assertEqual(flat["decision"], ["flat"] * 25)
        for r in flat["controls"]:
            self.assertEqual(r["observed_voxels"], 2197)
            self.assertEqual(r["min_zyx"], [i - 6 for i in r["rounded_zyx"]])
            self.assertEqual(r["min_zyx"], r["max_zyx"])

    def test_bound_warm_and_resume(self):
        empty = p.run(*FIELD, self.cache)
        self.assertEqual(empty["stop"], "missing header")
        tiny = p.run(*FIELD, self.cache, fetch=True, max_mib=2)
        self.assertEqual((tiny["stop"], tiny["charged_bytes"]), ("budget", 0))
        self.net.assert_not_called()
        self.assertFalse(self.cache.exists())
        report = p.run(*FIELD, self.cache, complete=True, fetch=True, max_mib=3)
        self.assertEqual(report["stop"], "budget")
        self.assertEqual(report["charged_bytes"], 241 + f.CHUNK_BYTES)
        self.assertEqual(report["charged_keys"], self.calls)
        self.assertEqual(report["full_build"]["missing_bytes"], 11 * f.CHUNK_BYTES)
        self.assertEqual(len(self.calls), 2)
        local = p.run(*FIELD, self.cache)
        self.assertEqual(local["stop"], "constant witness")
        self.assertFalse(local["all_classified"])
        self.assertEqual(local["charged_bytes"], 0)
        self.assertEqual(len(self.calls), 2)
        partial = p.run(*FIELD, self.cache, complete=True)
        self.assertEqual(partial["stop"], "unavailable")
        self.assertEqual(partial["controls"], report["controls"])
        more = p.run(*FIELD, self.cache, fetch=True, max_mib=22, complete=True)
        self.assertEqual(
            (more["status"], more["all_classified"]), ("flat present", True)
        )
        self.assertEqual(more["charged_bytes"], 22 * p.MIB)
        self.assertEqual(len(set(self.calls)), 13)
        self.assertEqual(len(self.calls), 13)
        warm = p.run(*FIELD, self.cache, fetch=True, max_mib=1, complete=True)
        self.assertEqual(warm["charged_bytes"], 0)
        self.assertEqual(warm["sha256"], more["sha256"])
        self.assertEqual(warm["full_build"]["required_mib"], 0)
        self.assertNotIn("--fetch", warm["full_build"]["command"])
        self.assertEqual(len(self.calls), 13)

    def test_handoff_does_not_redownload_or_refuse_flat(self):
        report = p.run(*FIELD, self.cache, fetch=True, max_mib=3)
        self.assertEqual(report["status"], "flat present")
        handoff = report["full_build"]
        args = shlex.split(handoff["command"])
        self.assertIn(f"--cache={self.cache}", args)
        self.assertEqual(args[args.index("--max-mib") + 1], "22")
        new = self.root / "field"
        result = p.build.build(
            *FIELD,
            cache=self.cache,
            output=new,
            fetch=True,
            max_mib=handoff["required_mib"],
        )
        self.assertEqual(len(self.calls), 13)
        self.assertEqual(len(set(self.calls)), 13)
        self.assertTrue(result["verified"] and result["built"])
        self.assertEqual(result["parent_sha256"], report["parent_xyz_sha256"])
        self.assertEqual(result["local_sha256"], report["local_xyz_sha256"])
        self.assertEqual(
            result["charged_bytes"] + report["charged_bytes"],
            report["full_build"]["bytes_cold"],
        )
        self.assertTrue((new / "field.json").is_file())

    def test_interruption_between_pin_and_object(self):
        original = f._insert

        def interrupt(path, data):
            if len(data) == f.CHUNK_BYTES:
                raise OSError("interrupted")
            original(path, data)

        with (
            patch.object(f, "_insert", side_effect=interrupt),
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            p.run(*FIELD, self.cache, fetch=True, max_mib=3)
        path = self.cache / self.calls[-1]
        self.assertFalse(path.exists())
        self.assertEqual(
            path.with_name(path.name + ".sha256").read_text().strip(), p.digest(FIXED)
        )
        self.block = RAMP
        with self.assertRaisesRegex(OSError, "SHA-256"):
            p.run(*FIELD, self.cache, fetch=True, max_mib=2)
        self.assertFalse(path.exists())
        self.block = FIXED
        report = p.run(*FIELD, self.cache, fetch=True, max_mib=2)
        self.assertEqual(report["charged_bytes"], f.CHUNK_BYTES)
        self.assertEqual(self.calls.count(f.HEADER), 1)
        self.assertEqual(self.calls[1:], [self.calls[1]] * 3)

    def test_bad_cache_never_replaced(self):
        p.run(*FIELD, self.cache, fetch=True, max_mib=3)
        file = self.cache / self.calls[1]
        file.write_bytes(RAMP)
        with self.assertRaisesRegex(OSError, "SHA-256"):
            p.run(*FIELD, self.cache, fetch=True, max_mib=24)
        self.assertEqual(file.read_bytes(), RAMP)
        pin = file.with_name(file.name + ".sha256")
        pin.write_bytes(b"invalid")
        with self.assertRaises((ValueError, OSError)):
            p.plan(*FIELD, self.cache)
        pin.unlink()
        with self.assertRaisesRegex(ValueError, "Unverified"):
            p.plan(*FIELD, self.cache)
        self.assertEqual(len(self.calls), 2)

    def test_extra_pin_success_and_conflict_on_resume(self):
        keys = p.plan(*FIELD)["outside_pins"]
        pins = {k: p.digest(FIXED) for k in keys}
        data = p.run(*FIELD, self.cache, fetch=True, max_mib=3, extra_pins=pins)
        self.assertEqual(data["outside_pins"], [])
        k = self.calls[-1]
        self.assertEqual(data["sha256"][k], pins[k])
        self.assertEqual(
            p.run(*FIELD, self.cache, extra_pins=pins)["controls"], data["controls"]
        )
        pins[k] = p.digest(RAMP)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            p.run(*FIELD, self.cache, fetch=True, max_mib=25, extra_pins=pins)
        self.assertEqual(len(self.calls), 2)

    def test_known_chunk_refuses_mock_and_never_overwrites(self):
        with self.assertRaisesRegex(OSError, "Unexpected SHA-256"):
            p.run(*KNOWN, self.cache, fetch=True, max_mib=31)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue((self.cache / f.HEADER).is_file())
        self.assertFalse((self.cache / self.calls[1]).exists())

    def test_header_reacquisition_uses_warm_data_at_low_limit(self):
        first = p.run(*FIELD, self.cache, fetch=True, max_mib=3)
        (self.cache / f.HEADER).unlink()
        self.assertEqual(p.run(*FIELD, self.cache)["stop"], "missing header")
        retry = p.run(*FIELD, self.cache, fetch=True, max_mib=1)
        self.assertEqual(retry["charged_bytes"], f.HEADER_BYTES)
        self.assertEqual(retry["controls"], first["controls"])
        self.assertEqual(self.calls[2:], [f.HEADER])

    def test_unsafe_response_fails_before_next_request(self):
        for case in (
            "redirect",
            "range",
            "not-found",
            "compressed",
            "transfer",
            "short",
            "long",
            "changed",
            "timeout",
        ):
            response = Response(META)
            if case == "redirect":
                response.status_code = 302
            if case == "range":
                response.headers["Content-Range"] = "bytes 0-240/242"
            if case == "not-found":
                response.status_code = 404
            if case == "compressed":
                response.headers["Content-Encoding"] = "gzip"
            if case == "transfer":
                response.headers["Transfer-Encoding"] = "chunked"
            if case == "short":
                response.data = META[:-1]
            if case == "long":
                response.headers["Content-Length"] = "242"
            if case == "changed":
                response.data = b"0" * len(META)
            self.net.side_effect = TimeoutError() if case == "timeout" else None
            self.net.return_value = response
            count = self.net.call_count
            with self.subTest(case=case), self.assertRaises(OSError):
                p.run(*FIELD, self.cache, fetch=True, max_mib=25)
            self.assertEqual(self.net.call_count, count + 1)
            self.assertFalse((self.cache / f.HEADER).exists())

    def test_no_overwrite_no_links_and_cli(self):
        target = self.root / "copy.json"
        bad = self.root / "link"
        self.cache.mkdir()
        bad.symlink_to(self.cache, target_is_directory=True)
        with self.assertRaises(ValueError):
            p.run(*FIELD, bad / "nested", fetch=True, max_mib=25)
        (self.cache / "PHerc0343P").symlink_to(self.root)
        with self.assertRaises(OSError):
            p.plan(*FIELD, self.cache)
        args = ["contrast_probe.py", FIELD[0], "47", "86"]

        def call(extra):
            result = io.StringIO()
            with (
                patch.object(sys, "argv", args + extra),
                contextlib.redirect_stdout(result),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                p.main()
            return json.loads(result.getvalue())

        receipt = call(["--plan", "--output", str(target)])
        original = target.read_bytes()
        self.assertEqual(json.loads(original), receipt)
        for extra in (
            ["--plan", "--fetch", "--max-mib", "1"],
            ["--cache", str(self.root / "empty"), "--fet", "--max-mib", "3"],
            ["--plan", "--output", str(target)],
            ["--plan", "--output", str(self.root / "bad.txt")],
            ["--fetch", "--max-mib", "5"],
            ["--cache", str(self.cache), "--output", str(self.cache / "receipt.json")],
        ):
            with self.assertRaises(SystemExit):
                call(extra)
        self.assertEqual(target.read_bytes(), original)
        self.net.assert_not_called()
