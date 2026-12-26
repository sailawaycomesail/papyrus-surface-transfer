# SPDX-License-Identifier: MIT
"""Compact plans, explicit fetch limits and staged writes. No requests leave the process."""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import compact_field as compact
import fine_reader as raw
import numpy as np
import requests
from local_source import digest

SEGMENT = "20250511003658"
FIRST = [134, 69]
SYNTHETIC = ("20250902170435", [58, 89])  # Unpinned by history or trial.
HEADER = json.dumps(
    {
        "shape": list(raw.SHAPE),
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


class Response:
    def __init__(self, data, status=200):
        self.content = data
        self.raw = self
        self.status_code = status
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self, n, *, decode_content):
        if n != len(self.content) + 1 or decode_content:
            raise AssertionError("Expected bounded raw read")
        return self.content


class CompactFieldTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(
                requests.Session,
                "send",
                side_effect=AssertionError("Unexpected network access"),
            )
        )
        self.temp = Path(self.enterContext(TemporaryDirectory()))
        self.cache = self.temp / "cache"
        self.dest = self.temp / "field"
        self.get = self.enterContext(
            patch.object(requests.Session, "get", autospec=True, side_effect=self.serve)
        )
        self.body = bytes([31]) * raw.CHUNK_BYTES
        self.calls = []
        self.status = 200
        self.assertEqual(digest(HEADER), raw.HEADER_PIN)

    def serve(self, session, url, **opts):
        self.assertFalse(session.trust_env)
        self.assertTrue(url.startswith(raw.BASE + raw.PREFIX))
        self.assertEqual(opts["headers"], {"Accept-Encoding": "identity"})
        self.assertFalse(opts["allow_redirects"])
        self.assertTrue(opts["stream"])
        key = url.removeprefix(raw.BASE)
        self.calls.append(key)
        return (
            Response(HEADER) if key == raw.HEADER else Response(self.body, self.status)
        )

    def test_known_key_excluded_by_geometry(self):
        result = compact.build(SEGMENT, FIRST)
        self.assertFalse(
            result["built"] or result["verified"] or result["cache_checked"]
        )
        self.assertEqual((result["canonical_chunks"], result["chunks"]), (32, 24))
        self.assertEqual(result["origin_xyz"], [7311, 5790, 12831])
        self.assertEqual(result["shift_zyx"], [-2, 0, 0])
        self.assertEqual(result["saved_bytes"], 8 * raw.CHUNK_BYTES)
        self.assertEqual(result["required_mib"], 49)
        key = result["known_http_failure"]["key"]
        self.assertIn(key, result["avoided_keys"])
        self.assertNotIn(key, result["source_plan"]["objects"])
        self.assertEqual(result["new_unpinned"], [])
        self.get.assert_not_called()

    def test_no_saving_and_bad_controls(self):
        info = compact.build(SEGMENT, [128, 78])
        self.assertEqual(info["shift_zyx"], [0, 0, 0])
        self.assertEqual(info["avoided_keys"], [])
        for options in ({"fetch": True, "max_mib": 97}, {"output": self.dest}):
            with self.assertRaisesRegex(ValueError, "No saving"):
                compact.build(SEGMENT, [128, 78], cache=self.cache, **options)
        g = compact.geo.geometry(compact.geo.ROOT, SEGMENT)
        p = g.original["fine"][132:137, 67:72]
        origin, shape = g.envelope(FIRST)
        z = origin[::-1]
        self.assertEqual(compact.shift(z, shape, p), [-2, 0, 0])
        bad = p.copy()
        bad[0, 0, 0] = np.nan
        for start, n, pts in (
            (z, shape, bad),
            (z, shape, p[:-1]),
            (z, shape, -p),
            (np.add(z, [1, 0, 0]), shape, p),
            (z, np.add(shape, [0, 0, 16]), p),
            (z, np.array(shape, float), p),
        ):
            with self.assertRaises(ValueError):
                compact.shift(start, n, pts)
        for addr in ([0, 0], [-1, 1], [134, False], [134, 69.5]):
            with self.assertRaises(ValueError):
                compact.build(SEGMENT, addr)
        self.get.assert_not_called()

    def test_explicit_network_and_header_budget(self):
        cases = (
            {"fetch": True, "max_mib": 49},
            {"max_mib": 49, "cache": self.cache},
            {"fetch": True, "cache": self.cache},
            *(
                {"fetch": True, "max_mib": m, "cache": self.cache}
                for m in (True, 0, -2, 49.0, 48)
            ),
        )
        for kw in cases:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                compact.build(SEGMENT, FIRST, **kw)
        for args in (["--fet", "--max-mib", "49"], ["--fetch", "--max", "49"]):
            argv = [
                "compact_field.py",
                SEGMENT,
                "134",
                "69",
                "--cache",
                str(self.cache),
                *args,
            ]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                compact.main()
        self.get.assert_not_called()
        self.assertFalse(self.cache.exists())
        header = self.cache / raw.HEADER
        header.parent.mkdir(parents=True)
        header.write_bytes(HEADER)
        result = compact.build(SEGMENT, FIRST, cache=self.cache)
        self.assertEqual(result["required_mib"], 48)
        self.assertEqual(result["sha256"], {raw.HEADER: raw.HEADER_PIN})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            compact.build(SEGMENT, FIRST, cache=self.cache, output=self.dest)
        self.get.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_inputs_and_outputs_disjoint_before_requests(self):
        self.cache.mkdir()
        link = self.temp / "link"
        link.symlink_to(self.cache, target_is_directory=True)
        self.dest.write_bytes(b"keep")
        for root, dest in (
            (self.cache, self.dest),
            (self.cache, self.cache / "inside"),
            (self.cache, self.temp / "missing" / "inside"),
            (link, self.temp / "new"),
            (self.cache, link / "new"),
        ):
            with self.assertRaises(ValueError):
                compact.build(
                    SEGMENT, FIRST, cache=root, output=dest, fetch=True, max_mib=49
                )
        (self.cache / "receipts").symlink_to(self.temp, target_is_directory=True)
        with self.assertRaises(ValueError):
            compact.build(SEGMENT, FIRST, cache=self.cache, fetch=True, max_mib=49)
        self.assertEqual(self.dest.read_bytes(), b"keep")
        self.get.assert_not_called()

    def test_missing_or_changed_pinned_block(self):
        self.status = 404
        with self.assertRaisesRegex(OSError, "404"):
            compact.build(
                SEGMENT,
                FIRST,
                cache=self.cache,
                fetch=True,
                max_mib=49,
                output=self.dest,
            )
        self.assertEqual(len(self.calls), 2)
        key = self.calls[-1]
        self.assertNotIn(key, compact.plan(SEGMENT, FIRST)["avoided_keys"])
        self.status = 200
        with self.assertRaisesRegex(OSError, "SHA-256"):
            compact.build(
                SEGMENT,
                FIRST,
                cache=self.cache,
                fetch=True,
                max_mib=48,
                output=self.dest,
            )
        self.assertEqual(self.calls, [raw.HEADER, key, key])
        self.assertFalse((self.cache / key).exists() or self.dest.exists())

    def test_trial_is_pinned_too(self):
        self.assertEqual(compact.build(SEGMENT, [96, 18])["new_unpinned"], [])
        with self.assertRaisesRegex(OSError, "SHA-256"):
            compact.build(SEGMENT, [96, 18], cache=self.cache, fetch=True, max_mib=25)
        self.assertEqual(len(self.calls), 2)

    def test_first_seen_hash_resume_build_and_corruption(self):
        info = compact.build(
            *SYNTHETIC,
            cache=self.cache,
            fetch=True,
            max_mib=25,
            output=self.dest,
        )
        self.assertTrue(info["built"] and info["verified"])
        self.assertEqual(len(info["new_unpinned"]), 12)
        self.assertEqual(info["charged_bytes"], 24 * 1024**2 + 241)
        self.assertEqual(set(self.calls), set(info["source_plan"]["objects"]))
        self.assertEqual(len(self.calls), 13)
        self.assertEqual(
            digest((self.dest / "field.json").read_bytes()), info["field_sha256"]
        )
        result = compact.build(*SYNTHETIC, cache=self.cache, fetch=True, max_mib=1)
        self.assertEqual(result["charged_bytes"], 0)
        self.assertEqual(result["sha256"], info["sha256"])
        first = self.cache / self.calls[1]
        sidecar = first.with_name(first.name + ".sha256")
        self.assertEqual(sidecar.read_text().strip(), digest(self.body))
        first.write_bytes(b"F" * raw.CHUNK_BYTES)
        with self.assertRaisesRegex(OSError, "SHA-256"):
            compact.build(*SYNTHETIC, cache=self.cache, fetch=True, max_mib=25)
        self.assertEqual(first.read_bytes()[:1], b"F")
        sidecar.unlink()
        with self.assertRaisesRegex(OSError, "Unverified"):
            compact.build(*SYNTHETIC, cache=self.cache)
        self.assertEqual(len(self.calls), 13)

    def test_preflight_and_staged_failure(self):
        image = self.temp / "not-an-appimage"
        image.write_bytes(b"Invalid application")
        with self.assertRaisesRegex(ValueError, "AppImage"):
            compact.build(
                *SYNTHETIC,
                cache=self.cache,
                fetch=True,
                max_mib=25,
                output=self.dest,
                appimage=image,
            )
        self.get.assert_not_called()
        with (
            patch.object(
                compact.primary,
                "_validate",
                side_effect=ValueError("validation interrupted"),
            ),
            self.assertRaisesRegex(ValueError, "validation interrupted"),
        ):
            compact.build(
                *SYNTHETIC, cache=self.cache, fetch=True, max_mib=25, output=self.dest
            )
        self.assertFalse(self.dest.exists())
        self.assertEqual(set(self.temp.iterdir()), {image, self.cache})
        self.assertTrue(compact.build(*SYNTHETIC, cache=self.cache)["verified"])

    def test_valid_digest_all_zero_is_still_empty(self):
        self.body = bytes(raw.CHUNK_BYTES)
        with self.assertRaisesRegex(ValueError, "empty CT"):
            compact.build(
                *SYNTHETIC,
                cache=self.cache,
                fetch=True,
                max_mib=25,
                output=self.dest,
            )
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
