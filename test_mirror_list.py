"""Metadata-only regression tests for the public S3 inventory rebuild."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mirror_list as m

PREFIX = "PHerc0009B/segments/20250919125754/surface-volumes/volume.zarr/2/"
ETAG = "da0ad71544bbc25223c7d57316cca4de"


def xml(keys, token=None, more=None):
    opts = ""
    if token is not None:
        opts += f"<ContinuationToken>{token}</ContinuationToken>"
    if more is not None:
        opts += f"<NextContinuationToken>{more}</NextContinuationToken>"
    data = "".join(
        f'<Contents><Key>{PREFIX}{key}</Key><Size>4096</Size><ETag>"{ETAG}"</ETag><ChecksumAlgorithm>CRC64NVME</ChecksumAlgorithm><ChecksumType>FULL_OBJECT</ChecksumType></Contents>'
        for key in keys
    )
    return (
        f'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>vesuvius-challenge-open-data</Name><Prefix>{PREFIX}</Prefix><MaxKeys>1000</MaxKeys><KeyCount>{len(keys)}</KeyCount><IsTruncated>{"true" if more else "false"}</IsTruncated>{opts}{data}</ListBucketResult>'
    ).encode()


class Evidence(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name) / "retained"

    def test_offline_replay(self):
        store = m.Archive(self.root, True)
        with patch.object(
            m,
            "page",
            side_effect=[xml(["0/1/1"], more="opaque"), xml(["0/1/2"], "opaque")],
        ) as call:
            got = m.listing(store, "123", PREFIX, 1001)
        self.assertEqual(call.call_count, 2)
        call.assert_called_with(PREFIX, 1000, "opaque")
        self.assertEqual(got["0/1/1"], {"size": 4096, "etag": ETAG})
        with patch.object(m, "page", side_effect=AssertionError):
            self.assertEqual(
                m.listing(m.Archive(self.root, False), "123", PREFIX, 1001), got
            )

    def test_invalid_page(self):
        page = xml(["0/2/3"])
        for part, repl in [
            (b"PHerc0009B", b"PHerc0009C"),
            (b"0/2/3", b"0/../3"),
            (b"4096", b"-1"),
            (b"FULL_OBJECT", b"COMPOSITE"),
            (b"CRC64NVME", b""),
            (ETAG.encode(), b"bad"),
            (b"KeyCount>1", b"KeyCount>0"),
            (b"false", b"true"),
            (b"?>", b"?><!DOCTYPE root>"),
        ]:
            with (
                self.subTest(part=part),
                self.assertRaises((ValueError, ET.ParseError)),
            ):
                m.parse_page(page.replace(part, repl), PREFIX, 1000, None)

    def test_refuse_duplicate_keys(self):
        with self.assertRaises(ValueError):
            m.parse_page(xml(["0/2/3", "0/2/3"]), PREFIX, 1000, None)
        with (
            patch.object(
                m,
                "page",
                side_effect=[xml(["0/2/3"], more="next"), xml(["0/2/3"], "next")],
            ),
            self.assertRaises(ValueError),
        ):
            m.listing(m.Archive(self.root, True), "123", PREFIX, 1001)

    def test_refuse_wrong_token_and_truncation(self):
        with self.assertRaises(ValueError):
            m.parse_page(xml(["0/2/3"], "other"), PREFIX, 1000, "wanted")
        with (
            patch.object(m, "page", return_value=xml(["0/2/3"], more="next")),
            self.assertRaises(ValueError),
        ):
            m.listing(m.Archive(self.root, True), "123", PREFIX, 1000)

    def test_no_clobber(self):
        first = m.Archive(self.root, True)
        first.result("test.json", b"evidence")
        with self.assertRaises(FileExistsError):
            m.Archive(self.root, True)
        with self.assertRaises(FileExistsError):
            first.result("test.json", b"revision")
        with self.assertRaises(ValueError):
            m.Archive(self.root, False).result("test.json", b"revision")
        self.assertEqual((self.root / "test.json").read_bytes(), b"evidence")

    def test_bounds_and_paths(self):
        a = m.Archive(self.root, True)
        for name in ("../x", "a//b", "/x", "a/./b"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                a.result(name, b"data")
        with self.assertRaises(ValueError):
            a.record("huge", 3, lambda: b"data")
        self.assertFalse((self.root / "huge").exists())

    def test_no_symlinks(self):
        a = m.Archive(self.root, True)
        try:
            (self.root / "link").symlink_to(self.root, target_is_directory=True)
        except OSError:
            self.skipTest("Cannot create an example symlink on this host")
        with self.assertRaises(ValueError):
            a.result("link/test", b"data")
        with self.assertRaises(ValueError):
            m.Archive(self.root / "link" / "new", True)
        self.assertFalse((self.root / "test").exists())

    def test_no_payload_from_listing(self):
        with (
            patch.object(m.http.client, "HTTPSConnection", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            m.descriptor(PREFIX + "0/1/1", {"size": 8, "etag": ETAG})
