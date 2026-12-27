"""Offline transport and integrity checks for mirror_s3. No S3 requests."""

import http.client
from email.message import Message
import io
import ssl
import unittest
from unittest.mock import patch

import mirror_s3 as s3

KEY = "PHerc0009B/segments/20250919125754/surface-volumes/volume.zarr/2/0/44/18"
BODY = b"123456789"
ETAG = "0123456789abcdeffedcba9876543210"
META = {"size": 9, "etag": ETAG, "crc64": "rosUhgp5mIg="}


class Reply(io.BytesIO):
    def __init__(self, body=BODY, status=200, **changes):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        for key, value in {
            "Content-Length": "9",
            "ETag": '"' + ETAG + '"',
            "x-amz-checksum-type": "FULL_OBJECT",
            "x-amz-checksum-crc64nvme": META["crc64"],
            **changes,
        }.items():
            if isinstance(value, str):
                value = [value]
            for item in value or []:
                self.headers[key] = item


class PublicObjects(unittest.TestCase):
    def setUp(self):
        mocked = patch("mirror_s3.http.client.HTTPSConnection")
        self.connect = mocked.start()
        self.addCleanup(mocked.stop)
        self.conn = self.connect.return_value

    def reply(self, *args, **kwargs):
        r = Reply(*args, **kwargs)
        self.conn.getresponse.return_value = r
        return r

    def test_known_vectors(self):
        self.assertEqual(s3.crc64(b""), "AAAAAAAAAAA=")
        self.assertEqual(s3.crc64(BODY), META["crc64"])
        self.assertIsNone(s3.verify(BODY, META))
        with self.assertRaises(ValueError):
            s3.verify(BODY[:-1] + b"0", META)
        self.connect.assert_not_called()

    def test_head_tls_and_no_body(self):
        self.reply(b"")
        self.assertEqual(s3.head(KEY), META)
        args, opts = self.connect.call_args
        self.assertEqual(
            args, ("vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com",)
        )
        self.assertTrue(opts["context"].check_hostname)
        self.assertEqual(opts["context"].verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(0 < opts["timeout"] <= 60)
        self.conn.request.assert_called_once_with(
            "HEAD",
            "/" + KEY,
            headers={"Accept-Encoding": "identity", "x-amz-checksum-mode": "ENABLED"},
        )
        self.conn.close.assert_called_once()

    def test_if_match(self):
        for tag in (ETAG, '"' + ETAG + '"'):
            self.reply(ETag=ETAG)
            self.assertEqual(s3.fetch(KEY, {**META, "etag": tag}), BODY)
            args, opts = self.conn.request.call_args
            self.assertEqual(args, ("GET", "/" + KEY))
            self.assertEqual(opts["headers"]["If-Match"], '"' + ETAG + '"')
            self.assertEqual(
                set(opts["headers"]),
                {"If-Match", "Accept-Encoding", "x-amz-checksum-mode"},
            )

    def test_refuse_paths_before_connect(self):
        for key in (
            "",
            "https://invalid.example/x",
            "//invalid",
            KEY + "?x",
            KEY + "#a",
            KEY + "/..",
            KEY + "/z//x",
            KEY + "/./v",
            KEY + "%2f",
            KEY + "\a",
            KEY + "\r\n",
            KEY + "\x00",
            KEY + "0" * 1024,
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                s3.head(key)
        self.connect.assert_not_called()

    def test_no_redirect_or_partial_status(self):
        for status in (
            101,
            204,
            206,
            301,
            302,
            307,
            308,
            400,
            403,
            404,
            412,
            429,
            500,
            503,
        ):
            self.reply(status=status)
            with self.assertRaisesRegex(ValueError, str(status)):
                s3.fetch(KEY, META)
        self.assertEqual(self.conn.request.call_count, 14)
        self.assertEqual(self.conn.close.call_count, 14)

    def test_no_transfer_if_encoding_or_range(self):
        for field in ("Content-Range", "Content-Encoding", "Transfer-Encoding"):
            self.reply(**{field: "unexpected"})
            with self.assertRaises(ValueError):
                s3.head(KEY)

    def test_check_required_headers(self):
        for f in (
            "Content-Length",
            "ETag",
            "x-amz-checksum-type",
            "x-amz-checksum-crc64nvme",
        ):
            for values in (None, [Reply().headers[f]] * 2):
                with self.subTest(field=f), self.assertRaises(ValueError):
                    self.reply(**{f: values})
                    s3.head(KEY)

    def test_bad_metadata_no_request(self):
        for field, vals in {
            "size": [True, 1.0, -1, "9", 0, 8 * 1024**2 + 1, None],
            "etag": [
                "",
                ETAG + "\r\n",
                ETAG + " ",
                'W/"' + ETAG + '"',
                '"' + ETAG,
                "x" * 32,
                None,
            ],
            "crc64": ["", "0123456789ab", "rosUhgp5mIh=", "!" * 12, None],
        }.items():
            for value in vals:
                with self.subTest(f=field, value=value), self.assertRaises(ValueError):
                    s3.fetch(KEY, {**META, field: value})
        self.connect.assert_not_called()

    def test_no_untrusted_response(self):
        for field, values in {
            "Content-Length": ["0", "9 ", "abc", "12345678", str(s3.LIMIT + 1)],
            "ETag": ["", '"untrusted"'],
            "x-amz-checksum-type": ["COMPOSITE", ""],
            "x-amz-checksum-crc64nvme": ["invalid", "0123456789ab", "AAAAAAAAAAB="],
        }.items():
            for value in values:
                with self.subTest(f=field, value=value), self.assertRaises(ValueError):
                    self.reply(**{field: value})
                    s3.head(KEY)

    def test_bodies(self):
        for body in (BODY[:-1], BODY + b"0", BODY[:-1] + b"x"):
            self.reply(body)
            with self.assertRaises(ValueError):
                s3.fetch(KEY, META)

    def test_drift(self):
        for field, value in [
            ("ETag", "a" * 32),
            ("Content-Length", "8"),
            ("x-amz-checksum-crc64nvme", "AAAAAAAAAAA="),
        ]:
            self.reply(**{field: value})
            with self.assertRaisesRegex(ValueError, "changed"):
                s3.fetch(KEY, META)

    def test_transport_failure(self):
        for exc in [TimeoutError, OSError, http.client.BadStatusLine("invalid")]:
            self.conn.getresponse.side_effect = exc
            with self.assertRaisesRegex(ValueError, "unknown"):
                s3.head(KEY)
        self.assertEqual(self.conn.close.call_count, 3)
