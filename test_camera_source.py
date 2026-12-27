# SPDX-License-Identifier: MIT
"""Offline tests. Every source array is synthetic and every HTTP response is local."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, call, patch

import numpy as np

import camera_source as src

PREFIX = "example.zarr/0/"
BLOCKS = {
    "0/0/0": bytes((1, 2, 6, 7, 16, 17, 21, 22)),
    "0/0/2": bytes((5, 251, 10, 251, 20, 251, 25, 251)),
    "0/1/0": bytes((11, 12, 251, 251, 26, 27, 251, 251)),
    "0/1/2": bytes((15, 251, 251, 251, 30, 251, 251, 251)),
}
EXPECTED = np.arange(1, 31, dtype=np.uint8).reshape(2, 3, 5)
EXPECTED[:, :, 2:4] = 0


def digest(data):
    return sha256(data).hexdigest()


def header(raw):
    return {"bytes": len(raw), "etag": digest(raw)[:32], "sha256": digest(raw)}


def listing(pins):
    objects = {k: header(v) for k, v in BLOCKS.items()}
    objects[".zarray"] = pins["metadata"][".zarray"]
    content = "".join(
        f"<Contents><Key>{PREFIX}{k}</Key><Size>{v['bytes']}</Size>"
        f"""<ETag>"{v["etag"]}"</ETag></Contents>"""
        for k, v in objects.items()
    )
    return (
        f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<Name>{src.BUCKET}</Name><Prefix>{PREFIX}</Prefix><KeyCount>5</KeyCount>"
        f"<IsTruncated>false</IsTruncated>{content}</ListBucketResult>"
    ).encode()


def reply(data, *, status=200, tag=None, size=None, encoding="identity"):
    obj = MagicMock()
    obj.__enter__.return_value = obj
    obj.status = status
    fields = {
        "Content-Length": str(len(data) if size is None else size),
        "Content-Encoding": encoding,
        "ETag": '"' + (tag or header(data)["etag"]) + '"',
    }
    obj.getheader.side_effect = fields.get
    obj.read.side_effect = BytesIO(data).read
    return obj


class TestSource(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root / "out.npy"
        self.cache = self.root / "cache"
        self.index = self.root / "source.json"
        self.meta = [b'{"fill_value":0}', b"{}"]
        reference = BytesIO()
        np.save(reference, EXPECTED, allow_pickle=False)
        self.raw = reference.getvalue()
        self.pins = {
            "bucket": src.BUCKET,
            "level_prefix": PREFIX,
            "shape_zyx": list(EXPECTED.shape),
            "chunk_zyx": [2, 2, 2],
            "fill_value": 0,
            "array_sha256": digest(EXPECTED),
            "npy_sha256": digest(self.raw),
            "npy_bytes": len(self.raw),
            "stored_chunks": 4,
            "fill_cells": 2,
            "fill_pixels_per_plane": 6,
            "tiles": {k: [header(v)["etag"], digest(v)] for k, v in BLOCKS.items()},
            "metadata": {
                k: header(v)
                for k, v in zip((".zarray", ".zattrs"), self.meta, strict=True)
            },
        }
        self.index.write_text(json.dumps(self.pins))
        self.enterContext(
            patch.multiple(
                src,
                SOURCE=self.index,
                SOURCE_SHA256=digest(self.index.read_bytes()),
                ARRAY_SHA256=digest(EXPECTED),
                NPY_SHA256=digest(self.raw),
                SHAPE=EXPECTED.shape,
                TILE=2,
            )
        )
        self.http = self.enterContext(
            patch.object(
                src,
                "HTTPSConnection",
                side_effect=AssertionError("Unexpected network access"),
            )
        )
        self.wait = self.enterContext(patch.object(src.time, "sleep"))
        self.xml = listing(self.pins)

    def populate(self):
        for key, data in BLOCKS.items():
            path = self.cache / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def simulate(self, *bodies):
        self.http.side_effect = None
        conn = self.http.return_value
        conn.getresponse.side_effect = [
            reply(d) if isinstance(d, bytes) else d for d in bodies
        ]
        return conn

    def test_offline_ragged_edges_and_sparse_cells(self):
        self.populate()
        src.create_stack(self.dest, self.cache)
        self.assertEqual(self.dest.read_bytes(), self.raw)
        self.assertEqual(src.sparse_tiles(), ((0, 1), (1, 1)))
        view = src.verify_stack(self.dest)
        self.assertFalse(view.flags.writeable)
        np.testing.assert_array_equal(view, EXPECTED, strict=True)
        self.http.assert_not_called()

    def test_cli_existing_stack_always_offline(self):
        self.dest.write_bytes(self.raw)
        with redirect_stdout(StringIO()) as log:
            src.main([str(self.dest), "--cache", str(self.cache), "--fetch"])
        self.assertIn(digest(EXPECTED), log.getvalue())
        self.assertFalse(self.cache.exists())
        self.http.assert_not_called()

    def test_offline_missing_object_is_never_fill(self):
        self.populate()
        (self.cache / "0/1/2").unlink()
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            src.main([str(self.dest), "--cache", str(self.cache)])
        self.assertIn("Missing cached", err.getvalue())
        self.assertFalse(self.dest.exists())
        self.http.assert_not_called()

    def test_corrupt_cache_and_unexpected_implicit_cell(self):
        self.populate()
        for key, raw in [("0/0/0", bytes(8)), ("0/0/0", b""), ("0/1/1", bytes(8))]:
            with self.subTest(key=key, size=len(raw)):
                self.populate()
                (self.cache / key).write_bytes(raw)
                with self.assertRaises(ValueError):
                    src.create_stack(self.dest, self.cache)
                self.assertFalse(self.dest.exists())
                self.assertEqual((self.cache / key).read_bytes(), raw)

    def test_output_never_overwritten(self):
        self.dest.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "already exists"):
            src.create_stack(self.dest, self.cache, fetch=True)
        self.assertEqual(self.dest.read_bytes(), b"keep")
        self.http.assert_not_called()

    def test_symlink_in_cache(self):
        self.populate()
        p = self.cache / "0/0/0"
        temp = self.root / "outside"
        p.rename(temp)
        try:
            p.symlink_to(temp)
        except OSError:
            self.skipTest("No symlink support")
        with self.assertRaisesRegex(ValueError, "symlink"):
            src.create_stack(self.dest, self.cache)
        self.assertEqual(temp.read_bytes(), BLOCKS["0/0/0"])

    def test_refuse_changed_manifest_and_files(self):
        for raw in [self.raw[:-1], self.raw[:-1] + b"!", b""]:
            self.dest.write_bytes(raw)
            with self.assertRaises(ValueError):
                src.verify_stack(self.dest)
        self.dest.write_bytes(self.raw)
        self.index.write_text("{}")
        with self.assertRaisesRegex(ValueError, "inventory"):
            src.verify_stack(self.dest)

    def test_fill_checked_independently_of_file_pin(self):
        changed = EXPECTED.copy()
        changed[:, 2, 2] = 1
        np.save(self.dest, changed, allow_pickle=False)
        pin = digest(self.dest.read_bytes())
        self.pins["npy_sha256"] = pin
        self.index.write_text(json.dumps(self.pins))
        with (
            patch.multiple(
                src, SOURCE_SHA256=digest(self.index.read_bytes()), NPY_SHA256=pin
            ),
            self.assertRaisesRegex(ValueError, "Nonzero implicit fill"),
        ):
            src.verify_stack(self.dest)

    def test_fetch_resume_and_verify_both_listings(self):
        self.populate()
        key = "0/1/2"
        (self.cache / key).unlink()
        conn = self.simulate(*self.meta, self.xml, BLOCKS[key], self.xml)
        src.create_stack(self.dest, self.cache, fetch=True)
        self.assertEqual(self.dest.read_bytes(), self.raw)
        self.assertEqual((self.cache / key).read_bytes(), BLOCKS[key])
        self.assertEqual(conn.request.call_count, 5)
        requests = conn.request.call_args_list
        self.assertEqual(requests[2], requests[-1])
        self.assertEqual(requests[3].args, ("GET", "/" + PREFIX + key))
        self.assertEqual(
            requests[3].kwargs["headers"]["If-Match"],
            '"' + self.pins["tiles"][key][0] + '"',
        )

    def test_listing_changes_before_or_after_download(self):
        for modified in [
            self.xml.replace(b"false", b"true"),
            self.xml.replace(b"0/0/0", b"0/0/1"),
            self.xml.replace(b"0/0/2", b"0/0/0"),
            self.xml.replace(b"<Size>8", b"<Size>7"),
        ]:
            with self.assertRaises(ValueError):
                self.simulate(*self.meta, modified)
                src.create_stack(self.dest, self.cache, fetch=True)
            self.assertFalse(self.dest.exists())
            self.assertFalse(self.cache.exists())
        self.simulate(
            *self.meta, self.xml, *BLOCKS.values(), self.xml.replace(b"false", b"true")
        )
        with self.assertRaises(ValueError):
            src.create_stack(self.dest, self.cache, fetch=True)
        self.assertFalse(self.dest.exists())
        self.assertEqual((self.cache / "0/0/0").read_bytes(), BLOCKS["0/0/0"])

    def test_bad_get_never_creates_chunk(self):
        raw = BLOCKS["0/0/0"]
        tag = header(raw)["etag"]
        for bad in [
            reply(raw, status=302),
            reply(raw, status=404),
            reply(raw, status=412),
            reply(raw, encoding="gzip"),
            reply(raw, size=9),
            reply(raw, tag="wrong"),
            reply(raw[:-1], size=8, tag=tag),
            reply(bytes(8), tag=tag),
        ]:
            self.simulate(*self.meta, self.xml, bad)
            with self.assertRaises(ValueError):
                src.create_stack(self.dest, self.cache, fetch=True)
            self.assertFalse(self.dest.exists())
            self.assertFalse(self.cache.exists())
        self.wait.assert_not_called()

    def test_conflicting_output_paths_and_flags_are_rejected_offline(self):
        with self.assertRaisesRegex(ValueError, "outside cached chunks"):
            src.create_stack(self.dest, self.dest, fetch=True)
        self.populate()
        with self.assertRaisesRegex(ValueError, "outside cached chunks"):
            src.create_stack(self.cache / "0/1/1", self.cache, fetch=True)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            src.main([str(self.dest), "--cache", str(self.cache), "--f"])
        self.http.assert_not_called()

    def test_wrong_metadata_cannot_start_download(self):
        self.simulate(reply(bytes(len(self.meta[0])), tag=header(self.meta[0])["etag"]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            src.create_stack(self.dest, self.cache, fetch=True)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.cache.exists())

    def test_partial_transfer_resumes_without_refetching_good_keys(self):
        first, *remaining = list(BLOCKS.values())
        self.simulate(*self.meta, self.xml, first, reply(b"", status=404))
        with self.assertRaisesRegex(ValueError, "HTTP 404"):
            src.create_stack(self.dest, self.cache, fetch=True)
        self.assertFalse(self.dest.exists())
        self.assertEqual((self.cache / "0/0/0").read_bytes(), first)
        self.assertFalse((self.cache / "0/0/2").exists())
        conn = self.simulate(*self.meta, self.xml, *remaining, self.xml)
        conn.reset_mock()
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as log:
            src.main([str(self.dest), "--cache", str(self.cache), "--fetch"])
        self.assertIn("4/4 stored chunks", log.getvalue())
        self.assertEqual(self.dest.read_bytes(), self.raw)
        keys = [c.args[1] for c in conn.request.call_args_list]
        self.assertNotIn("/" + PREFIX + "0/0/0", keys)
        self.assertEqual(len(keys), 7)

    def test_final_array_digest_checked_before_publishing(self):
        self.populate()
        self.pins["array_sha256"] = "0" * 64
        self.index.write_text(json.dumps(self.pins))
        with (
            patch.multiple(
                src,
                SOURCE_SHA256=digest(self.index.read_bytes()),
                ARRAY_SHA256="0" * 64,
            ),
            self.assertRaisesRegex(ValueError, "raw array SHA-256"),
        ):
            src.create_stack(self.dest, self.cache)
        self.assertFalse(self.dest.exists())

    def test_transient_errors_have_a_retry_bound(self):
        conn = self.simulate(reply(b"", status=503), TimeoutError(), b"ok")
        self.assertEqual(src._get(conn, "/object"), b"ok")
        self.assertEqual(self.wait.call_args_list, [call(1), call(2)])
        self.wait.reset_mock()
        conn.reset_mock()
        conn = self.simulate(*[reply(b"", status=429) for _ in range(3)])
        with self.assertRaises(ConnectionError):
            src._get(conn, "/object")
        self.assertEqual(conn.request.call_count, 3)
        self.assertEqual(self.wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
