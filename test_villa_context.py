# SPDX-License-Identifier: MIT
"""Check CT manifest and offline failures. Optional byte replay uses the prepared cache."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import villa_context as api

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "results" / "native" / "inputs.json"


class TestNativeContext(unittest.TestCase):
    def test_plan(self):
        x = api.read_manifest(MANIFEST)
        self.assertEqual([len(z["tiles"]) for z in x], [40, 54])
        self.assertEqual([sum(t["prior"] for t in z["tiles"]) for z in x], [17, 25])
        self.assertEqual([z["origin_rc"] for z in x], [[2944, 6784], [4224, 4736]])

    def test_wrong_manifest_before_io(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "get") as request:
            d = Path(tmp)
            bad = d / "manifest"
            bad.write_bytes(MANIFEST.read_bytes().replace(b"area2.zarr", b"../outside"))
            with self.assertRaises(ValueError):
                api.make(bad, d / "cache", d / "out", True)
            request.assert_not_called()
            self.assertFalse((d / "out").exists())

    def test_offline_by_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch("requests.get") as network:
            d = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                api.make(MANIFEST, d / "cache", d / "out")
            self.assertFalse((d / "out").exists())
            network.assert_not_called()

    def test_no_clobber_or_cache_inside_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(api, "get") as request:
            d = Path(tmp)
            for cache, out in [(d / "cache", d), (d / "tree/cache", d / "tree")]:
                with self.assertRaises(ValueError):
                    api.make(MANIFEST, cache, out, True)
            request.assert_not_called()

    def test_wrong_cached_source(self):
        with tempfile.TemporaryDirectory() as tmp, patch("requests.get") as network:
            d = Path(tmp)
            fn = d / (api.SOURCE + ".zarray")
            fn.parent.mkdir(parents=True)
            fn.write_bytes(b"unverified")
            with self.assertRaises(ValueError):
                api.make(MANIFEST, d, d / "out", True)
            self.assertFalse((d / "out").exists())
            self.assertEqual(fn.read_bytes(), b"unverified")
            network.assert_not_called()

    @unittest.skipUnless(os.getenv("REPLAY_VILLA_CONTEXT"), "Requires full CT cache")
    def test_offline(self):
        import hashlib
        import json

        with tempfile.TemporaryDirectory() as tmp, patch("requests.get") as network:
            out = Path(tmp) / "inputs"
            api.make(MANIFEST, Path(os.environ["REPLAY_VILLA_CONTEXT"]), out)
            for item in api.read_manifest(MANIFEST):
                folder = out / item["name"]
                h = json.loads((folder / ".zarray").read_text())
                self.assertEqual(h["shape"], item["shape_zyx"])
                self.assertEqual(h["chunks"], [21, 128, 128])
                self.assertEqual(
                    json.loads((folder / ".zattrs").read_text()),
                    {"_ARRAY_DIMENSIONS": ["z", "y", "x"]},
                )
                for t in item["tiles"]:
                    self.assertEqual(
                        t["input_sha256"],
                        hashlib.sha256((folder / t["chunk"]).read_bytes()).hexdigest(),
                    )
            network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
