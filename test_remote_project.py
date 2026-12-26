# SPDX-License-Identifier: MIT
"""Offline tests of full-project source pins, staging and independent CT replay."""

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import google_crc32c
import numpy as np
import remote_project as project
from remote_reference import get, index_record, verify
from vc_delta3d import Delta3D


def frame(payload):
    return payload + struct.pack("<I", google_crc32c.value(payload))


def key(url):
    # Independent check of the pin's FNV-1a URL spelling.
    text = url.rstrip("/")
    h = 14695981039346656037
    for b in text.encode():
        h = ((h ^ b) * 1099511628211) % (1 << 64)
    return text.split("/")[-1] + f"-{h:016x}"


class RemoteProjects(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_witness_roster(self):
        f = project.RESULTS / "projects/remote.json"
        project.check_file(f, project.PIN)
        rows = json.loads(f.read_bytes())["samples"]
        self.assertEqual(sorted(rows), list(project.SAMPLES))
        self.assertEqual(sum(r["stored_surfaces"] for r in rows.values()), 94)
        self.assertEqual(sum(r["valid_controls"] for r in rows.values()), 7496586)
        for name, r in rows.items():
            self.assertEqual(key(r["url"]), r["url_id"])
            self.assertNotEqual(key(r["url"] + ".other"), r["url_id"])
            self.assertEqual(r["baseline_catalog_surfaces"], r["stored_surfaces"])
            self.assertEqual(r["baseline_direct_surfaces"], 0)
            self.assertEqual(len(r["prior_fill"]), 2 if name == "PHerc1447" else 0)
            self.assertEqual(
                [int(x // 64) for x in r["control_xyz"][::-1]], r["chunk_zyx"]
            )
            project.check_file(
                project.RESULTS / "selected" / (name + ".json"), r["manifest_sha256"]
            )

    def test_smallest_grid_stage_and_readonly_source(self):
        binding = project.stage("PHerc0211", self.root)
        kit = self.root / "kit"
        self.assertEqual(
            (kit / "DATA.md").read_bytes(),
            (project.RESULTS.parent / "DATA.md").read_bytes(),
        )
        self.assertEqual(binding["stored_surfaces"], 1)
        self.assertTrue((self.root / "input" / binding["surface"] / "z.tif").is_file())
        original = (kit / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            project.run("PHerc0211", kit, self.root / "none")
        self.assertEqual((kit / "manifest.json").read_bytes(), original)
        for suffix in ("-wal", "-shm", "-owner", "-journal"):
            sidecar = kit / ("surfaces.vcobj" + suffix)
            sidecar.touch()
            with self.assertRaisesRegex(ValueError, "sidecars"):
                project.copy_kit("PHerc0211", kit, self.root / "unused")
            self.assertTrue(sidecar.is_file())
            sidecar.unlink()

    def test_no_network_by_default_or_on_damaged_hit(self):
        with patch(
            "requests.Session.get",
            side_effect=AssertionError("offline check attempted network"),
        ):
            sha = project.digest(b"xyz")
            with self.assertRaises(FileNotFoundError):
                get(self.root, "unused", sha, 3, None, False)
            (self.root / sha).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "digest"):
                get(self.root, "unused", sha, 3, None, True)

    def test_index_layout_and_bad_crc(self):
        payload = b"".join(struct.pack("<QQ", i, i + 9) for i in range(24))
        idx = frame(payload)
        self.assertEqual(index_record(idx, [3, 5, 6], [2, 3, 4]), (22, 31))
        with self.assertRaisesRegex(ValueError, "CRC"):
            index_record(idx[:-1] + bytes([idx[-1] ^ 1]), [3, 5, 6], [2, 3, 4])

    def test_synthetic_positive_and_implicit_fill(self):
        def cache(blob):
            sha = project.digest(blob)
            (self.root / sha).write_bytes(blob)
            return sha

        shape = [64, 64, 128]
        payload = np.arange(64**3, dtype="u1").reshape((64,) * 3)
        encoded = Delta3D().encode(payload)
        index = frame(b"\xff" * 16 + struct.pack("<QQ", 9, len(encoded)))
        le = {"name": "bytes", "configuration": {"endian": "little"}}
        codec = {
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [64] * 3,
                "codecs": [le, {"name": "vc-delta3d"}],
                "index_location": "end",
                "index_codecs": [le, {"name": "crc32c"}],
            },
        }
        header = {
            "shape": shape,
            "data_type": "uint8",
            "fill_value": 0,
            "zarr_format": 3,
            "chunk_grid": {"configuration": {"chunk_shape": shape}},
            "codecs": [codec],
        }
        row = {
            "url": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/example.zarr",
            "shape_zyx": shape,
            "header_sha256": cache(json.dumps(header).encode()),
            "chunk_zyx": [0, 0, 1],
            "control_xyz": [67, 2, 1],
            "witness_zyx": [1, 2, 67],
            "witness_u8": int(payload[1, 2, 3]),
            "shard_key": "c/0/0/0",
            "index_sha256": cache(index),
            "chunk_body_range": f"9-{8 + len(encoded)}",
            "encoded_sha256": cache(encoded),
            "nonzero": int(np.count_nonzero(payload)),
            "sha256": project.digest(payload),
            "prior_fill": [
                {
                    "chunk_zyx": [0, 0, 0],
                    "control_xyz": [0, 0, 0],
                    "index_sha256": cache(index),
                }
            ],
        }
        self.assertEqual(verify(row, self.root), row["sha256"])
        with self.assertRaisesRegex(ValueError, "witness"):
            verify(dict(row, witness_u8=999), self.root)
        with self.assertRaisesRegex(ValueError, "host"):
            verify(dict(row, url="https://invalid.example/"), self.root)


if __name__ == "__main__":
    unittest.main()
