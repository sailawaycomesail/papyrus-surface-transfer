# SPDX-License-Identifier: MIT
"""Two-block fixture and independent failure tests for local CT reads."""

import gzip
import hashlib
import json
import tempfile
import unittest
import zlib
from pathlib import Path
from zipfile import ZipFile

import depth_check as d
import numcodecs
import numpy as np
import tifffile as tif
import zarr_example as example
import zarr_plate

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results/zarr/PHerc0343P-chunks.zip"
KEYS = [[18, 14, 22], [18, 15, 22]]


class LocalStrip(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.store = self.base / "scan.zarr"
        self.surface = self.base / "source.tifxyz"
        example.verify(ARCHIVE)
        with ZipFile(ARCHIVE) as archive:
            for name in example.PROVENANCE["source_files"]:
                f = self.base / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(archive.read(name))
        self.header = self.store / ".zarray"
        self.data = [self.store / str(z) / str(y) / str(x) for z, y, x in KEYS]

    def render(self, name, **kwargs):
        out = self.base / name
        report = d.run(
            self.surface,
            out,
            store=self.store,
            subdivide=20,
            window=[81, 72, 6, 6],
            **kwargs,
        )
        chunks = json.loads((out / "chunks.json").read_bytes())
        self.assertEqual(chunks["required_zyx"], KEYS)
        self.assertEqual(
            report["required_box_xyz"], [[2837, 1899, 2318], [2935, 1974, 2425]]
        )
        return chunks

    def test_real_two_blocks(self):
        record = self.render("real")
        self.assertEqual(record["missing_zyx"], [])
        self.assertEqual(record["bytes_read"], 4194304)
        # Independent v2.31 baseline using a contiguous 256 by 128 by 128 crop.
        ct = np.concatenate(
            [
                np.frombuffer(p.read_bytes(), np.uint8).reshape(128, 128, 128)
                for p in self.data
            ],
            axis=1,
        )
        np.save(self.base / "ct.npy", ct)
        d.run(
            self.surface,
            self.base / "crop",
            ct=self.base / "ct.npy",
            origin_xyz=[2816, 1792, 2304],
            subdivide=20,
            window=[81, 72, 6, 6],
        )
        for name in ("depth.tif", "valid.tif", "status.tif"):
            np.testing.assert_array_equal(
                tif.imread(self.base / "real" / name),
                tif.imread(self.base / "crop" / name),
            )
        stack = tif.imread(self.base / "real/depth.tif")
        self.assertEqual(stack.shape, (3, 101, 101))
        self.assertEqual(
            hashlib.sha256(stack.astype("<f4").tobytes()).hexdigest(),
            "37517eddc1c0750738ecd9f648f6d89df64396ff03991321c168544d2e22e542",
        )

    def test_header_only_then_empty(self):
        for p in self.data:
            p.unlink()
        record = self.render("plan", keys_only=True)
        self.assertTrue(record["header_only"])
        self.assertFalse((self.base / "plan/depth.tif").exists())
        self.assertNotIn("missing_zyx", record)
        record = self.render("none", allow_missing=True)
        self.assertEqual(record["missing_zyx"], KEYS)
        self.assertEqual(record["bytes_read"], 0)
        self.assertTrue(np.isnan(tif.imread(self.base / "none/depth.tif")).all())
        self.assertTrue((tif.imread(self.base / "none/status.tif") == 4).all())
        self.assertFalse((self.base / "none/preview.png").exists())

    def test_partial_refuses_unless_requested(self):
        self.data[0].unlink()
        with self.assertRaisesRegex(ValueError, "18, 14, 22"):
            self.render("blocked")
        self.assertFalse((self.base / "blocked").exists())
        partial = self.render("partial", allow_missing=True)
        self.assertEqual(partial["missing_zyx"], KEYS[:1])
        state = tif.imread(self.base / "partial/status.tif")
        self.assertEqual([int((p == 4).sum()) for p in state], [1433, 2036, 2733])
        self.data[0].write_bytes(bytes(128**3))
        filled = self.render("filled")
        self.assertEqual(filled["missing_zyx"], [])
        values = tif.imread(self.base / "filled/depth.tif")
        self.assertEqual(int((values[state == 4] > 0).sum()), 435)
        self.assertAlmostEqual(float(values[1, 52, 19]), 78.19598, places=4)

    def test_compression(self):
        meta = json.loads(self.header.read_bytes())
        self.render("base")
        original = tif.imread(self.base / "base/depth.tif")
        chunks = [p.read_bytes() for p in self.data]
        blosc = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=2)
        for name, encoder in [
            ("blosc", blosc.encode),
            ("zlib", zlib.compress),
            ("gzip", gzip.compress),
        ]:
            with self.subTest(name=name):
                meta["compressor"] = (
                    blosc.get_config() if name == "blosc" else {"id": name, "level": 6}
                )
                self.header.write_text(json.dumps(meta))
                for p, raw in zip(self.data, chunks, strict=True):
                    p.write_bytes(encoder(raw))
                self.render(name)
                np.testing.assert_array_equal(
                    tif.imread(self.base / name / "depth.tif"), original
                )
                self.data[0].write_bytes(self.data[0].read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    self.render(name + "-damaged", allow_missing=True)
                self.assertFalse((self.base / (name + "-damaged")).exists())

    def test_skips_unrelated_corrupt_file(self):
        (self.data[0].parent / "23").write_bytes(b"unrelated")
        self.assertEqual(len(self.render("ok")["reads"]), 2)

    def test_malformed_inputs(self):
        for codec in ("zlib", "gzip"):
            for blob in (
                zlib.compress(bytes(257))
                if codec == "zlib"
                else gzip.compress(bytes(257)),
            ):
                for raw, size in ((blob, 256), (blob + b"extra", 257), (blob, 258)):
                    with self.assertRaises(ValueError):
                        d.v2_decode(raw, {"id": codec}, size)
        with self.assertRaises(ValueError):
            d.v2_decode(b"broken", {"id": "blosc"}, 64)
        with self.assertRaises(ValueError):
            self.render("both", keys_only=True, allow_missing=True)
        meta = json.loads(self.header.read_bytes())
        for key, value in [
            ("dtype", "<i2"),
            ("chunks", [128, 0, 128]),
            ("filters", [{"id": "delta"}]),
            ("dimension_separator", "../"),
        ]:
            with self.subTest(key=key):
                self.header.write_text(json.dumps({**meta, key: value}))
                with self.assertRaises(ValueError):
                    self.render("unsupported", keys_only=True)

    def test_no_ancestor_symlinks(self):
        alias = self.base / "alias"
        try:
            alias.symlink_to(self.base, target_is_directory=True)
        except OSError:
            self.skipTest("No symlink support")
        self.store = alias / "scan.zarr"
        with self.assertRaisesRegex(ValueError, "level-zero"):
            self.render("aliased", keys_only=True)

    def test_control_only_plan(self):
        """At this spacing the interior and outer offsets require more than the controls."""
        import test_depth_reference as reference

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference.extract_example(root)
            surface = root / "directed.tifxyz"
            folder = root / "project/ct.zarr"

            def render(name, subdivide, **kwargs):
                out = root / name
                r = d.run(
                    surface,
                    out,
                    store=folder,
                    offsets=reference.OFFSETS,
                    subdivide=subdivide,
                    **kwargs,
                )
                keys = set(
                    map(
                        tuple,
                        json.loads((out / "chunks.json").read_bytes())["required_zyx"],
                    )
                )
                return r, keys

            _, controls = render("controls", 1, keys_only=True)
            full, required = render("full", 78)
            self.assertLess(controls, required)
            self.assertEqual([len(controls), len(required)], [39, 60])
            for key in required - controls:
                (folder / ".".join(map(str, key))).unlink()
            sparse, _ = render("sparse", 78, allow_missing=True)
            after = tif.imread(root / "sparse/depth.tif")
            before = tif.imread(root / "full/depth.tif")
            kept = np.isfinite(after)
            self.assertEqual(
                sparse["vertices"]["outside_any"], full["vertices"]["outside_any"]
            )
            np.testing.assert_array_equal(after[kept], before[kept])
            self.assertEqual(
                int(np.sum(np.isfinite(before) & ~kept)),
                sparse["store"]["unavailable_samples"],
            )
            self.assertEqual(
                [layer["unavailable"] for layer in sparse["layers"]],
                [36921, 28527, 28337],
            )

    def test_compare_plate(self):
        self.assertEqual(
            zarr_plate.build(), (ROOT / "results/zarr/comparison.png").read_bytes()
        )


if __name__ == "__main__":
    unittest.main()
