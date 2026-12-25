"""Offline checks for the standalone continuous-score viewer."""

import base64
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from continuous_view import KEYS, ROOT, SCORES, build, check_arrays, encode, read_maps


def unpack(data, key, shape):
    raw = base64.b64decode(data, validate=True)
    if key == "support":
        return (
            np.unpackbits(
                np.frombuffer(raw, dtype="u1"),
                count=int(np.prod(shape)),
                bitorder="little",
            )
            .reshape(shape)
            .astype(bool)
        )
    return np.frombuffer(raw, dtype="u1" if key == "ct" else "<f4").reshape(shape)


def example(shape=(128, 128)):
    y, x = np.indices(shape)
    support = (x + y) % 9 != 0
    arrays = {"ct": (x + y).astype("u1"), "support": support}
    for k, scale in zip(SCORES, (1, 0.75, 0.5), strict=True):
        values = np.where(support, scale * x / max(1, shape[1] - 1), np.nan)
        arrays[k] = values.astype("f4")
    return arrays


def fixture(folder):
    src = example()
    target = folder / "test-area.npz"
    np.savez_compressed(target, **src)
    entry = {
        "case": "w016",
        "id": "test-area",
        "group": "fresh",
        "origin_rc": [960, 1600],
        "shape_rc": [128, 128],
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    (folder / "index.json").write_text(json.dumps([entry]))
    return entry, src


def local_fixture(folder, shape):
    """A rectangular local export with a masked pixel at the origin."""
    src = example(shape)
    target = folder / "local.npz"
    np.savez_compressed(target, **src)
    entry = {
        "case": "46527",
        "id": "local",
        "group": "local",
        "origin_rc": [135, 1280],
        "shape_rc": list(shape),
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    (folder / "index.json").write_text(json.dumps([entry]))
    return entry, src


class SyntheticChecks(unittest.TestCase):
    def test_local_maps(self):
        for shape in [(1, 1), (1, 1024), (1024, 1), (73, 197), (231, 57), (1024, 1024)]:
            with self.subTest(shape=shape), TemporaryDirectory() as tmp:
                root = Path(tmp)
                row, original = local_fixture(root, shape)
                (record,) = read_maps(root)
                self.assertEqual(record["group"], "local")
                for key in KEYS:
                    recovered = unpack(record["arrays"][key], key, shape)
                    self.assertEqual(recovered.tobytes(), original[key].tobytes())
                html = build(root)
                self.assertIn(b"Local export", html)
                self.assertNotIn(b"--published", html)
                self.assertNotIn(b"These areas have no ink annotations.", html)
                (root / "index.json").write_text(
                    json.dumps([row, row | {"id": "other"}])
                )
                with self.assertRaisesRegex(ValueError, "local"):
                    build(root)

    def test_raw_and_bitpacked_values(self):
        # Include a non-byte-aligned mask and a noncontiguous float32 array.
        for key, a in example().items():
            b = a[1:6, 1:8].T
            result = unpack(encode(b), key, b.shape)
            self.assertEqual(result.tobytes(), b.tobytes())

    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            item, original = fixture(root)
            (record,) = read_maps(root)
            self.assertEqual(record["origin"], item["origin_rc"])
            self.assertEqual(record["supported"], original["support"].sum())
            for key in KEYS:
                a = unpack(record["arrays"][key], key, item["shape_rc"])
                self.assertEqual(a.tobytes(), original[key].tobytes())
            html = build(root)
            self.assertEqual(html, build(root))
            self.assertIn(b"default-src 'none'", html)
            self.assertNotIn(b"/*PATCHES*/", html)
            self.assertNotIn(b"<script src=", html)
            self.assertNotIn(b"<img src=", html)

    def test_reject_corruption_or_wrong_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row, _ = fixture(root)
            for change in [
                {"id": "../other"},
                {"origin_rc": [-1, 0]},
                {"origin_rc": [7020, 100]},
                {"case": "unknown"},
                {"group": "other"},
                {"group": "local"},
                {"id": "local"},
                {"shape_rc": [256, 256]},
                {"sha256": "0" * 64},
            ]:
                with self.subTest(change=change):
                    (root / "index.json").write_text(json.dumps([row | change]))
                    with self.assertRaises(ValueError):
                        read_maps(root)
            (root / "index.json").write_text(json.dumps([row, row]))
            with self.assertRaisesRegex(ValueError, "repeated"):
                read_maps(root)

    def test_invalid_masks_and_scores(self):
        for k, y, x, value in [
            ("spread", 0, 1, 0.51),
            ("isolated", 0, 1, np.nan),
            ("blended", 0, 1, np.inf),
            ("blended", 0, 1, -0.01),
            ("blended", 0, 1, 1.01),
            ("isolated", 0, 0, 0),
        ]:
            data = example()
            data[k][y, x] = value
            with self.subTest(k=k, value=value), self.assertRaises(ValueError):
                check_arrays(data, (128, 128))
        for key in KEYS:
            data = example()
            data[key] = data[key].astype("f8")
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_arrays(data, (128, 128))
        with self.assertRaises(ValueError):
            check_arrays({**example(), "unlisted": np.ones(1)}, (128, 128))


class PublishedMaps(unittest.TestCase):
    def test_release(self):
        records = read_maps()
        self.assertCountEqual(
            [(r["case"], r["group"], r["shape"]) for r in records],
            [("w016", "reserved", [512, 512])] * 2
            + [("w016", "fresh", [128, 128])] * 2
            + [("46527", "reserved", [256, 256])],
        )
        for r in records:
            if r["group"] == "fresh":
                self.assertEqual([x % 128 for x in r["origin"]], [64, 64])
            with np.load(ROOT / (r["id"] + ".npz"), allow_pickle=False) as z:
                self.assertEqual(set(r["arrays"]), set(KEYS))
                for k in KEYS:
                    a = unpack(r["arrays"][k], k, r["shape"])
                    self.assertEqual(a.tobytes(), z[k].tobytes())
        html = build()
        self.assertLess(len(html), 15_000_000)
        self.assertEqual(html, (ROOT / "review.html").read_bytes())


if __name__ == "__main__":
    unittest.main()
