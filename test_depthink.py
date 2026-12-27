# SPDX-License-Identifier: MIT
"""Lossless depth-order checks, including wrong addresses and bad input files."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import depthink as di

try:
    import tifffile
except ImportError:
    tifffile = None


def permutations(n):
    a = np.arange(n)
    return [
        a,
        a[::-1],
        sorted(a, key=lambda x: str(x + 1)),
        np.random.default_rng(20261227).permutation(n),
        np.r_[a[::2], a[1::2]],
    ]


class Ordering(unittest.TestCase):
    def setUp(self):
        self.stack = np.random.default_rng(107).integers(
            0, 256, (21, 17, 25), dtype=np.uint8
        )
        self.mask = self.stack[1] > 33
        self.card = di.order_card(
            self.stack, valid=self.mask, depth_um=np.arange(-10, 11) * 8.86
        )
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return di.main([str(x) for x in args])

    def test_permutation(self):
        for n in [2, 9, 21, 62, 118, 256]:
            x = np.arange(n, dtype=np.uint8)[:, None, None] * np.ones(
                (n, 3, 5), dtype=np.uint8
            )
            c = di.order_card(x)
            for p in permutations(n):
                out, take, mask = di.restore(x[p], c)
                np.testing.assert_array_equal(out, x)
                self.assertIsNone(mask)
                self.assertEqual(take, list(np.argsort(p)))

    def test_mask_and_signed_depths_roundtrip(self):
        c = json.loads(json.dumps(self.card))
        self.assertEqual(c["depth_um"][0], -88.6)
        y, t, m = di.restore(self.stack[::-1], c)
        self.assertEqual(t, list(range(20, -1, -1)))
        np.testing.assert_array_equal(m, self.mask)
        self.assertFalse(np.shares_memory(y, self.stack))
        np.testing.assert_array_equal(y, self.stack)

    def test_historical_repair(self):
        supported = 0
        for name in "ABCD":
            x, c = di.example(name)
            for p in permutations(21):
                y, t, m = di.restore(x[p], c)
                self.assertEqual(t, list(np.argsort(p)))
                np.testing.assert_array_equal(y, x)
            supported += int(m.sum())
            self.assertEqual(int((~m).sum()), 62 if name == "D" else 0)
        self.assertEqual(supported, 65474)

    def test_wrong_site(self):
        x, _ = di.example("A")
        _, c = di.example("B")
        self.assertRaises(ValueError, di.restore, x, c)

    def test_changed_unsupported_pixel(self):
        x, c = di.example("D")
        r, k = np.argwhere(~di.decode(c))[0]
        x[0, r, k] ^= 1
        self.assertRaisesRegex(ValueError, "changed pixels", di.restore, x, c)

    def test_duplicate(self):
        x = self.stack.copy()
        x[1] = x[2]
        self.assertRaisesRegex(ValueError, "ambiguous", di.order_card, x)
        self.assertRaisesRegex(ValueError, "Duplicate", di.restore, x, self.card)

    def test_single_byte_and_bad_shape(self):
        x = self.stack.copy()
        x[20, 16, 24] ^= 1
        for v in (
            x,
            x[:-1],
            x[:, :, 1:],
            x.transpose(0, 2, 1),
            x.astype(float),
            x[0],
            x[None],
        ):
            self.assertRaises(ValueError, di.restore, v, self.card)

    def test_unusable(self):
        for s in ((1, 2, 3), (257, 1, 1), (2, 1, 0), (3, 5)):
            self.assertRaises(ValueError, di.order_card, np.zeros(s, np.uint8))
        self.assertRaises(ValueError, di.check_shape, [3, 100000, 100000])
        for m in (self.mask[:, 1:], self.mask.astype(np.uint8), self.mask & False):
            with self.assertRaises(ValueError):
                di.order_card(self.stack, valid=m)

    def test_invalid_card(self):
        for k, values in {
            "format": ["unknown", False],
            "shape": [[True, 17, 25], [21.0, 17, 25], [21, 25, 17]],
            "valid_bits": ["AA==", None, "!" * len(self.card["valid_bits"])],
            "valid_sha256": [None, "d" * 64],
            "planes": [
                self.card["planes"][::-1],
                self.card["planes"][:-1],
                ["f" * 64] * 21,
            ],
            "stack_sha256": ["a" * 64, "bad"],
            "depth_um": [[], [1.0] * 21, [False, *range(20)], [np.inf, *range(20)]],
        }.items():
            for v in values:
                with self.subTest(key=k, value=v), self.assertRaises(ValueError):
                    di.restore(self.stack, {**self.card, k: v})
        self.assertRaises(ValueError, di.restore, self.stack, {**self.card, "other": 1})

    def test_untrusted_mask_padding(self):
        import base64

        x = bytearray(base64.b64decode(self.card["valid_bits"]))
        x[-1] |= 1
        self.card["valid_bits"] = base64.b64encode(x).decode()
        self.assertRaises(ValueError, di.restore, self.stack, self.card)

    def test_repeated_key(self):
        p = self.dir / "a.json"
        p.write_text('{"format":"wrong","format":"papyrus-pages-1"}')
        self.assertRaises(ValueError, di.load_card, p)

    def test_record_replay(self):
        src, card, obs, out = (
            self.dir / f for f in ("trusted.npy", "card.json", "obs.npy", "out")
        )
        np.save(src, self.stack)
        np.save(obs, self.stack[::-1])
        original = obs.read_bytes()
        self.assertEqual(self.cli("record", src, card), 0)
        self.assertEqual(self.cli("restore", obs, card, out), 0)
        self.assertFalse((out / "valid.npy").exists())
        np.testing.assert_array_equal(
            np.load(out / "ordered.npy", allow_pickle=False), self.stack
        )
        self.assertEqual(original, obs.read_bytes())
        with self.assertRaises(SystemExit):
            self.cli("restore", obs, card, out)
        with self.assertRaises(SystemExit):
            self.cli("record", src, card)
        self.assertEqual(
            json.loads((out / "report.json").read_bytes())["status"], "restored"
        )

    def test_no_output(self):
        out = self.dir / "absent"
        x = self.stack.copy()
        x[0, 0, 0] ^= 1
        for v in (x, x[:-1], np.zeros_like(x)):
            self.assertRaises(ValueError, di.deliver, out, v, self.card)
            self.assertFalse(out.exists())

    def test_npy(self):
        path = self.dir / "x.npy"
        for version in ((1, 0), (2, 0)):
            with path.open("wb") as f:
                np.lib.format.write_array(f, self.stack, version=version)
            np.testing.assert_array_equal(di.load(path), self.stack)
        raw = path.read_bytes()
        for data in (raw[:-1], raw + b"x", b"0" * 45):
            path.write_bytes(data)
            self.assertRaises(ValueError, di.load, path)
        for v in (
            np.asfortranarray(self.stack),
            self.stack.astype("u2"),
            np.zeros((3, 5), dtype=object),
        ):
            np.save(path, v)
            self.assertRaises(ValueError, di.load, path)

    def test_ct_card(self):
        path = self.dir / "registered.npz"
        source, c = di.example("C")
        with np.load(di.ROOT / "reference/C.npz", allow_pickle=False) as a:
            raw = {k: a[k] for k in ("ct", "ct_valid", "origin_zyx", "xyz", "normals")}
        np.savez(
            path, **raw, valid=di.decode(c), voxel_um=9.362, depth_um=c["depth_um"]
        )
        card = self.dir / "new.json"
        self.cli("geometry", path, card)
        self.assertEqual(di.load_card(card), c)
        np.testing.assert_array_equal(di.restore(source, di.load_card(card))[0], source)
        raw["ct_valid"][:] = False
        np.savez(
            path, **raw, valid=di.decode(c), voxel_um=9.362, depth_um=c["depth_um"]
        )
        self.assertRaises(ValueError, di.from_geometry, path)

    @unittest.skipIf(tifffile is None, "TIFF support unavailable")
    def test_tiff(self):
        f = self.dir / "reverse.tif"
        tifffile.imwrite(f, self.stack[::-1], photometric="minisblack", metadata=None)
        out = self.dir / "new"
        r = di.deliver(out, di.load(f), self.card, tiff=True)
        np.testing.assert_array_equal(di.load(out / "ordered.tif"), self.stack)
        np.testing.assert_array_equal(tifffile.imread(out / "valid.tif"), self.mask)
        self.assertEqual(r["supported_rays"], self.mask.sum())
        for opts in (
            {"photometric": "miniswhite"},
            {"photometric": "minisblack", "extratags": [(274, "H", 1, 2, False)]},
        ):
            tifffile.imwrite(f, self.stack, metadata=None, **opts)
            self.assertRaises(ValueError, di.load, f)

    @unittest.skipIf(tifffile is None, "TIFF support unavailable")
    def test_demo_exports(self):
        out = self.dir / "example"
        self.cli("demo", "D", out, "--tiff")
        self.assertEqual(
            json.loads((out / "report.json").read_bytes())["unsupported_rays"], 62
        )
        x = di.load(out / "ordered.tif")
        np.testing.assert_array_equal(x, di.load(out / "received.tif")[::-1])
        np.testing.assert_array_equal(x, di.load(out / "ordered.npy"))


if __name__ == "__main__":
    unittest.main()
