# SPDX-License-Identifier: MIT
"""Native score checks with synthetic targets, no CT, model or network."""

from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from nine_overlap import windows
import native_eval as e


def encoded(a, **options):
    stream = io.BytesIO()
    options = {"tile": (128, 128), "compression": "lzw", "metadata": None, **options}
    tifffile.imwrite(stream, a, **options)
    return stream.getvalue()


class NativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.origins, cls.valid, cls.count = e.layout()
        cls.loc = e.address(cls.origins)

    def test_counts_from_independent_quadrants(self):
        count = np.zeros_like(self.count)
        for group in windows(self.origins).values():
            for i, r, c in group:
                count[i, r : r + 64, c : c + 64] += 1
        np.testing.assert_array_equal(self.count, count)
        self.assertTrue(self.valid.all())
        self.assertEqual(
            np.bincount(count.ravel()).tolist(), [0, 45056, 237568, 12288, 393216]
        )
        self.assertEqual(self.loc[0], (0, 0, 0))
        self.assertEqual(self.loc[17], (1, 0, 0))
        self.assertEqual(self.loc[-1], (1, 768, 256))
        for bad in [
            (3072, True),
            (3072, 6912.0),
            (3073, 6912),
            (0, 0),
            self.origins[-1],
        ]:
            with self.subTest(origin=bad), self.assertRaises(ValueError):
                e.address([bad, *self.origins[1:]])

    def test_old_bytes_and_pack(self):
        scores = e.prior_maps(self.origins)
        arrays = {"origins": np.asarray(self.origins, dtype="<i4"), **scores}
        raw = e.pack(arrays)
        self.assertEqual(raw, e.pack(dict(reversed(list(arrays.items())))))
        with np.load(io.BytesIO(raw), allow_pickle=False) as rebuilt:
            self.assertEqual(rebuilt.files, ["origins", "mirror", "weave"])
            for key, a in arrays.items():
                np.testing.assert_array_equal(rebuilt[key], a, strict=True)
        with self.assertRaises(ValueError):
            e.prior_maps(self.origins[::-1])
        with (
            patch.object(e, "PRIOR_SHA", "0" * 64),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            e.prior_maps(self.origins)
        with (
            patch.object(
                e,
                "from_predictions",
                return_value={**arrays, "mirror": 255 - scores["mirror"]},
            ),
            self.assertRaisesRegex(ValueError, "Different old"),
        ):
            e.prior_maps(self.origins, Path("comparison"))

    def test_byte_truncation(self):
        exact = np.float32(86) / np.float32(255)
        below = np.nextafter(exact, np.float32(0))
        np.testing.assert_array_equal(
            e.quantize(np.array([0, below, exact, 0.5, 1], "f4")), [0, 85, 86, 127, 255]
        )
        for bad in (
            np.array([0.5]),
            np.array([np.nan], "f4"),
            np.array([-1], "f4"),
            np.array([2], "f4"),
            np.ma.array([0.5], dtype="f4", mask=True),
        ):
            with self.assertRaises(ValueError):
                e.quantize(bad)

    def test_ties_and_missing_classes(self):
        audit = {"max_error": 0.0, "numeric": 0, "null": 0}
        y = np.array([1, 0, 0, 1], bool)
        scores = np.array([255, 255, 128, 0], np.uint8)
        # The two positives enter tied blocks at precisions 1/2 and 2/4.
        # One win and one tie out of four positive-negative pairs.
        self.assertEqual(e.ranking(y, scores, audit), {"ap": 0.5, "auroc": 0.375})
        self.assertEqual(e.ranking(y, scores * 0, audit), {"ap": 0.5, "auroc": 0.5})
        for index in ([0, 3], [1, 2], []):
            self.assertEqual(
                e.ranking(y[index], scores[index], audit), {"ap": None, "auroc": None}
            )
        self.assertEqual(audit, {"max_error": 0.0, "numeric": 4, "null": 6})

    def test_tiff_validation(self):
        a = np.zeros((128, 256), np.uint8)
        for raw in (
            encoded(a.astype("u2")),
            encoded(a, compression=None),
            encoded(a, tile=None),
            encoded(a, extratags=[(274, "H", 1, 4, False)]),
            encoded(a.T),
        ):
            with self.assertRaises(ValueError):
                e.decode(raw, a.shape)

    def test_global_crop_and_digest_before_marks(self):
        # Unused pixels in both rectangles have unrelated values.
        rng = np.random.default_rng(840)
        expected = {}
        pins = {}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "inputs.json").write_bytes((e.ROOT / "inputs.json").read_bytes())
            for m in e.MODES:
                fields = rng.integers(0, 256, size=e.SHAPE, dtype=np.uint8)
                expected[m] = fields
                for k, (y, x, h, w) in enumerate(e.AREAS):
                    canvas = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
                    for (r, c), field in zip(self.origins, fields, strict=True):
                        if y <= r < y + h and x <= c < x + w:
                            canvas[r - y : r - y + 128, c - x : c - x + 128] = field
                    name = f"{m}-area{k + 1}.tif"
                    raw = encoded(canvas)
                    pins[name] = sha256(raw).hexdigest()
                    (root / name).write_bytes(raw)
                    sidecar = name + ".roi.json"
                    (root / sidecar).write_bytes((e.ROOT / sidecar).read_bytes())
            with patch.dict(e.TIFF_PINS, pins):
                got, files = e.read_native(root, self.loc)
                self.assertEqual(len(files), 4)
                for m in e.MODES:
                    np.testing.assert_array_equal(got[m], expected[m])
                (root / "mirror-area1.tif").write_bytes(b"corrupt")
                with (
                    patch.object(e, "ROOT", root),
                    patch.object(e, "prior_maps", return_value=expected),
                    patch.object(e, "targets") as read_marks,
                    self.assertRaisesRegex(ValueError, "SHA-256"),
                ):
                    e.run(root)
                read_marks.assert_not_called()

    def test_replay_uses_global_origin_and_checks_unscored_bytes(self):
        reference, receipt = e.read_native(e.ROOT, self.loc)
        published = json.loads((e.ROOT / "metrics.json").read_bytes())
        self.assertEqual(receipt, published["files"])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in e.TIFF_PINS:
                sidecar = name + ".roi.json"
                info = json.loads((e.ROOT / sidecar).read_bytes())
                info["input"] = "/other/location/" + Path(info["input"]).name
                (folder / sidecar).write_text(json.dumps(info))
                raster = e.decode(
                    (e.ROOT / name).read_bytes(), tuple(receipt[name]["shape"])
                )
                if name == "mirror-area1.tif":
                    # Bottom-right field of rectangle one was never evaluated.
                    raster[-1, -1] ^= np.uint8(1)
                (folder / name).write_bytes(encoded(raster))
            got, files = e.read_native(e.ROOT, self.loc, replay=folder)
            for m in e.MODES:
                np.testing.assert_array_equal(got[m], reference[m])
            changed = files["mirror-area1.tif"]["vs_published"]
            self.assertEqual(
                (changed["n"], changed["one_byte"], changed["max_abs"]),
                (768 * 384, 1, 1),
            )
            with self.assertRaisesRegex(ValueError, "Different pixels"):
                e.verify({**published, "files": files})
            path = folder / "mirror-area1.tif.roi.json"
            info = json.loads(path.read_bytes())
            info["roi_row_start_stop_col_start_stop"][0] += 1
            path.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "geometry"):
                e.read_native(e.ROOT, self.loc, replay=folder)

    def test_common_support_and_field_decisions(self):
        y = np.zeros(e.SHAPE, bool)
        y[:, :, 64:] = True
        y[0] = True
        y[1] = False
        mask = np.ones_like(y)
        mask[4, 64:, 80:] = False
        mirror = np.full(e.SHAPE, 127, np.uint8)
        weave = y.astype(np.uint8) * 255
        mirror[2] = weave[2]
        weave[2] = 255 - weave[2]
        weave[3] = 127
        prior = {"mirror": mirror, "weave": weave}
        new = {k: a.copy() for k, a in prior.items()}
        # A change at an eligible boundary on a one-class field. A one-byte
        # difference outside support must still reach the geometry audit.
        new["mirror"][0, 0, 0] = 220
        self.assertEqual(self.count[4, 80, 80], 4)
        new["mirror"][4, 80, 80] = 126
        data = e.evaluate(self.origins, y, mask, self.count, prior, new)
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertEqual(data["pooled"]["n"], int(mask.sum()))
        self.assertEqual(data["pooled"]["positives"], int(y[mask].sum()))
        for key in e.METRICS:
            within = data["within"]["native"][key]
            self.assertEqual(
                [within[k] for k in ("mixed", "wins", "ties", "losses")], [40, 38, 1, 1]
            )
            self.assertIsNone(data["fields"][0]["native"]["mirror"][key])
        self.assertEqual(data["byte_comparison"]["count4"]["mirror"]["one_byte"], 0)
        self.assertEqual(data["byte_comparison"]["count_lt4"]["mirror"]["max_abs"], 93)
        self.assertEqual(
            data["shared_differences"],
            [
                {
                    "mode": "mirror",
                    "rc": [3280, 7120],
                    "prior": 127,
                    "native": 126,
                    "eligible": False,
                }
            ],
        )
        new["mirror"][4, 80, 80] = 125
        with self.assertRaisesRegex(ValueError, "exceeds one"):
            e.evaluate(self.origins, y, mask, self.count, prior, new)
        new["mirror"][self.count == 4] = 125
        replay = e.evaluate(self.origins, y, mask, self.count, prior, new, replay=True)
        self.assertFalse(replay["audit"]["all_unchanged_context_within_one_byte"])
        self.assertEqual(len(replay["shared_differences"]), 16)
        self.assertGreater(
            replay["byte_comparison"]["count4"]["mirror"]["over_one"], 16
        )

    def test_invalid_fields_or_disconnected_support(self):
        data = {m: np.zeros(e.SHAPE, np.uint8) for m in e.MODES}
        split = self.valid.copy()
        split[0, 0, 1] = split[0, 1, 0] = False
        for support, count, maps in [
            (self.valid, self.count - 1, data),
            (self.valid, self.count, {"mirror": data["mirror"]}),
            (self.valid, self.count, {k: x.astype(float) for k, x in data.items()}),
            (split, self.count, data),
        ]:
            with self.assertRaises(ValueError):
                e.evaluate(self.origins, self.valid, support, count, data, maps)


if __name__ == "__main__":
    unittest.main()
