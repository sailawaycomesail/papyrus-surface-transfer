# SPDX-License-Identifier: MIT
"""Synthetic offline checks of the two display formats and metric handoff."""

import json
import tempfile
import unittest
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import ink_gallery as gallery
import numpy as np
from ink_metrics import evaluate, report_bytes
from PIL import Image


def example(n=2):
    y, x = np.indices((128, 128))
    truth = np.stack(
        [np.where(y < 15, -1, ((x + 8 * i) % 64 < 26).astype(int)) for i in range(n)]
    ).astype(np.int8)
    d = {
        "truth": truth,
        "origin_rc": np.array([[256, 128 * (n - i)] for i in range(n)], np.int32),
    }
    for k, m in enumerate(gallery.METHODS):
        d[m] = np.stack([np.cos((x + 11 * i + k) / 14) * 3 for i in range(n)]).astype(
            np.float32
        )
        d["display_" + m] = np.stack([(x + y + k + i) % 256 for i in range(n)]).astype(
            np.uint8
        )
    return d


class Panel(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.seg = gallery.SEGMENTS[0]
        self.data = {
            s: example(1 if i == 1 else 2) for i, s in enumerate(gallery.SEGMENTS)
        }
        for s, d in self.data.items():
            np.savez(self.root / (s + ".npz"), **d)

    def change(self, **edits):
        np.savez(self.root / (self.seg + ".npz"), **(self.data[self.seg] | edits))

    def test_scale_and_mask(self):
        x = np.array([-np.inf, -100, -1, 0, 1, 100, np.inf, np.nan], np.float32)
        np.testing.assert_array_equal(
            gallery.shade(x), [255, 0, 68, 127, 186, 254, 255, 255]
        )
        self.assertEqual(gallery.fmt(None), "—")
        d = self.data[self.seg]
        truth = gallery.planes(d, 0)[:, :128]
        self.assertTrue(np.all(truth[:15] == 2))
        self.assertEqual(set(np.unique(truth)), {0, 1, 2})

    @patch("socket.socket.connect", side_effect=AssertionError("network access"))
    def test_outputs_and_full_rank_precision(self, _):
        baseline = self.data[self.seg]["identity"]
        # Float32 differences survive evaluation even when the display quantizes them away.
        self.change(smooth=baseline * 1e-5)
        self.data[self.seg]["smooth"] = baseline * 1e-5
        root = self.root / "out"
        out = gallery.generate(self.root, root)
        expected = evaluate(
            {s: d["truth"] for s, d in self.data.items()},
            {m: {s: d[m] for s, d in self.data.items()} for m in gallery.METHODS},
            baseline="identity",
            tile_ids={s: d["origin_rc"].tolist() for s, d in self.data.items()},
            expected_segments=gallery.SEGMENTS,
        )
        self.assertEqual(out, expected)
        self.assertEqual((root / "metrics.json").read_bytes(), report_bytes(expected))
        self.assertEqual(out["totals"]["n_tiles"], 9)
        text = (root / "index.html").read_text()
        payload = json.loads(
            text.split("const data=", 1)[1].split(";\nconst report=", 1)[0]
        )
        self.assertEqual(payload["report"], expected)
        self.assertEqual(list(payload["methods"]), list(gallery.METHODS))
        with Image.open(root / "summary.png") as image:
            self.assertEqual(image.size, (1660, 1760))
            # Explicitly verify the first unsorted tile's annotation and all five maps.
            row = self.data[self.seg]
            for j, m in enumerate(gallery.METHODS):
                x = 368 + 193 * (j + 2) - 89
                patch = image.crop((x, 488, x + 178, 488 + 178))
                ref = Image.fromarray(gallery.LUT[gallery.shade(row[m][0])]).resize(
                    (178, 178), Image.Resampling.NEAREST
                )
                np.testing.assert_array_equal(np.asarray(patch), np.asarray(ref))
        for s, tiles in payload["tiles"].items():
            self.assertEqual(len(tiles), len(self.data[s]["truth"]))
            for i, b64 in enumerate(tiles):
                with Image.open(BytesIO(b64decode(b64))) as img:
                    planes = np.split(np.asarray(img), 11, axis=1)
                np.testing.assert_array_equal(
                    planes[0],
                    np.where(self.data[s]["truth"][i] < 0, 2, self.data[s]["truth"][i]),
                )
                for j, m in enumerate(gallery.METHODS):
                    np.testing.assert_array_equal(
                        planes[1 + 2 * j], self.data[s]["display_" + m][i]
                    )
                    np.testing.assert_array_equal(
                        planes[2 + 2 * j], gallery.shade(self.data[s][m][i])
                    )
        gallery.generate(self.root, root, verify=True)
        (root / "summary.png").write_bytes(b"prior")
        for verify in (False, True):
            with self.assertRaises(ValueError):
                gallery.generate(self.root, root, verify=verify)
        self.assertEqual((root / "summary.png").read_bytes(), b"prior")

    def test_incomplete_metrics(self):
        case = self.data[self.seg]
        truth = case["truth"].copy()
        truth[0].fill(-1)
        truth[1].fill(1)
        logits = case["native"].copy()
        logits[:, 1, 2] = np.nan
        self.change(truth=truth, native=logits)
        report, data = gallery.read_panel(self.root)
        native = report["methods"]["native"]
        self.assertEqual(native["n_missing"], 1)
        self.assertEqual(
            native["segments"][self.seg]["tiles"][0]["status"], "no_supervision"
        )
        self.assertEqual(
            report["methods"]["identity"]["segments"][self.seg]["status"],
            "single_class",
        )
        self.assertIsNone(report["comparisons"]["native"]["macro"]["ap"])
        self.assertTrue(gallery.summary_png(report, data).startswith(b"\x89PNG"))
        self.assertNotIn(
            b"NaN", gallery.gallery_html(report, data).split(b'"tiles":{"2025', 1)[0]
        )

    def test_schema_and_roster(self):
        for bad in (
            {"truth": np.zeros((2, 128, 128), np.uint8)},
            {"smooth": np.zeros((2, 128, 128), float)},
            {"origin_rc": [[0, 0], [0, 0]]},
            {"origin_rc": [[0, 0], [1, -2]]},
            {"display_axial": np.zeros((2, 128, 128), np.int32)},
            {"display_native": np.zeros((1, 128, 128), np.uint8)},
        ):
            self.change(**bad)
            with self.assertRaises(ValueError):
                gallery.read_panel(self.root)
        with self.assertRaises(ValueError):
            gallery.read_panel(self.root, [self.seg] * 5)
        with self.assertRaises(ValueError):
            gallery.read_panel(self.root, ["../x", *gallery.SEGMENTS[1:]])
        (self.root / (self.seg + ".npz")).unlink()
        with self.assertRaises(FileNotFoundError):
            gallery.read_panel(self.root)
