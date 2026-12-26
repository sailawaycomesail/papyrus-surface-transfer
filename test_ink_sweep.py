"""Offline full-canvas and subcrop checks. The optional detector test runs on CPU."""

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

import ink_sweep as sweep
from continuous_blend import merge
from sweep_views import MODES, views


def write(path, data):
    tifffile.imwrite(path, data, photometric="minisblack", metadata=None)


def sigmoid(a):
    return 1 / (1 + np.exp(-a))


def taper():
    h = np.hanning(128)
    return np.maximum(0.001, np.outer(h, h) / h.max() ** 2).astype("f4")


class Probe:
    """A deliberately batch-slot and context-sensitive predictor."""

    def __init__(self):
        self.calls = []

    def logits(self, x, views):
        self.calls.append((views, len(x)))
        center = x[:, 10].astype("f4") / 80
        corner = x[:, 4, 17, 26].astype("f4") / 60
        shifts = (np.arange(len(x), dtype="f4") - len(x)) + corner
        levels = np.asarray(views, dtype="f4") - 3
        return (
            center[:, None] + shifts[:, None, None, None] + levels[None, :, None, None]
        )


class Sweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = np.random.default_rng(72).integers(
            1, 256, (21, 263, 331), dtype="u1"
        )
        cls.stack[2:19, 197:203, 208:221] = 0
        cls.mask = np.ones(cls.stack.shape[1:], bool)
        cls.mask[:128, :192] = False
        cls.mask[154:167, 146:252] = False
        cls.taper = taper()

    def synthetic(self, mode, roi, batch_size):
        valid, batches, info = sweep.prepare(
            self.stack, self.mask, roi=roi, batch_size=batch_size, mode=mode
        )
        probe = Probe()
        actual = sweep.combine(
            self.stack, valid, batches, info["roi"], self.taper, probe, sigmoid
        )
        self.assertEqual(
            sum(n * len(v) for v, n in probe.calls), info["forward_passes"]
        )
        self.assertEqual(sum(len(v) for v, n in probe.calls), info["batched_calls"])
        self.assertEqual(
            sum(n for v, n in probe.calls), info["windows"] + info["batch_companions"]
        )
        return actual, info

    def test_global_ordinals_skips_end_flush_and_blend(self):
        rows, cols = (0, 64, 128, 135), (0, 64, 128, 192, 203)
        expected = self.mask & np.any(self.stack[2:19], axis=0)
        for mode in MODES:
            ok, batches, info = sweep.prepare(self.stack, self.mask, mode=mode)
            np.testing.assert_array_equal(ok, expected)
            self.assertEqual(info["global_grid_rc"], [4, 5])
            self.assertEqual(info["global_blank_windows_skipped"], 2)
            self.assertEqual(info["windows"], 18)
            origins = []
            fields = []
            chosen = []
            for i, r in enumerate(rows):
                for j, c in enumerate(cols):
                    gate = expected[r : r + 128, c : c + 128]
                    if not gate.any():
                        continue
                    origins.append((r, c))
                    ids = views(mode, i, j)
                    chosen.append((ids, [(r, c)]))
                    tile = self.stack[:, r : r + 128, c : c + 128] * gate
                    predictions = Probe().logits(tile[None], ids)
                    fields.append(sigmoid(predictions[0]).mean(axis=0))
            self.assertEqual(batches, chosen)
            oracle = merge((0, 0), expected, origins, np.stack(fields), self.taper)
            got, _ = self.synthetic(mode, None, 1)
            np.testing.assert_array_equal(got["score"], oracle["score"])
            np.testing.assert_array_equal(got["coverage"], oracle["count"])
            np.testing.assert_array_equal(got["valid"], expected)

    def test_roi_is_exact_for_all_modes_and_groupings(self):
        regions = [(67, 99, 133, 119), (262, 330, 1, 1), (0, 0, 7, 7)]
        for mode in MODES:
            for size in (1, 2, 4):
                full, _ = self.synthetic(mode, None, size)
                for r, c, h, w in regions:
                    cropped, receipt = self.synthetic(mode, (r, c, h, w), size)
                    self.assertEqual(receipt["roi"], [r, c, h, w])
                    for name, a in full.items():
                        np.testing.assert_array_equal(
                            cropped[name], a[r : r + h, c : c + w]
                        )
        _, plan = self.synthetic("full", (129, 0, 1, 1), 4)
        self.assertGreater(plan["batch_companions"], 0)
        self.assertGreater(plan["global_active_outside_roi"], 0)

    def test_unsupported_and_bad_inputs(self):
        for roi in (
            (0, 0, 5),
            (-1, 0, 5, 1),
            (0, 0, 0, 5),
            (1, 1, 263, 5),
            (0, 1, 1, 331),
            (0, 0, True, 1),
        ):
            with self.assertRaises(ValueError):
                sweep.prepare(self.stack, roi=roi)
        for args in (
            {"mode": "other"},
            {"device": "auto"},
            {"batch_size": True},
            {"batch_size": 3},
        ):
            with self.assertRaises(ValueError):
                sweep.prepare(self.stack, **args)
        with self.assertRaises(ValueError):
            sweep.prepare(self.stack, np.zeros_like(self.mask))
        ok, jobs, report = sweep.prepare(self.stack, mode="pair")
        with (
            patch.object(
                Probe, "logits", return_value=np.full((1, 2, 128, 128), np.nan, "f4")
            ),
            self.assertRaises(ValueError),
        ):
            sweep.combine(
                self.stack, ok, jobs, report["roi"], self.taper, Probe(), sigmoid
            )

    def test_tiff_plan_without_torch_and_export(self):
        with TemporaryDirectory() as d:
            source = Path(d) / "input.tif"
            mask = Path(d) / "mask.tif"
            out = Path(d) / "new"
            write(source, self.stack)
            write(mask, self.mask.astype("u1") * 255)
            with patch.dict(
                sys.modules, {"torch": None, "ink_orient": None, "continuous_cpu": None}
            ):
                plan = sweep.run(
                    source, valid_path=mask, roi=[166, 1, 5, 2], device="cuda"
                )
            self.assertEqual(plan["mode"], "full")
            self.assertNotIn(d, json.dumps(plan))
            self.assertFalse(out.exists())
            data, _ = self.synthetic("full", plan["roi"], 1)
            record = sweep.save(out, data, plan)
            self.assertEqual(json.loads((out / "sweep.json").read_bytes()), record)
            for key, a in data.items():
                t = tifffile.imread(out / (key + ".tif"))
                np.testing.assert_array_equal(t, a)
                self.assertEqual(
                    record["outputs"][key + ".tif"]["array_sha256"], sweep.digest(t)
                )
            with self.assertRaises(ValueError):
                sweep.run(source, out)
            link = Path(d) / "dangling"
            try:
                link.symlink_to(Path(d) / "missing", target_is_directory=True)
            except OSError:
                return
            with self.assertRaises(ValueError):
                sweep.save(link, data, plan)
            self.assertTrue(link.is_symlink())

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and os.getenv("INK_REFERENCE_CHECKPOINT"),
        "Set INK_REFERENCE_CHECKPOINT in a PyTorch CPU environment",
    )
    def test_pinned_cpu_exact_partial_batch_roi(self):
        import ink_reference as ref

        path = (
            Path(ref.__file__).resolve().parent
            / "results/bridge/view-data/A-bicubic.npz"
        )
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                stack = np.tile(data["reference"], (1, 2, 2))[:, :197, :208]
        else:
            stack = self.stack[:, :197, :208]
        with TemporaryDirectory() as d:
            src = Path(d) / "source.tif"
            write(src, stack)
            opts = {
                "mode": "cycle",
                "checkpoint": os.environ["INK_REFERENCE_CHECKPOINT"],
                "batch_size": 2,
            }
            full, crop = Path(d) / "full", Path(d) / "crop"
            sweep.run(src, full, **opts)
            report = sweep.run(src, crop, roi=[188, 197, 9, 11], **opts)
            self.assertEqual(report["windows"], 2)
            self.assertEqual(report["batch_companions"], 2)
            for entry in ("score.tif", "valid.tif", "coverage.tif"):
                np.testing.assert_array_equal(
                    tifffile.imread(crop / entry),
                    tifffile.imread(full / entry)[188:, 197:],
                )
            self.assertNotIn(d, json.dumps(report))


if __name__ == "__main__":
    unittest.main()
