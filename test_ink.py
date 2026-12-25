"""Offline checks of supervision semantics, disjoint folds and rendered geometry."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import google_crc32c
import numpy as np
from ink import (
    MANIFEST,
    METHODS,
    OUT,
    PLANES,
    SIZE,
    check_canvas,
    controls,
    digest,
    read_labels,
    sampling_points,
)
from ink_eval import (
    GROUPS,
    SITES,
    check_sites,
    evaluate,
    fit_ridge,
    fold_masks,
    predict,
    ranking,
    score,
)
from numcodecs import blosc


class InkTests(unittest.TestCase):
    def test_sharded_label_stream(self):
        # One stored block and one unallocated block, both cropped at the edges.
        cfg = {
            "chunk_shape": [512, 512],
            "index_location": "end",
            "codecs": [{"name": "bytes"}, {"name": "blosc"}],
            "index_codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "crc32c"},
            ],
        }
        metadata = {
            "shape": [17, 516],
            "dimension_names": ["y", "x"],
            "zarr_format": 3,
            "fill_value": 0,
            "data_type": "uint8",
            "chunk_grid": {"configuration": {"chunk_shape": [512, 1024]}},
            "codecs": [{"name": "sharding_indexed", "configuration": cfg}],
        }
        group = {
            "attributes": {
                "source_shape": [28, 17, 516],
                "source_plane": 14,
                "canvas_size": [17, 516],
            }
        }
        block = np.zeros((512, 512), np.uint8)
        block[3, 12] = 255
        payload = blosc.compress(block, b"zstd", 3)
        index = struct.pack("<QQQQ", 0, len(payload), 2**64 - 1, 2**64 - 1)
        stream = payload + index + struct.pack("<I", google_crc32c.value(index))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "0/c/0").mkdir(parents=True)
            (path / "zarr.json").write_text(json.dumps(group))
            (path / "0/zarr.json").write_text(json.dumps(metadata))
            obj = path / "0/c/0/0"
            obj.write_bytes(stream)
            mask = read_labels(path)
            self.assertEqual(mask.shape, (17, 516))
            self.assertEqual(np.argwhere(mask).tolist(), [[3, 12]])
            obj.write_bytes(stream[:-1] + bytes([stream[-1] ^ 1]))
            with self.assertRaises(ValueError):
                read_labels(path)

    def test_replay_real_example(self):
        with (
            np.load(OUT / "example.npz", allow_pickle=False) as example,
            np.load(OUT / "heldout.npz", allow_pickle=False) as archive,
        ):
            ident = str(example["segment"])
            self.assertEqual(ident, GROUPS[0])
            self.assertEqual(example["tile"].tolist(), SITES[0]["tile"])
            valid = example["supervision"]
            np.testing.assert_array_equal(
                example["ink"][valid], archive["labels"][0][valid]
            )
            for method in METHODS:
                actual = score(example[method], method, ident)
                np.testing.assert_allclose(
                    actual[valid], archive[method][0][valid], atol=1e-5
                )

    def test_historical_canvas(self):
        audit = json.loads((OUT / "audit.json").read_text())
        self.assertEqual(len(audit), 5)
        for item in audit:
            shape = tuple(item["canvas_shape"])
            check_canvas(item["grid_shape"], [0.05] * 2, (28, *shape), shape, shape)
            with self.assertRaises(ValueError):
                check_canvas(item["t2_shape"], [0.05] * 2, (28, *shape), shape, shape)
            source = item["source_render_check"]
            self.assertEqual(source["best_dy_dx"], [0, 0])
            self.assertGreater(source["full_stack_ncc"], 0.99)
            self.assertGreater(source["full_stack_ncc"], source["corner_ncc"])

    def test_planar_render(self):
        i, j = np.mgrid[:20, :20]
        grid = np.stack([20 * j, 20 * i, np.full_like(i, 200)], axis=2).astype(float)
        q, offset = controls(grid, (1, 0))
        p = sampling_points(q, offset)
        self.assertEqual(p.shape, (21, SIZE, SIZE, 3))
        np.testing.assert_allclose(p[:, 0, 0, 2], 200 - (PLANES - 13.5))
        np.testing.assert_allclose(p[10, 0, 0], [0.5, 128.5, 199.5])
        np.testing.assert_allclose(p[10, -1, -1], [127.5, 255.5, 199.5])
        grid[7, 4] = -1
        with self.assertRaises(ValueError):
            controls(grid, (1, 0))
        with self.assertRaises(ValueError):
            controls(grid, (-1, 0))

    def test_disjoint_boxes_and_folds(self):
        check_sites(SITES)
        invalid = deepcopy(SITES)
        invalid[0].update(lo=invalid[2]["lo"], hi=invalid[2]["hi"])
        with self.assertRaises(ValueError):
            check_sites(invalid)
        with np.load(OUT / "heldout.npz", allow_pickle=False) as z:
            keep = z["labels"] != 255
        models = json.loads((OUT / "models.json").read_text())["models"]
        for held in MANIFEST["segments"]:
            train, test = fold_masks(GROUPS, keep, held)
            self.assertEqual(test.sum(), 8)
            self.assertFalse(train[test].any())
            self.assertFalse(train[~keep].any())
            self.assertEqual(set(GROUPS[train.any(axis=(1, 2))]), set(GROUPS) - {held})
            for name in METHODS:
                self.assertEqual(models[name][held]["n_train"], int(train.sum()))

    def test_scoring_and_ties(self):
        y = np.array([True, False, True, False])
        self.assertEqual(ranking(y, [3, 2, 3, 2]), {"ap": 1.0, "auc": 1.0})
        self.assertEqual(ranking(y, [2, 2, 2, 2]), {"ap": 0.5, "auc": 0.5})
        self.assertAlmostEqual(ranking(y, [4, 3, 2, 1])["ap"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(ranking(y, [4, 3, 2, 1])["auc"], 0.75)
        self.assertEqual(ranking([0], [3]), {"ap": None, "auc": None})
        x = np.stack([y, np.ones_like(y)], axis=-1)
        model = fit_ridge(x, y)
        self.assertEqual(ranking(y, predict(x.T, model))["ap"], 1.0)
        with self.assertRaises(ValueError):
            ranking([0, 1], [0, np.nan])

    def test_archive_supervision(self):
        audits = json.loads((OUT / "audit.json").read_text())
        lookup = {(a["segment"], *t["tile"]): t for a in audits for t in a["tiles"]}
        with np.load(OUT / "heldout.npz", allow_pickle=False) as data:
            labels = data["labels"]
            for i, site in enumerate(SITES):
                item = lookup[site["segment"], *site["tile"]]
                self.assertEqual(
                    digest(labels[i] != 255), item["array_sha256"]["supervision"]
                )
                self.assertEqual(np.count_nonzero(labels[i] == 1), item["positive"])
            for m in METHODS:
                score = data[m]
                self.assertEqual(score.shape, labels.shape)
                self.assertTrue(np.isfinite(score).all())
                self.assertEqual(np.count_nonzero(score[labels == 255]), 0)

    def test_archived_scores(self):
        self.assertEqual(evaluate(), json.loads((OUT / "scores.json").read_text()))


if __name__ == "__main__":
    unittest.main()
