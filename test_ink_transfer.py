"""Offline checks for PHerc0139 patches, exclusions, estimates and model files."""

from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from ink import MANIFEST, separate
from ink_benchmark import arrays, correlations, report
from ink_metrics import binary_metrics
from ink_overlap import check, decode
from ink_source_check import assemble
from ink_split import (
    METHODS,
    OUT,
    SEGMENTS,
    boxes,
    freeze,
    prior,
    read,
    sha,
    xyz_chunks,
)


class HeldOutStudy(TestCase):
    def test_disjoint_footprints(self):
        self.assertEqual(len(freeze()["files"]), 22)
        rows = read(OUT / "test.json")
        train = read(OUT / "train.json")
        old = MANIFEST["tiles"]
        self.assertEqual((len(rows), len(train)), (59, 161))
        self.assertEqual(sum(r["n_supervised"] for r in rows), 825681)
        self.assertEqual(sum(r["n_supervised"] for r in train), 1657542)
        self.assertTrue(all(separate(a, b) for a, b in combinations(rows, 2)))
        seen = prior()
        previous = {(r["segment"], *r["tile"]) for r in train + old}
        ct = set()
        for row in rows:
            hit = set(map(tuple, row["all_ct_chunks_zyx"]))
            self.assertTrue(hit and not hit & seen)
            seen |= hit
            ct |= hit
            origin = row["origin_rc"]
            native = {
                (row["segment"], *p) for p in boxes(origin, np.array(origin) + 127, 128)
            }
            self.assertFalse(native & previous)
            previous |= native
            self.assertTrue(all(separate(row, a) for a in train + old))
        self.assertEqual(len(ct), 1137)
        self.assertTrue(all(not xyz_chunks(a["lo"], a["hi"]) & ct for a in train))

    def test_native_mosaic_and_depth(self):
        ref = np.arange(28 * 256 * 256, dtype=np.uint32).reshape(28, 256, 256)
        ref = ((ref * 29 + ref // 256 * 41 + ref // 65536 * 53) % 251).astype("u1")
        tiles = {
            (i, j): ref[:, 128 * i : 128 * i + 128, 128 * j : 128 * j + 128]
            for i, j in np.ndindex(2, 2)
        }
        for r, c in [(0, 0), (16, 48), (112, 64), (128, 128)]:
            np.testing.assert_array_equal(
                assemble((r, c), tiles), ref[4:25, r : r + 128, c : c + 128]
            )
        record = read(OUT / "source-check.json")
        self.assertEqual(len(record["chunk_hashes"]), 198)
        self.assertEqual(len(record["sites"]), 59)
        for actual, planned in zip(
            record["sites"], read(OUT / "test.json"), strict=True
        ):
            self.assertEqual(actual["origin_rc"], planned["origin_rc"])
            self.assertGreater(actual["ncc"], 0.98)
            self.assertLess(actual["reversed_ncc"], 0.18)

    def test_transfer_metrics(self):
        expected = read(OUT / "summary.json")
        result = report(use_ridge=False)
        for name in ("cnn", "shifted"):
            self.assertEqual(result["panels"][name], expected["panels"][name])
        actual = result["panels"]["cnn"]
        self.assertEqual(actual["totals"]["n_positive"], 320632)
        self.assertEqual(actual["totals"]["n_ignored"], 140975)
        self.assertEqual(actual["methods"], read(OUT / "views/metrics.json")["methods"])
        self.assertEqual(result["full"], expected["full"])
        self.assertEqual(result["eight_or_more"], expected["eight_or_more"])
        for m in METHODS:
            for key in ("ct", "score"):
                np.testing.assert_allclose(
                    result["against_source"][m][key]["tiles"],
                    expected["against_source"][m][key]["tiles"],
                    atol=1e-10,
                    rtol=0,
                )
        for s, trained in actual["declared_training_segments"].items():
            self.assertEqual(set(trained), set(SEGMENTS) - {s})
        self.assertEqual(
            len(result["eight_or_more"]["smooth_minus_identity"]["ap"]["segments"]), 3
        )

    def test_weight_archives(self):
        pins = read(OUT / "models.json")
        self.assertEqual(
            set(pins), {f"{s}-{seed}.npz" for s in SEGMENTS for seed in (43, 137)}
        )
        for file, h in pins.items():
            path = OUT / "weights" / file
            self.assertEqual(sha(path), h)
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(z["b0.0.weight"].shape, (24, 17, 3, 3))
                self.assertEqual(z["up0.3.weight"].shape, (1, 24, 1, 1))
                self.assertTrue(all(np.isfinite(z[k]).all() for k in z.files))
                self.assertEqual(int(z["b0.1.num_batches_tracked"]), 900)

    @patch("requests.Session.request", side_effect=AssertionError("Offline test"))
    def test_mask_overlap_receipt(self, _):
        self.assertEqual(check(), dict(ink=191442, supervision=523928))
        with self.assertRaises(ValueError):
            decode(b"corrupt", "abcd")

    def test_constant_case_and_ignored_pixels(self):
        self.assertEqual(correlations(np.ones((2, 3)), np.ones((2, 3))), [None, None])
        data, scores = arrays(SEGMENTS[1], OUT / "scores")
        y = data["truth"]
        changed = scores["identity"].copy()
        changed[y < 0] = 1e4
        self.assertEqual(
            binary_metrics(y, changed), binary_metrics(y, scores["identity"])
        )
