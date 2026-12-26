"""CPU-only synthetic probes and optional reference checks on a public CT example."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch environment") from exc

import ink_orient as orient
import ink_reference as ref

CHECKPOINT = os.getenv("INK_REFERENCE_CHECKPOINT")
HERE = Path(__file__).resolve()
REAL = Path(ref.__file__).resolve().parent / "results/bridge/view-data/A-bicubic.npz"


def detector(batch_size=1):
    with patch.object(
        ref, "_load", return_value=dict.fromkeys(range(264), torch.zeros(()))
    ):
        return orient.Detector(HERE, batch_size=batch_size)


class Synthetic(unittest.TestCase):
    def test_reject_invalid_requests_before_forward(self):
        model = detector()
        x = np.ones((2, 21, 128, 128), "u1")
        with patch.object(ref, "_forward") as forward:
            for bad in (x[0], x[:0], x[:, :17], x[:, :, :-1], x.astype("i2"), None):
                with self.assertRaises(ValueError):
                    model.logits(bad)
            for ids in ((), [8], [1, 1], [True], [1.0], [-1], "01", None, {0, 1}):
                with self.assertRaises(ValueError):
                    model.logits(x, ids)
            x[1, 2:19] = 0
            with self.assertRaisesRegex(ValueError, "index 1"):
                model.logits(x)
            forward.assert_not_called()

    def test_bad_configuration(self):
        for size in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                orient.Detector(HERE, batch_size=size)
        with self.assertRaises(ValueError):
            orient.Detector(HERE, device="automatic")
        with self.assertRaises(ValueError):
            orient.Detector(None)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            orient.Detector(HERE)
        with (
            patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=""),
            self.assertRaisesRegex(RuntimeError, "CUBLAS_WORKSPACE_CONFIG"),
        ):
            orient.Detector(HERE, device="cuda")
        with (
            patch.dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8"),
            patch.object(torch.cuda, "is_available", return_value=False),
            self.assertRaisesRegex(RuntimeError, "unavailable"),
        ):
            orient.Detector(HERE, device="cuda")

    def test_inverse_order_subset_and_partial_batch(self):
        model = detector(2)
        x = np.random.default_rng(52).integers(
            0, 256, (3, 21, 128, 128), dtype=np.uint8
        )
        grid = np.arange(128 * 128, dtype="f4").reshape(128, 128)

        # A fixed asymmetric field reveals the inverse transform. A depth slice
        # reveals whether the input and output spatial operations cancel.
        def probe(a, weights):
            return a[:, 0, 3] + torch.from_numpy(grid)

        ids = (np.int64(7), 3, 4, 0, 5, 1, 6, 2)
        with patch.object(ref, "_forward", side_effect=probe) as forward:
            got = model.logits(x, ids)
            self.assertEqual(forward.call_count, 16)
            subset = model.logits(x, views=[1, 4])
        self.assertEqual(got.shape, (3, 8, 128, 128))
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_array_equal(subset, got[:, [5, 2]])
        plain = np.stack([ref.normalize17(t[2:19])[3] for t in x])
        for j, view in enumerate(ids):
            field = np.rot90(grid, -(0, 2, 1, 3)[view % 4])
            if view >= 4:
                field = field[:, ::-1]
            np.testing.assert_array_equal(got[:, j], plain + field)

    def test_nonfinite_output(self):
        model = detector()
        with (
            patch.object(
                ref, "_forward", return_value=torch.full((1, 128, 128), np.inf)
            ),
            self.assertRaisesRegex(ValueError, "Nonfinite"),
        ):
            model.logits(np.ones((1, 21, 128, 128), "u1"), [0])


@unittest.skipUnless(
    CHECKPOINT, "Set INK_REFERENCE_CHECKPOINT for pinned CPU inference"
)
class Reference(unittest.TestCase):
    def test_original_full_ensemble_and_individual_views(self):
        if REAL.is_file():
            with np.load(REAL, allow_pickle=False) as data:
                x = data["reference"]
        else:
            x = np.random.default_rng(77).integers(
                0, 256, (21, 128, 128), dtype=np.uint8
            )
        model = orient.Detector(CHECKPOINT)
        self.assertIs(model._weights, ref._load(Path(CHECKPOINT).resolve()))
        observed = model.logits(x[None])[0]
        # Separately transform the uint8 input and run the previous CPU API.
        for i, k in enumerate((0, 2, 1, 3, 0, 2, 1, 3)):
            a = x if i < 4 else x[:, :, ::-1]
            y = ref.score(
                np.rot90(a, k, axes=(1, 2)).copy(), checkpoint=CHECKPOINT, d4=False
            )
            back = np.rot90(y, -k)
            np.testing.assert_array_equal(observed[i], back if i < 4 else back[:, ::-1])
        mean = observed[[0, 2, 1, 3, 4, 6, 5, 7]].mean(axis=0, dtype="f8").astype("f4")
        np.testing.assert_array_equal(
            mean, ref.score(x, checkpoint=CHECKPOINT, d4=True)
        )


if __name__ == "__main__":
    unittest.main()
