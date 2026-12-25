"""Synthetic checks. Set EARLIER_CHECKPOINT to a local copy to test inference."""

import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import earlier_model as model
    from earlier_parity import examples


@unittest.skipIf(torch is None, "Optional CPU Torch environment")
class EarlierModelTests(unittest.TestCase):
    def test_strict_shape_and_dtype(self):
        for data in (
            np.zeros((1, 25, 64, 64), np.float32),
            np.zeros((1, 26, 64, 64), np.uint8),
            torch.ones((1, 26, 64, 64), dtype=torch.float64),
            np.zeros((0, 26, 64, 64), np.float32),
            np.full((1, 26, 64, 64), np.nan, np.float32),
        ):
            with self.assertRaisesRegex(ValueError, "finite float32"):
                model.score(data, "unused")

    def test_rejects_wrong_bytes_before_json(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "wrong.safetensors"
            p.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "little-endian"):
                model._weights(p)
            with (
                patch.object(model, "SIZE", p.stat().st_size),
                self.assertRaisesRegex(ValueError, "SHA-256"),
            ):
                model._weights(p)

    def test_rotary_axes(self):
        t, s = model._rotations(
            {
                "frame_rot_emb.inv_freqs": torch.arange(32, dtype=torch.float32) / 32,
                "image_rot_emb.scales": torch.linspace(0.1, 0.9, 16),
            }
        )
        np.testing.assert_array_equal(t[0][:, :32], t[0][:, 32:])
        np.testing.assert_array_equal(s[0][:, ::2], s[0][:, 1::2])
        np.testing.assert_array_equal(s[0][0, :32], s[0][1, :32])
        np.testing.assert_array_equal(s[0][0, 32:], s[0][4, 32:])
        # The upstream temporal layout can give adjacent components different
        # angles. Only the repeated spatial angles imply norm preservation.
        basis = torch.zeros(1, 26, 64)
        basis[..., 0] = 1
        pair = model._rotate(basis, t)
        torch.testing.assert_close(pair[0, :, 0], torch.ones(26))
        torch.testing.assert_close(pair[0, :, 1], torch.sin(torch.arange(26) / 32))
        q = torch.randn(2, 16, 64, generator=torch.Generator().manual_seed(2024))
        torch.testing.assert_close(
            torch.linalg.vector_norm(model._rotate(q, s), dim=-1),
            torch.linalg.vector_norm(q, dim=-1),
        )

    @unittest.skipUnless(
        os.environ.get("EARLIER_CHECKPOINT"), "Optional upstream checkpoint"
    )
    def test_upstream_fixture(self):
        path = Path(os.environ["EARLIER_CHECKPOINT"])
        data = json.loads(Path(__file__).with_name("earlier_parity.json").read_text())
        self.assertEqual(data["sha256"], model.SHA256)
        reference = np.asarray(data["reference_logits"], dtype=np.float32)
        self.assertEqual(
            hashlib.sha256(reference.tobytes()).hexdigest(),
            data["reference_logit_sha256"],
        )
        batch = examples()
        self.assertEqual(
            hashlib.sha256(batch.tobytes()).hexdigest(), data["input_sha256"]
        )
        output = model.score(batch, path)
        self.assertEqual(output.shape, (3, 4, 4))
        self.assertEqual(output.dtype, np.float32)
        np.testing.assert_allclose(output, reference, rtol=2e-5, atol=2e-5)
        single = model.score(torch.from_numpy(batch[1:2]), path)
        self.assertEqual(single.dtype, torch.float32)
        np.testing.assert_allclose(single.numpy(), reference[1:2], rtol=2e-5, atol=2e-5)
        rev = model.score(batch[::-1], path)
        np.testing.assert_allclose(rev, reference[::-1], rtol=2e-5, atol=2e-5)
