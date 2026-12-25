# SPDX-License-Identifier: MIT
"""An independent module implementation, synthetic probes and file-integrity checks."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional inference environment") from exc

import ink_reference as ref


def block(in_width, out_width, stride=1, *, activate=True, kernel=3):
    ops = [
        nn.Conv2d(
            in_width,
            out_width,
            kernel,
            stride=stride,
            padding=kernel // 2,
            bias=kernel != 1,
        ),
        nn.InstanceNorm2d(out_width, affine=True),
    ]
    if activate:
        ops.append(nn.LeakyReLU(0.01))
    return nn.Sequential(*ops)


class Residual(nn.Module):
    def __init__(self, cin, cout, pool):
        super().__init__()
        self.branch = nn.Sequential(
            block(cin, cout, 2 if pool else 1), block(cout, cout, activate=False)
        )
        shortcut = []
        if pool:
            shortcut.append(nn.AvgPool2d(2))
        if cin != cout:
            shortcut.append(block(cin, cout, kernel=1, activate=False))
        self.shortcut = nn.Sequential(*shortcut)
        self.activate = nn.LeakyReLU(0.01)

    def forward(self, x):
        return self.activate(self.branch(x) + self.shortcut(x))


class ModuleReference(nn.Module):
    """Independent construction in the order of numeric storage blocks."""

    def __init__(self):
        super().__init__()
        widths = [32, 64, 128, 256, 320, 320]
        self.start = block(32, 32)
        self.steps = nn.ModuleList()
        previous = 32
        for stage, (width, depth) in enumerate(
            zip(widths, [1, 3, 4, 6, 6, 6], strict=True)
        ):
            layers = [Residual(previous, width, stage != 0)]
            layers.extend(Residual(width, width, False) for _ in range(depth - 1))
            self.steps.append(nn.Sequential(*layers))
            previous = width
        self.out = nn.Conv2d(32, 1, 1)
        self.merge = nn.ModuleList(block(width * 2, width) for width in widths[-2::-1])
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[j + 1], widths[j], 2, 2) for j in range(4, -1, -1)
        )
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01),
        )
        self.att = nn.Sequential(nn.Conv3d(16, 1, 1), nn.Softmax(dim=2))

    def forward(self, x):
        z = self.stem(x)
        a = (self.att(z) * z).sum(dim=2)
        levels = [self.start(torch.cat([a, z.max(dim=2).values], dim=1))]
        for stage in self.steps:
            levels.append(stage(levels[-1]))
        decoded = levels.pop()
        for up, reduce in zip(self.up, self.merge, strict=True):
            decoded = reduce(torch.cat((up(decoded), levels.pop()), 1))
        return self.out(decoded)[:, 0]


def independent_norm(x):
    """Float64 order statistics on the same uint8 data, independent of np.percentile."""
    v = np.sort(x.ravel()).astype(float)

    def quantile(p):
        idx = p * (v.size - 1)
        i = int(idx)
        return v[i] + (idx - i) * (v[i + 1] - v[i])

    a, b = quantile(0.01), quantile(0.99)
    clipped = np.minimum(np.maximum(x.astype(float), a), b).astype("f").astype(float)
    center = np.quantile(clipped, 0.5)
    mad = np.quantile(abs(clipped - center), 0.5)
    s = next(s for s in [1.4826 * mad, np.std(v), (b - a) / 2, 1] if s >= 1e-6)
    return ((clipped - center) / s).astype("f")


class Contract(unittest.TestCase):
    def test_shape_and_pin(self):
        for x in (np.zeros((17, 128, 128), np.uint8), np.zeros((21, 128, 128), "f")):
            with self.assertRaises(ValueError):
                ref.score(x)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "unknown"
            path.write_bytes(b"not a model")
            with self.assertRaises(ValueError):
                ref._load(path)
            with self.assertRaises(ValueError):
                ref._pinned(path, 11, "0" * 64)

    def test_plane_phase_rounding(self):
        z = np.arange(109, dtype=np.uint8)[:, None, None]
        data = np.stack([z, z + 1])
        a = ref.pool109(data)
        self.assertEqual(a.shape, (2, 21, 1, 1))
        np.testing.assert_array_equal(
            a[:, [0, 2, 10, 18, 20], 0, 0], [[14, 22, 54, 86, 94], [16, 24, 56, 88, 96]]
        )
        with self.assertRaises(ValueError):
            ref.pool109(z.astype(float))

    def test_robust(self):
        x = np.random.default_rng(8).integers(0, 256, (17, 128, 128), dtype=np.uint8)
        for t in [x, x * 0, np.maximum(x, 218), np.where(x < 251, 0, x).astype("u1")]:
            np.testing.assert_allclose(
                ref.normalize17(t), independent_norm(t), rtol=0, atol=1e-6
            )

    def test_d4_inverse_and_empty(self):
        x = np.random.default_rng(33).integers(
            0, 241, (2, 21, 128, 128), dtype=np.uint8
        )
        x[1, 2:19] = 0
        with (
            patch.object(ref, "_load", return_value={}),
            patch.object(ref, "_forward", side_effect=lambda q, w: q[:, 0, 2]),
        ):
            pred = ref.score(x)
        self.assertTrue(np.isnan(pred[1]).all())
        np.testing.assert_array_equal(pred[0], ref.normalize17(x[0, 2:19])[2])


WEIGHTS = Path(os.environ.get("INK_REFERENCE_CHECKPOINT", ref.DEFAULT_CHECKPOINT))


@unittest.skipUnless(WEIGHTS.is_file(), "optional local pinned ScrollPrize checkpoint")
class NumericalCheck(unittest.TestCase):
    @torch.inference_mode()
    def test_synthetic_forward(self):
        with (
            patch(
                "torch.load", side_effect=AssertionError("deserialization forbidden")
            ),
            patch("socket.socket.connect", side_effect=AssertionError("no network")),
        ):
            weights = ref._load(WEIGHTS.resolve())
            model = ModuleReference().eval()
            params = list(model.parameters())
            self.assertEqual(len(params), 264)
            for p, t in zip(params, weights.values(), strict=True):
                self.assertEqual(p.shape, t.shape)
                p.copy_(t)
            source = np.random.default_rng(122).integers(
                0, 250, (21, 128, 128), dtype=np.uint8
            )
            center = independent_norm(source[2:19])
            votes = []
            for transpose in (False, True):
                for fy in (False, True):
                    for fx in (False, True):
                        Y = slice(None, None, -1 if fy else 1)
                        X = slice(None, None, -1 if fx else 1)
                        stack = (center.swapaxes(-1, -2) if transpose else center)[
                            :, Y, X
                        ]
                        pred = model(torch.from_numpy(stack.copy())[None, None])[
                            0
                        ].numpy()
                        vote = pred[Y, X]
                        votes.append(vote.T if transpose else vote)
            expected = np.mean(votes, axis=0, dtype=np.float64).astype("f")
            base = ref.score(source, checkpoint=WEIGHTS, d4=False)
            actual = ref.score(source, checkpoint=WEIGHTS)
            delta = float(np.abs(actual - expected).max())
            plain = float(np.abs(base - votes[0]).max())
            print(
                f"Module comparison on synthetic stack, 264 tensors. Max plain {plain:.9g}, D4 {delta:.9g}"
            )
            np.testing.assert_allclose(base, votes[0], atol=1e-5, rtol=0)
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
            self.assertGreater(float(actual.std()), 0.01)
            shifted = source.copy()
            shifted[[0, 1, 19, 20]] = 0
            pred = ref.score(
                np.stack([source, shifted]), checkpoint=WEIGHTS, batch_size=2, d4=False
            )
            np.testing.assert_allclose(pred[0], pred[1], atol=1e-5, rtol=0)
            np.testing.assert_allclose(pred[0], base, atol=1.0e-4, rtol=0)
