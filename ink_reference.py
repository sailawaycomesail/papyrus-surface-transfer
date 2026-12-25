# SPDX-License-Identifier: MIT
"""Local CPU patch reference for the pinned ScrollPrize 9 µm hybrid checkpoint.

Data-only loading. The 264 public tensors are raw little-endian float32 ZIP
members. The runtime verifies both files before reading numeric arrays and
does not read or deserialize the .pkl member or execute any upstream code.
"""

from __future__ import annotations

import json
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

URL = (
    "https://huggingface.co/scrollprize/ink_9um/resolve/"
    "7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth"
)
WEIGHTS_SHA256 = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"
LAYOUT_SHA256 = "e456f89ce0f91b9628551ec8eff8287b4cedd88d24f8c664951e214afe06d74a"
HERE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = HERE / "checkpoint.private"
LAYOUT = HERE / "layout.json"


def _pinned(path, size, digest):
    path = Path(path)
    if path.stat().st_size != size:
        raise ValueError("Unexpected inference input size")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected inference input SHA-256")
    return raw


@lru_cache(maxsize=1)
def _load(path):
    """Cache immutable-by-convention CPU weights after an exact identity check."""
    raw = _pinned(path, 138360039, WEIGHTS_SHA256)
    layout = json.loads(_pinned(LAYOUT, 17858, LAYOUT_SHA256))
    output = {}
    with ZipFile(BytesIO(raw)) as z:
        if len(layout) != 264 or z.read("step-075000/byteorder") != b"little":
            raise ValueError("Unexpected checkpoint structure")
        for i, (name, shape) in enumerate(layout):
            data = z.read(f"step-075000/data/{i}")
            arr = np.frombuffer(data, dtype="<f4").reshape(shape)
            if not np.all(np.isfinite(arr)) or name in output:
                raise ValueError("Bad numeric tensor")
            output[name] = torch.from_numpy(arr.astype(np.float32, copy=True))
    return output


def pool109(layers):
    """ZYX level 2 at 2.399 µm Z to 21 planes. Keep the original XY pixel lattice."""
    x = np.asarray(layers)
    if x.dtype != np.uint8 or x.ndim < 3 or x.shape[-3] != 109:
        raise ValueError("Expected [...,109,H,W] uint8 planes from XY level 2")
    small = x[..., 13:97, :, :].astype(np.float32)
    groups = small.reshape(*x.shape[:-3], 21, 4, *x.shape[-2:])
    return np.rint(groups.mean(axis=-3)).astype(np.uint8)


def normalize17(patch):
    """Pinned robust normalization across the 17×128×128 input, including zeros."""
    x = np.asarray(patch)
    if x.dtype != np.uint8 or x.shape != (17, 128, 128):
        raise ValueError("Expected 17 × 128 × 128 uint8")
    lo, hi = np.percentile(x, [1, 99], method="linear")
    clipped = np.clip(x.astype(np.float64), lo, hi).astype(np.float32)
    mid = float(np.median(clipped.astype(np.float64)))
    dif = np.abs(clipped.astype(np.float64) - mid)
    scale = float(np.median(dif)) * 1.4826
    if scale < 1e-6:
        scale = float(x.std(dtype=np.float64))
        if scale < 1e-6:
            scale = (hi - lo) / 2
            if scale < 1e-6:
                scale = 1.0
    return ((clipped.astype(np.float64) - mid) / scale).astype(np.float32)


def _forward(x, w):
    """Independent inference implementation of the single-head 3D stem + 2D U-Net."""

    def norm(a, name):
        return F.instance_norm(
            a, weight=w[name + ".weight"], bias=w[name + ".bias"], eps=1e-5
        )

    def conv(a, name, stride=1):
        kernel = w[name + ".conv.weight"]
        b = F.conv2d(
            a,
            kernel,
            w.get(name + ".conv.bias"),
            stride=stride,
            padding=kernel.size(2) // 2,
        )
        return norm(b, name + ".norm")

    for i in (0, 3):
        stem = "depth_fusion.features."
        x = F.conv3d(x, w[stem + str(i) + ".weight"], padding=1)
        x = F.leaky_relu(norm(x, stem + str(i + 1)), negative_slope=0.01)
    att = F.conv3d(
        x,
        w["depth_fusion.attention_logits.weight"],
        w["depth_fusion.attention_logits.bias"],
    )
    a = (x * att.softmax(dim=2)).sum(dim=2)
    x = torch.cat([a, x.amax(dim=2)], dim=1)
    x = F.leaky_relu(conv(x, "network.shared_encoder.stem.convs.0"), 0.01)
    skips = []
    for stage, blocks in enumerate((1, 3, 4, 6, 6, 6)):
        for b in range(blocks):
            tag = f"network.shared_encoder.stages.{stage}.blocks.{b}."
            step = 2 if stage and b == 0 else 1
            residual = x if step == 1 else F.avg_pool2d(x, 2, 2)
            if tag + "skip.1.conv.weight" in w:
                residual = conv(residual, tag + "skip.1")
            feature = F.leaky_relu(conv(x, tag + "conv1", step), 0.01)
            x = F.leaky_relu(conv(feature, tag + "conv2") + residual, 0.01)
        skips.append(x)
    for stage, skip in enumerate(skips[-2::-1]):
        tag = f"network.shared_decoder.transpconvs.{stage}"
        up = F.conv_transpose2d(x, w[tag + ".weight"], w[tag + ".bias"], stride=2)
        x = F.leaky_relu(
            conv(
                torch.cat((up, skip), dim=1),
                f"network.shared_decoder.stages.{stage}.convs.0",
            ),
            0.01,
        )
    return F.conv2d(
        x, w["network.task_heads.ink.weight"], w["network.task_heads.ink.bias"]
    )[:, 0]


def _ensemble(x, w, d4):
    if not d4:
        return _forward(x, w)
    result = torch.zeros((len(x), 128, 128), dtype=torch.float64, device="cpu")
    for reflect in (False, True):
        base = x.flip(-1) if reflect else x
        for turns in range(4):
            image = torch.rot90(base, turns, (-2, -1)).contiguous()
            pred = _forward(image, w)
            same = torch.rot90(pred, -turns, (-2, -1))
            result.add_(same.flip(-1) if reflect else same)
    return (result / 8).float()


@torch.inference_mode()
def score(stacks, *, d4=True, checkpoint=None, batch_size=1):
    """Score [21,128,128] uint8 or [N,21,128,128] stacks, without extra XY context.

    Returns one float32 logit map per input, preserving an optional batch axis.
    An all-zero centre crop has no signal and returns an all-NaN map. The optional
    D4 average is an evaluation choice, distinct from Villa's sliding-window TIFF.
    """
    x = np.asarray(stacks)
    if x.dtype != np.uint8 or x.ndim not in (3, 4) or x.shape[-3:] != (21, 128, 128):
        raise ValueError("Expected uint8 [21,128,128] or [N,21,128,128]")
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size < 1
    ):
        raise ValueError("Expected a positive integer batch size")
    single = x.ndim == 3
    source = x[None] if single else x
    source = source[:, 2:19]
    out = np.full((len(source), 128, 128), np.nan, dtype=np.float32)
    valid = np.flatnonzero(np.any(source, axis=(1, 2, 3)))
    w = _load(
        Path(checkpoint if checkpoint is not None else DEFAULT_CHECKPOINT).resolve()
    )
    for start in range(0, len(valid), batch_size):
        ids = valid[start : start + batch_size]
        batch = np.stack([normalize17(source[i]) for i in ids])
        logits = _ensemble(torch.from_numpy(batch[:, None]), w, d4).numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Network produced non-finite logits on a populated patch")
        out[ids] = logits
    return out[0] if single else out
