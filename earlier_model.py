# SPDX-License-Identifier: MIT
"""CPU inference for Youssef Nader's GP Scroll 1 TimeSformer, in evaluation mode.

Input is an already preprocessed B x 26 x 64 x 64 array. Output is a B x 4 x 4
array of raw logits. No image I/O, normalization, pooling or sigmoid occurs here.
"""

import hashlib
import json
import math
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = "scrollprize/timesformer_GP_scroll1"
REVISION = "edf2a21f0c4d6464573fa7f6777bfaa8a25e3bba"
SHA256 = "490a98f9491e1180274ed3a0c0a9c611d73a0109c0e0c0fbba1097562a972488"
SIZE = 151_853_128


@lru_cache(maxsize=1)
def _load(path, identity):
    """Accept just the pinned little-endian F32 file. Never deserialize Python objects."""
    if sys.byteorder != "little" or identity[2] != SIZE:
        raise ValueError("Expected the little-endian GP Scroll 1 checkpoint")
    raw = bytearray(SIZE)
    with path.open("rb") as stream:
        if (
            stream.readinto(raw) != SIZE
            or stream.read(1)
            or hashlib.sha256(raw).hexdigest() != SHA256
        ):
            raise ValueError("Wrong GP Scroll 1 checkpoint SHA-256")
    start = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:start])
    header.pop("__metadata__")
    result = {}
    for key, field in header.items():
        a, b = field["data_offsets"]
        shape = field["shape"]
        if not (
            key.startswith("backbone.")
            and field["dtype"] == "F32"
            and 0 <= a < b <= SIZE - start
            and b - a == 4 * math.prod(shape)
        ):
            raise ValueError("Unexpected tensor layout")
        result[key.removeprefix("backbone.")] = torch.frombuffer(
            raw, offset=start + a, count=(b - a) // 4, dtype=torch.float32
        ).view(shape)
    return result


def _weights(checkpoint):
    path = Path(checkpoint).resolve(strict=True)
    s = path.stat()
    return _load(path, (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))


def _rotations(w):
    # Temporal frequencies are duplicated as a block. Spatial pairs instead
    # repeat each frequency separately, with row terms before column terms.
    frame = (
        torch.arange(26, dtype=torch.float32)[:, None] * w["frame_rot_emb.inv_freqs"]
    )
    axis = (
        torch.linspace(-1.0, 1.0, 4, dtype=torch.float32)[:, None]
        * w["image_rot_emb.scales"]
        * math.pi
    )
    spatial = torch.cat([axis.repeat_interleave(4, 0), axis.repeat(4, 1)], 1)
    return [
        (x.sin(), x.cos())
        for x in (frame.repeat(1, 2), spatial.repeat_interleave(2, 1))
    ]


def _rotate(x, sc):
    sin, cos = sc
    pairs = x.unflatten(-1, (32, 2))
    perpendicular = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
    return x * cos + perpendicular * sin


def _norm(x, w, key):
    return F.layer_norm(x, (512,), w[key + ".weight"], w[key + ".bias"])


def _linear(x, w, key):
    return F.linear(x, w[key + ".weight"], w[key + ".bias"])


def _attention(x, w, key, time, angles):
    # The classification token attends globally before any rotary encoding.
    batch = x.shape[0]
    qkv = F.linear(_norm(x, w, key + ".norm"), w[key + ".fn.to_qkv.weight"])
    q, k, v = (
        qkv.view(batch, 417, 3, 6, 64)
        .permute(2, 0, 3, 1, 4)
        .reshape(3, batch * 6, 417, 64)
    )
    q = q * 0.125
    cls = torch.bmm(torch.bmm(q[:, :1], k.transpose(1, 2)).softmax(-1), v)
    groups, length = (16, 26) if time else (26, 16)

    def group(a):
        z = a[:, 1:].reshape(-1, 26, 16, 64)
        return (z.transpose(1, 2) if time else z).reshape(-1, length, 64)

    def prepend(a, body):
        token = a[:, :1].repeat_interleave(groups, dim=0)
        return torch.cat((token, body), 1)

    query = _rotate(group(q), angles)
    keys = prepend(k, _rotate(group(k), angles))
    values = prepend(v, group(v))
    probs = torch.bmm(query, keys.transpose(1, 2)).softmax(-1)
    out = torch.bmm(probs, values).view(-1, groups, length, 64)
    patches = (out.transpose(1, 2) if time else out).reshape(-1, 416, 64)
    heads = torch.cat((cls, patches), 1).view(batch, 6, 417, 64)
    return _linear(
        heads.transpose(1, 2).reshape(batch, 417, 384), w, key + ".fn.to_out.0"
    )


def _run(batch, w):
    b = len(batch)
    patches = batch.reshape(b, 26, 4, 16, 4, 16).transpose(3, 4).reshape(b, 416, 256)
    tokens = _linear(patches, w, "to_patch_embedding")
    x = torch.cat((w["cls_token"].expand(b, 1, 512), tokens), 1)
    time, space = _rotations(w)
    for i in range(8):
        root = f"layers.{i}."
        x = x + _attention(x, w, root + "0", True, time)
        x = x + _attention(x, w, root + "1", False, space)
        f = _norm(x, w, root + "2.norm")
        value, gate = _linear(f, w, root + "2.fn.net.0").chunk(2, -1)
        x = x + _linear(value * F.gelu(gate), w, root + "2.fn.net.3")
    return _linear(_norm(x[:, 0], w, "to_out.0"), w, "to_out.1").reshape(b, 4, 4)


@torch.inference_mode()
def score(batch, checkpoint):
    """Score a nonempty finite float32 NumPy array or CPU tensor, preserving type."""
    is_numpy = isinstance(batch, np.ndarray)
    if is_numpy and batch.dtype == np.float32:
        batch = torch.from_numpy(np.require(batch, requirements=["C", "W"]))
    if not (
        isinstance(batch, torch.Tensor)
        and batch.device.type == "cpu"
        and batch.dtype == torch.float32
        and batch.ndim == 4
        and len(batch)
        and batch.shape[1:] == (26, 64, 64)
        and torch.isfinite(batch).all()
    ):
        raise ValueError("Expected finite float32 [B,26,64,64] CPU input")
    with torch.autocast(device_type="cpu", enabled=False):
        logits = _run(batch, _weights(checkpoint))
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    return logits.numpy() if is_numpy else logits
