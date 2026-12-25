# SPDX-License-Identifier: MIT
"""Optional CPU comparison to the pinned upstream PyPI package on synthetic data."""

import argparse
import hashlib
import json
import struct
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from earlier_model import REPO, REVISION, SHA256, SIZE, score


def examples():
    """Integer patterns exactly representable in float32 on every platform."""
    z, r, c = np.indices((26, 64, 64))
    ramp = ((17 * z + 5 * r + 3 * c) % 257 - 128) / 128
    blocks = ((z // 3 + r // 8 + c // 4) % 2) * 2 - 1
    return np.stack([np.zeros_like(z), ramp, blocks]).astype(np.float32)


def reference(checkpoint):
    if version("timesformer-pytorch") != "0.4.1" or version("einops") != "0.8.0":
        raise ValueError("Use timesformer-pytorch 0.4.1 with einops 0.8.0")
    from timesformer_pytorch import TimeSformer

    # Load the same pinned weights through a separate NumPy path. No model
    # repository code or Python checkpoint serialization is needed.
    if checkpoint.stat().st_size != SIZE:
        raise ValueError("Wrong checkpoint size")
    raw = checkpoint.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Wrong model digest")
    start = 8 + struct.unpack_from("<Q", raw)[0]
    state = {}
    for key, value in json.loads(raw[8:start]).items():
        if key.startswith("backbone."):
            a, b = value["data_offsets"]
            x = np.frombuffer(raw, dtype="<f4", count=(b - a) // 4, offset=start + a)
            state[key.removeprefix("backbone.")] = torch.from_numpy(
                x.copy().reshape(value["shape"])
            )
    model = TimeSformer(
        dim=512,
        num_frames=26,
        num_classes=16,
        image_size=64,
        patch_size=16,
        channels=1,
        depth=8,
        heads=6,
        dim_head=64,
        attn_dropout=0.1,
        ff_dropout=0.1,
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def compare(checkpoint):
    torch.set_num_threads(1)
    reference_net = reference(checkpoint)
    batch = examples()
    expected = (
        reference_net(torch.from_numpy(batch[:, :, None])).reshape(-1, 4, 4).numpy()
    )
    observed = score(batch, checkpoint)
    np.testing.assert_allclose(observed, expected, rtol=2e-5, atol=2e-5)
    return {
        "repo": REPO,
        "revision": REVISION,
        "sha256": SHA256,
        "packages": {
            k: version(k) for k in ("torch", "numpy", "timesformer-pytorch", "einops")
        },
        "inputs": ["zero", "modular ramp", "signed blocks"],
        "threads": torch.get_num_threads(),
        "input_sha256": hashlib.sha256(batch.tobytes()).hexdigest(),
        "reference_logit_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
        "max_absolute_error": float(np.abs(expected - observed).max()),
        "bitwise_equal": expected.tobytes() == observed.tobytes(),
        "reference_logits": expected.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    print(json.dumps(compare(p.parse_args().checkpoint), indent=2, allow_nan=False))
