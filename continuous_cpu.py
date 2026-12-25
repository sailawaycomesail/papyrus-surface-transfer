"""One CPU process for a complete region. No network or annotation access."""

import argparse
from pathlib import Path

import numpy as np
import torch

from continuous_blend import SIDE, region
from ink_reference import score


def hann():
    a = torch.hann_window(SIDE, periodic=False, dtype=torch.float32)
    table = a[:, None] * a[None, :]
    return (table / table.max()).clamp_min(0.001).numpy()


def sigmoid(logits):
    return torch.from_numpy(np.ascontiguousarray(logits)).sigmoid().numpy()


@torch.inference_mode()
def evaluate(folder, checkpoint):
    torch.set_num_threads(1)
    buf = np.load(folder / "stack.npy", allow_pickle=False, mmap_mode="r")
    coords = np.load(folder / "origins.npy", allow_pickle=False)
    start = np.load(folder / "top.npy", allow_pickle=False)
    if (
        buf.ndim != 3
        or len(buf) != 21
        or buf.dtype != np.uint8
        or coords.ndim != 2
        or coords.shape[1] != 2
        or coords.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid CT stack or window list")
    result = np.empty((len(coords), SIDE, SIDE), dtype=np.float32)
    for k, point in enumerate(coords):
        ij = region(start, point, (SIDE, SIDE))
        patch = np.ascontiguousarray(buf[(slice(None), *ij)])
        result[k] = score(patch, checkpoint=checkpoint, d4=False, batch_size=1)
        if (k + 1) % 50 == 0:
            print(k + 1, "of", len(coords), "windows", flush=True)
    with (folder / "predictions.npz").open("xb") as f:
        np.savez(f, probabilities=sigmoid(result), taper=hann())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()
    try:
        evaluate(a.folder, a.checkpoint)
    except (ValueError, OSError, ImportError) as exc:
        p.error(str(exc))
