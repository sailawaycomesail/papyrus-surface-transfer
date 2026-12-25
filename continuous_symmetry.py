"""Optional exploratory replay of the older eight-symmetry logit averaging rule."""

import argparse
from pathlib import Path

import numpy as np
import torch

from continuous_blend import SIDE, region
from continuous_cpu import hann, sigmoid
from ink_reference import score


def evaluate(folder, checkpoint):
    torch.set_num_threads(1)

    def array(k):
        return np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False)

    stack, coords, start = array("stack"), array("origins"), array("top")
    result = np.empty((len(coords), SIDE, SIDE), "f4")
    for i, point in enumerate(coords):
        slices = region(start, point, (SIDE, SIDE))
        a = np.ascontiguousarray(stack[(slice(None), *slices)])
        result[i] = score(a, checkpoint=checkpoint, d4=True, batch_size=1)
        if (i + 1) % 20 == 0:
            print(i + 1, len(coords), flush=True)
    with (folder / "predictions.npz").open("xb") as f:
        np.savez(f, probabilities=sigmoid(result), taper=hann())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    try:
        evaluate(args.folder, args.checkpoint)
    except (ValueError, OSError, ImportError) as exc:
        p.error(str(exc))
