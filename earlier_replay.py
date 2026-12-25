"""Recompute published logits using the optional upstream CPU implementation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from earlier_parity import reference
from earlier_predict import ROOT, VIEWS, digest


@torch.inference_mode()
def replay(folder, checkpoint, methods):
    torch.set_num_threads(1)
    net = reference(checkpoint)
    case = json.loads((folder / "case.json").read_bytes())["case"]
    if case not in {"w016", "46527"}:
        raise ValueError("Unknown case")
    receipt = json.loads((ROOT / (case + "-inputs.json")).read_bytes())
    pins = json.loads((ROOT / (case + "-scores.json")).read_bytes())
    with np.load(ROOT / (case + "-scores.npz"), allow_pickle=False) as z:
        for method in methods:
            x = np.load(folder / (method + ".npy"), mmap_mode="r", allow_pickle=False)
            output = z[method]
            if (
                x.dtype != np.uint8
                or digest(x) != receipt["arrays"][method]
                or digest(output) != pins[method]
            ):
                raise ValueError("Input or output archive changed")
            result = []
            for i in range(0, len(x), 2):
                t = torch.from_numpy(x[i : i + 2].copy()).float().clamp_(0, 200)
                t.mul_(1.0 / 255.0)
                result.append(net(t.unsqueeze(2)).reshape(-1, 4, 4).numpy())
            y = np.concatenate(result)
            np.testing.assert_allclose(y, output, rtol=0, atol=1e-4)
            print(
                case,
                method,
                len(y),
                digest(y),
                float(np.max(np.abs(y - output))),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    a = parser.parse_args()
    replay(a.folder, a.checkpoint, a.views)
