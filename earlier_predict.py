"""CPU inference on unscaled 26 x 64 x 64 uint8 windows. Requires NumPy and PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "earlier"
VIEWS = ("previous", "unchanged", "axial", "affine", "smooth", "opposite")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def prepare(a):
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1:] != (26, 64, 64):
        raise ValueError("Expected uint8 N by 26 by 64 by 64")
    return np.minimum(a, 200).astype(np.float32) * np.float32(1 / 255)


def predict(a, checkpoint):
    import torch

    from earlier_model import score

    torch.set_num_threads(1)
    result = []
    for i in range(0, len(a), 2):
        result.append(score(prepare(a[i : i + 2]), checkpoint))
        if i % 50 == 0:
            print(i, len(a), flush=True)
    y = np.concatenate(result)
    if y.dtype != np.float32 or y.shape != (len(a), 4, 4) or not np.isfinite(y).all():
        raise ValueError("Invalid model output")
    return y


def predict_view(folder, method, checkpoint):
    case = json.loads((folder / "case.json").read_bytes())["case"]
    if case not in ("w016", "46527"):
        raise ValueError("Unknown surface")
    data = ROOT / (case + "-inputs.json")
    receipt = json.loads(data.read_bytes())
    x = np.load(folder / (method + ".npy"), mmap_mode="r", allow_pickle=False)
    if digest(x) != receipt["arrays"][method]:
        raise ValueError("Different CT input")
    print(case, method, flush=True)
    output = predict(x, checkpoint)
    ref = ROOT / (case + "-scores.npz")
    if ref.exists():
        with np.load(ref, allow_pickle=False) as z:
            np.testing.assert_allclose(output, z[method], rtol=0, atol=1e-4)
            print(
                "Max absolute logit difference",
                float(np.abs(output - z[method]).max()),
                flush=True,
            )
    with (folder / (method + "-logits.npy")).open("xb") as f:
        np.save(f, output, allow_pickle=False)


def collect(folder):
    case = json.loads((folder / "case.json").read_bytes())["case"]
    if case not in ("w016", "46527"):
        raise ValueError("Unknown surface")
    p = json.loads((ROOT / (case + "-plan.json")).read_bytes())
    coords = np.array([r["block"] for r in p["eligible"]], np.int32)
    scores = {"block": coords}
    for method in VIEWS:
        y = np.load(folder / (method + "-logits.npy"), allow_pickle=False)
        if (
            y.dtype != np.float32
            or y.shape != (len(coords), 4, 4)
            or not np.isfinite(y).all()
        ):
            raise ValueError("Wrong logit shape, dtype or values")
        scores[method] = y
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--view", choices=VIEWS)
    args = p.parse_args()
    for m in [args.view] if args.view else VIEWS:
        if (args.folder / (m + "-logits.npy")).exists():
            p.error("Choose a fresh folder or a different view")
        predict_view(args.folder, m, args.checkpoint)
