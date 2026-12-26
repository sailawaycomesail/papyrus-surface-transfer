"""Check a local device against all reference windows and nine blended maps."""

from __future__ import annotations

import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import torch
from continuous_cpu import hann, sigmoid
from eight_data import digest, read, require
from ink_orient import Detector
from sweep_predict import ROOT, prepare, combine


def verify(ct, reference, checkpoint, device, batch_size):
    """Compare every aligned orientation and each masked center with the CPU record."""
    origins, valid, _, tiles = prepare(ct)
    ledger = read(ROOT / "scores.json")
    require(
        ledger == read(reference / "scores.json") and ledger["inputs"] == digest(tiles),
        "Changed inputs",
    )
    with np.load(reference / "windows.npz", allow_pickle=False) as f:
        base = f["probabilities"]
    require(digest(base) == ledger["probabilities"], "Changed reference windows")
    detector = Detector(checkpoint, device=device, batch_size=batch_size)
    start = time.perf_counter()
    p = np.empty_like(base)
    for k in range(0, len(tiles), batch_size):
        p[k : k + batch_size] = sigmoid(detector.logits(tiles[k : k + batch_size]))
    elapsed = time.perf_counter() - start
    maps, count = combine(origins, valid, p, hann())
    require(digest(count) == ledger["count"], "Different overlap counts")
    with np.load(reference / "maps.npz", allow_pickle=False) as f:
        errors = {}
        for mode, y in maps.items():
            a = f[mode]
            require(digest(a) == ledger["maps"][mode], "Different reference map")
            errors[mode] = float(np.max(np.abs(a - y)))
    by_view = [float(np.max(np.abs(p[:, k] - base[:, k]))) for k in range(8)]
    require(max(*by_view, *errors.values()) < 1e-4, "Probability discrepancy >= 0.0001")
    return {
        "windows": len(tiles),
        "centers": int(valid.sum()),
        "batch_size": batch_size,
        "seconds_after_setup": elapsed,
        "device": device,
        "accelerator": torch.cuda.get_device_name() if device == "cuda" else None,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "window_max_abs_by_view": by_view,
        "map_max_abs": errors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ct", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=1)
    a = p.parse_args()
    print(
        json.dumps(
            verify(a.ct, a.predictions, a.checkpoint, a.device, a.batch_size),
            indent=2,
            allow_nan=False,
        )
    )
