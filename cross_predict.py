"""Recompute w016 logit maps on CPU without loading any labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "results" / "cross"
VIEWS = ("pooled", "previous", "unchanged", "axial", "affine", "smooth")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted([*VIEWS, "origin_rc"]):
            raise ValueError("Unexpected archive members")
        return dict(z)


def validate(data, pins, score=False):
    origins = json.loads((ROOT / "origins.json").read_text())
    if data["origin_rc"].tolist() != origins or data["origin_rc"].dtype != np.int32:
        raise ValueError("Wrong pooled UV origins")
    shape = (len(origins), 128, 128) if score else (len(origins), 21, 128, 128)
    for m in VIEWS:
        a = data[m]
        if a.shape != shape or a.dtype != (np.float32 if score else np.uint8):
            raise ValueError("Wrong shape or dtype for " + m)
        if score and np.any(~(np.isfinite(a).all((1, 2)) | np.isnan(a).all((1, 2)))):
            raise ValueError("Partial or infinite predictions")
    if pins is not None and pins != {m: sha(a) for m, a in data.items()}:
        raise ValueError("Changed archive arrays")


def compare(original, replay):
    reference = load(original)
    validate(reference, json.loads((ROOT / "scores.json").read_text()), True)
    verify = load(replay)
    validate(verify, None, True)
    maximum = 0.0
    for m in VIEWS:
        np.testing.assert_allclose(
            verify[m], reference[m], rtol=0, atol=1e-4, equal_nan=True
        )
        maximum = max(maximum, float(np.nanmax(np.abs(verify[m] - reference[m]))))
    print("Maximum absolute logit difference", maximum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--stacks", type=Path, default=ROOT / "stacks.npz")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new file")
    import torch

    from ink_reference import score

    torch.set_num_threads(1)
    stacks = load(args.stacks)
    validate(stacks, json.loads((ROOT / "stacks.json").read_text())["arrays"])
    preds = {"origin_rc": stacks["origin_rc"]}
    for m in VIEWS:
        preds[m] = score(stacks[m], checkpoint=args.checkpoint, d4=True, batch_size=1)
        print(m, len(preds[m]), "patches", flush=True)
    validate(preds, None, True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **preds)
    if (ROOT / "scores.npz").exists() and args.output.resolve() != (
        ROOT / "scores.npz"
    ).resolve():
        compare(ROOT / "scores.npz", args.output)


if __name__ == "__main__":
    main()
