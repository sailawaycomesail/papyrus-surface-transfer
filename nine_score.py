"""One fixed CPU pass per view. No label, GPU or network access required."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from continuous_cpu import sigmoid
from ink_reference import WEIGHTS_SHA256, score

ROOT = Path(__file__).resolve().parent / "results" / "nine"


def check(value, message):
    if not value:
        raise ValueError(message)


def run(folder, out, checkpoint):
    torch.set_num_threads(1)
    for key, h in json.loads((ROOT / "freeze.json").read_bytes()).items():
        check(
            sha256((ROOT.parents[1] / key).read_bytes()).hexdigest() == h,
            "Frozen input changed",
        )
    record = json.loads((folder / "study.json").read_bytes())
    plan = json.loads((ROOT / "plan.json").read_bytes())
    check(record["order"] == plan["order"], "Methods differ")
    maps = []
    empty = []
    for i, (row, ref) in enumerate(zip(record["fields"], plan["fields"], strict=True)):
        path = folder / ref["file"]
        check(
            row["file"] == ref["file"]
            and row["origin"] == ref["origin"]
            and sha256(path.read_bytes()).hexdigest() == row["sha256"],
            "Mismatched input field",
        )
        with np.load(path, allow_pickle=False) as data:
            a = data["ct"]
        check(
            sha256(np.ascontiguousarray(a)).hexdigest() == row["ct"]
            and a.shape == (9, 21, 128, 128),
            "Mismatched CT",
        )
        # Reuse a prediction only for a byte-identical input within this field.
        lookup = {}
        view = []
        for name, x in zip(record["order"], a, strict=True):
            key = x.tobytes()
            if key not in lookup:
                lookup[key] = sigmoid(
                    score(x, checkpoint=checkpoint, d4=False, batch_size=1)
                )
            pred = lookup[key]
            if not np.isfinite(pred).all():
                check(
                    not x[2:19].any() and np.isnan(pred).all(),
                    "Unexpected non-finite probability",
                )
                empty.append([i, name])
            view.append(pred)
        maps.append(np.stack(view))
        print(i + 1, row["file"], len(lookup), "distinct inputs", flush=True)
    arr = np.ascontiguousarray(np.stack(maps), dtype="<f4")
    info = {
        "scores": sha256(arr).hexdigest(),
        "shape": list(arr.shape),
        "empty": empty,
        "checkpoint": WEIGHTS_SHA256,
        "study": sha256((folder / "study.json").read_bytes()).hexdigest(),
        "order": record["order"],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scores.npz").open("xb") as f:
        np.savez_compressed(f, scores=arr)
    with (out / "scores.json").open("x") as f:
        print(json.dumps(info, indent=2, sort_keys=True), file=f)
    return arr


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint", type=Path, default=os.environ.get("INK_REFERENCE_CHECKPOINT")
    )
    p.add_argument("--replay", type=Path, required=True)
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Supply --checkpoint or INK_REFERENCE_CHECKPOINT")
    result = run(ROOT, a.replay, a.checkpoint)
    with np.load(ROOT / "scores.npz", allow_pickle=False) as data:
        expected = data["scores"]
    check(
        sha256(np.ascontiguousarray(expected)).hexdigest()
        == json.loads((ROOT / "scores.json").read_bytes())["scores"],
        "Release scores differ from receipt",
    )
    check(
        np.array_equal(expected, result, equal_nan=True),
        "Probability maps differ. Check CPU, PyTorch and dependency versions.",
    )
    print("All probability maps reproduced")
