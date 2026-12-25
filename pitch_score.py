"""Secondary detector consistency on published CT patches. No ink labels or fitting."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from continuous_region import run_cpu
from pitch_study import (
    METHODS,
    ROOT,
    corr,
    digest,
    load_case,
    maps,
    read,
    require,
    summarize,
)

NAMES = ("reference", *METHODS)


def evaluate(arrays):
    return {
        k: {
            "reference": corr(arrays[k], arrays["reference"]),
            "previous": corr(arrays[k], arrays["previous"]),
        }
        for k in METHODS
    }


def predict(source, checkpoint, python):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        np.save(
            folder / "stack.npy",
            np.concatenate([source[k] for k in NAMES], axis=1),
            allow_pickle=False,
        )
        np.save(
            folder / "origins.npy",
            np.array([[128 * i, 0] for i in range(len(NAMES))]),
            allow_pickle=False,
        )
        np.save(folder / "top.npy", np.zeros(2, dtype=int), allow_pickle=False)
        run_cpu(folder, checkpoint, python)
        with np.load(folder / "predictions.npz", allow_pickle=False) as z:
            return z["probabilities"]


def score(study, base, out=None, checkpoint=None, python=None):
    plan = read(ROOT / "plan.json")["segments"]
    rows = {}
    if out is None:
        with np.load(base / "scores.npz", allow_pickle=False) as z:
            stored = dict(z)
        require(set(stored) == set(study), "Different detector roster")
    else:
        out.mkdir(parents=True, exist_ok=False)
        stored = {}
    for name, row in sorted(study.items()):
        key = row["segment"]
        source = maps(load_case(name, row, base), plan[key]["recipe"], row["origin_rc"])
        if out is not None:
            print(name, flush=True)
            stored[name] = predict(source, checkpoint, python)
        scores = stored[name]
        require(
            scores.shape == (len(NAMES), 128, 128)
            and scores.dtype == np.float32
            and not np.isinf(scores).any(),
            "Unexpected scores",
        )
        for y in scores:
            require(
                np.isnan(y).all()
                or (np.isfinite(y).all() and 0 <= y.min() <= y.max() <= 1),
                "Invalid probabilities",
            )
        rows[name] = {
            "segment": key,
            "prior": row["prior"],
            "sha256": digest(scores),
            "metrics": evaluate(dict(zip(NAMES, scores, strict=True))),
        }
    report = {
        "order": list(NAMES),
        "sites": rows,
        "summary": summarize(list(rows.values())),
    }
    if out is not None:
        (out / "scores.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        np.savez_compressed(out / "scores.npz", **stored)
    else:
        require(read(base / "scores.json") == report, "Consistency report changed")
    print(len(rows) * len(NAMES), "detector maps")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--python", type=Path)
    a = p.parse_args()
    if len({bool(v) for v in (a.out, a.checkpoint, a.python)}) != 1:
        p.error("Pass all of --out, --checkpoint and --python or none")
    score(read(a.base / "study.json")["sites"], a.base, a.out, a.checkpoint, a.python)


if __name__ == "__main__":
    main()
