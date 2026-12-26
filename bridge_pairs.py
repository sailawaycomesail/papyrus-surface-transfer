"""Re-score the PHerc0009B direction test from the 42 candidate and 21 reference pages."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bridge_depth import choose, require

ROOT = Path(__file__).resolve().parent / "results" / "bridge"
INPUTS = ("forward", "reverse", "reference")


def pin(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def build(folder, out):
    protocol = read("protocol.json")
    trial = read("trial.json")
    areas = {k: [] for k in INPUTS}
    for i, row in enumerate(trial["fields"]):
        with np.load(folder / f"{i:02d}.npz", allow_pickle=False) as z:
            a, r = z["source"], z["reference"]
        require(
            pin(a) == row["source"]["source"] and pin(r) == row["source"]["reference"],
            "Changed source stack",
        )
        for k in INPUTS[:2]:
            areas[k].append(a[protocol["recipe"][k]])
        areas["reference"].append(r)
    with out.open("xb") as f:
        np.savez_compressed(f, **{k: np.stack(v) for k, v in areas.items()})


def check_pair(actual, record, candidates, reference):
    for k in ("direction", "reason", "pairs", "support"):
        require(record[k] == actual[k], "Different decision")
    for sign in INPUTS[:2]:
        for key in ("profile", "spatial"):
            a, b = actual["scores"][sign][key], record["scores"][sign][key]
            require(
                (a is None and b is None)
                or (a is not None and b is not None and abs(a - b) < 1e-12),
                "Changed correlation",
            )
    sign = actual["direction"]
    require(
        (pin(candidates[sign]) if sign else None) == record["aligned"],
        "Different selected pixels",
    )
    for key, k in (("before", "forward"), ("after", sign)):
        r = record[key]
        corr = None
        if k:
            x, y = reference.astype(float), candidates[k].astype(float)
            x -= x.mean()
            y -= y.mean()
            d = np.sqrt((x * x).sum() * (y * y).sum())
            if d:
                corr = float((x * y).sum() / d)
        require(
            (corr is None and r is None)
            or (corr is not None and r is not None and abs(corr - r) < 1e-12),
            "Volume correlation differs",
        )


def arrays(path):
    z = read("pairs.json")
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(INPUTS) and len(f.files) == 3, "Wrong archive")
        data = {k: f[k] for k in INPUTS}
    for key, a in data.items():
        require(
            a.dtype == np.uint8 and a.shape == (32, 21, 128, 128) and pin(a) == z[key],
            "Different page bytes",
        )
    return data


def replay(data):
    planned = read("protocol.json")["fields"]
    result = read("trial.json")
    counts = {key: 0 for key in result["summary"]}
    rows = []
    for i, (schedule, row) in enumerate(zip(planned, result["fields"], strict=True)):
        f, r, t = (data[k][i] for k in INPUTS)
        require(
            pin(t) == row["source"]["reference"]
            and row["source"]["origin"] == schedule["origin"],
            "Address or reference mismatch",
        )
        sets = {
            "paired": (t, f, r),
            "other": (data["reference"][schedule["other_reference"]], f, r),
            "shifted": (t[:, :, 16:], f[:, :, :-16], r[:, :, :-16]),
            "symmetric": ((t.astype(float) + t[::-1]) / 2, f, r),
        }
        for name, (ref, x, y) in sets.items():
            target = choose(ref, x, y)
            check_pair(target, row["results"][name], {"forward": x, "reverse": y}, ref)
            if name == "paired":
                expected = "forward" if schedule["flip"] else "reverse"
                status = (
                    "abstain"
                    if target["direction"] is None
                    else ("correct" if target["direction"] == expected else "wrong")
                )
                require(
                    expected == row["expected"] and status == row["outcome"],
                    "Unexpected outcome",
                )
                counts[status] += 1
                counts["always_forward"] += int(schedule["flip"])
                rows.append(
                    (i, schedule["origin"], target["direction"], target["reason"])
                )
            else:
                counts[name] += int(target["direction"] is not None)
    require(len(rows) == 32 and counts == result["summary"], "Summary mismatch")
    return rows, counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--build",
        type=Path,
        help="Folder of the 32 source and reference stacks from bridge_sparse.py",
    )
    p.add_argument("--out", type=Path, help="Create a new NPZ from that render folder")
    opts = p.parse_args()
    if bool(opts.build) != bool(opts.out):
        p.error("Use --build with --out")
    if opts.build:
        build(opts.build, opts.out)
    data = arrays(opts.out or ROOT / "pairs.npz")
    rows, counts = replay(data)
    for i, rc, d, why in rows:
        print(f"{i + 1:02d}", *rc, d or "abstain", why)
    print("Replayed 32 pairs and 96 controls", counts)


if __name__ == "__main__":
    main()
