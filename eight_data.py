"""Shared NumPy-only integrity checks for PHerc0841, before reading any classes."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from nine_overlap import digest, require, windows

ROOT = Path(__file__).resolve().parent / "results" / "eight"


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False), file=f)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def check(name):
    for path, h in read(ROOT / name).items():
        require(pin(ROOT.parents[1] / path) == h, "Input changed: " + path)


def save(path, **kwargs):
    with path.open("xb") as f:
        np.savez_compressed(f, **kwargs)


def read_maps(path, **pins):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(pins), "Unexpected archive entries")
        arrays = {k: f[k] for k in pins}
    require(all(digest(a) == pins[k] for k, a in arrays.items()), "Map digest changed")
    return arrays


def geometry_valid(gates, fields, order):
    require(
        gates.dtype == bool
        and gates.shape == (len(fields), 6, 128, 128)
        and gates[:, :2].all(),
        "Invalid support",
    )
    for gate, row in zip(gates, fields, strict=True):
        require(
            {k: digest(a) for k, a in zip(order[2:], gate[2:], strict=True)}
            == row["mask_hashes"],
            "Geometry changed",
        )


def inputs(folder, seg, fields=True):
    plan = read(ROOT / "plan.json")
    entry = plan["segments"][seg]
    data = read(folder / (seg + "-study.json"))
    require(plan["order"] == data["order"] and data["segment"] == seg, "Wrong views")
    gates = read_maps(folder / (seg + "-valid.npz"), valid=data["valid"])["valid"]
    geometry_valid(gates, entry["fields"], plan["order"])
    require(
        len(data["donor"]) == entry["summary"]["chunks"]
        and len(data["layers"]) == len(gates),
        "Missing sources",
    )
    stacks = []
    origins = []
    for i, (item, row) in enumerate(zip(data["fields"], entry["fields"], strict=True)):
        require(item["origin"] == row["origin"], "Field order changed")
        origins.append(tuple(item["origin"]))
        if fields:
            a = np.load(folder / "fields" / seg / f"{i:03d}.npy", allow_pickle=False)
            require(
                a.shape == (6, 21, 128, 128)
                and a.dtype == np.uint8
                and digest(a) == item["ct"],
                "Different input stack",
            )
            require(
                not np.any(a * (~gates[i, :, None]))
                and np.array_equal(a[2], a[1] * gates[i, 2]),
                "Gated CT changed",
            )
            stacks.append(a)
    return origins, stacks, gates


def scores(folder, seg):
    origins, _, valid = inputs(folder, seg, False)
    info = read(folder / (seg + "-scores.json"))
    plan = read(ROOT / "plan.json")
    roster = windows(origins)
    require(
        info["order"] == plan["order"]
        and info["study"] == pin(folder / (seg + "-study.json"))
        and len(roster) == plan["segments"][seg]["summary"]["contexts"]
        and [tuple(a["origin"]) for a in info["windows"]] == list(roster),
        "Prediction metadata differs",
    )
    out = {}
    for name in ("fixed", "overlap"):
        pins = {name: info[name]}
        if name == "overlap":
            pins["count"] = info["count"]
        arrays = read_maps(folder / (seg + "-" + name + ".npz"), **pins)
        a = arrays[name]
        require(
            a.shape == valid.shape
            and a.dtype == np.float32
            and np.isfinite(a).all()
            and a.min() >= 0
            and a.max() <= 1,
            "Bad scores",
        )
        out[name] = a
    hashes = {tuple(a["origin"]): a["scores"] for a in info["windows"]}
    require(
        all(hashes[k] == digest(a) for k, a in zip(origins, out["fixed"], strict=True)),
        "Fixed scores differ",
    )
    count = arrays["count"]
    require(
        count.dtype == np.uint8
        and count.shape == valid[:, 0].shape
        and count.min() >= 1
        and count.max() <= 4
        and not out["overlap"][~valid].any(),
        "Context or gating error",
    )
    return origins, valid, out, count
