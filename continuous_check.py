"""Replay the five seam comparisons offline and optionally score local annotations."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile

from continuous_blend import encode, region
from continuous_metrics import annotated, engineering, filtered
from continuous_region import ROOT, digest, read
from continuous_study import DEMO, MONITORED

CONTROLS = ("uniform", "isolated_offset", "uniform_offset", "blended_offset")
ARMS = ("isolated", "uniform", "blended", "blur")
PANELS = {"w016": "cross", "46527": "replica"}


def require(condition, error):
    if not condition:
        raise ValueError(error)


def checked(path, keys, shape, expected):
    with np.load(path, allow_pickle=False) as f:
        require(set(f.files) == set(keys) and len(f.files) == len(keys), path.name)
        data = dict(f)
    for key, value in data.items():
        dtype = {"ct": "uint8", "support": "bool"}.get(key, "<f4")
        require(
            value.shape == tuple(shape)
            and value.dtype == np.dtype(dtype)
            and expected[key] == digest(value),
            f"Unexpected {key} in {path.name}",
        )
    return data


def compare(a, b, key):
    """Allow only tiny rounding differences in derived statistics."""
    if isinstance(b, dict):
        require(isinstance(a, dict) and a.keys() == b.keys(), key)
        for k in b:
            compare(a[k], b[k], f"{key}.{k}")
    elif isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{key}[{i}]")
    elif isinstance(b, float):
        require(np.isclose(a, b, atol=1e-12, rtol=1e-12), key)
    else:
        require(a == b, key)


def validate_fields():
    records = read(ROOT / "reports.json")
    plan = read(ROOT / "plan.json")["rows"]
    index = read(ROOT / "index.json")
    require(len(plan) == len(index) == 5, "Expected five fields")
    for row, item in zip(plan, index, strict=True):
        name = row["id"]
        path = ROOT / (name + ".npz")
        require(
            item
            == {k: row[k] for k in ("id", "case", "origin_rc", "shape_rc", "group")}
            | {"sha256": sha256(path.read_bytes()).hexdigest()},
            name,
        )
        report = records[name]
        outputs = report["outputs"]
        shape = row["shape_rc"]
        data = checked(path, DEMO, shape, outputs)
        data.update(checked(ROOT / (name + "-controls.npz"), CONTROLS, shape, outputs))
        image = tifffile.imread(ROOT / (name + ".tif"))
        require(
            image.dtype == np.uint8
            and digest(image) == outputs["uint8"]
            and np.array_equal(image, encode(data["blended"])),
            name + " byte map",
        )
        require(digest(filtered(data["isolated"])) == outputs["blur"], name + " blur")
        result = engineering(data, row["origin_rc"])
        compare(result, report["engineering"], name)
        print(
            name,
            result["pixels"],
            "pixels",
            *(f"{m} {result[m]['at_128']['ratio']:.3f}" for m in ARMS),
        )


def subset(base, case):
    """Extract only the original validation tiles, in original order."""
    locations = read(ROOT.parent / PANELS[case] / "origins.json")
    tiles = {}
    for row in MONITORED:
        if row["case"] != case:
            continue
        root = base / row["id"]
        with np.load(root / "maps.npz", allow_pickle=False) as z:
            data = {k: z[k] for k in ARMS}
        start = row["origin_rc"]
        for i, p in enumerate(locations):
            if all(
                0 <= v - o <= n - 128
                for v, o, n in zip(p, start, row["shape_rc"], strict=True)
            ):
                require(i not in tiles, "Overlapping validation regions")
                sl = region(start, p, (128, 128))
                tiles[i] = {k: data[k][sl] for k in ARMS}
    require(len(tiles) == len(locations), "Incomplete prediction set")
    return {k: np.stack([tiles[i][k] for i in range(len(locations))]) for k in ARMS}


def validate_monitored(labels=None, base=None, symmetry=None):
    manifest = read(ROOT / "scores.json")
    extra = read(ROOT / "symmetry.json")
    for name, folder, reference in (
        ("forward", base, read(ROOT / "known.json")),
        ("d4", symmetry, extra["metrics"]),
    ):
        for i, (case, panel) in enumerate(PANELS.items()):
            parent = ROOT.parent / panel
            locations = read(parent / "origins.json")
            filename = f"{case}-{name}.npz"
            data = checked(
                ROOT / filename, ARMS, (len(locations), 128, 128), manifest[filename]
            )
            if folder is not None:
                replay = subset(folder, case)
                for key in ARMS:
                    np.testing.assert_array_equal(data[key], replay[key])
            if labels:
                with np.load(labels[i], allow_pickle=False) as f:
                    y = f["truth"]
                    require(
                        f["origin_rc"].tolist() == locations
                        and digest(y)
                        == read(parent / "counts.json")["array_sha256"]["truth"],
                        "Incorrect local labels or tile order",
                    )
                result = annotated(y, data)
                compare(result, reference[case], filename)
                print(
                    case,
                    name,
                    "pooled AP",
                    *(f"{k} {result['all'][k]['pooled']['ap']:.5f}" for k in ARMS),
                )


def validate_replay(folder, d4=False):
    if d4:
        reference = read(ROOT / "symmetry.json")["reports"]
    else:
        reference = read(ROOT / "reports.json")
    for key, expected in reference.items():
        if d4:
            require(
                expected["inputs"] == read(ROOT / "reports.json")[key]["inputs"],
                key + " inputs",
            )
        p = folder / key
        report = read(p / "report.json")
        require(report.pop("id") == key, key)
        compare(report, expected, key)
        for k, h in expected["inputs"]["arrays"].items():
            require(
                digest(np.load(p / (k + ".npy"), allow_pickle=False)) == h,
                key + " " + k,
            )
        with np.load(p / "maps.npz", allow_pickle=False) as f:
            require(
                {k: digest(f[k]) for k in f.files} == expected["outputs"],
                key + " output",
            )
    print("Verified", len(reference), "complete replay regions")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, help="Optional full continuous_study.py replay")
    p.add_argument(
        "--symmetry", type=Path, help="Optional three-region exploratory replay"
    )
    p.add_argument("--labels", nargs=2, type=Path, metavar=("W016_NPZ", "46527_NPZ"))
    a = p.parse_args()
    validate_fields()
    if a.base:
        validate_replay(a.base)
    if a.symmetry:
        validate_replay(a.symmetry, True)
    validate_monitored(a.labels, a.base, a.symmetry)
    print(
        "Score arrays verified.",
        "Local metrics verified." if a.labels else "No annotations read.",
    )


if __name__ == "__main__":
    main()
