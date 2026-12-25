"""Rebuild the two-scroll, offline 2024 detector map without model or CT access."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from earlier_predict import ROOT, VIEWS, digest

CASES = {"w016": "PHerc0139", "46527": "PHerc0814"}
GROUPS = ("validation", "separate")
NAMES = {
    "previous": "Earlier CT",
    "unchanged": "Unchanged",
    "axial": "Axial",
    "affine": "Affine",
    "smooth": "Smooth",
    "opposite": "Opposite",
}


def cell_addresses(index):
    """Inclusive pooled UV range and representative center for one 16-pixel cell.

    Pixel p lies at (p + 0.5) × 9596 nm. Cell k spans [k, k+1) × 16 × 7910 nm.
    Ties at a cell boundary go to the cell on the right. The representative
    pixel is the nearest pixel center, breaking a tie toward the larger index.
    """
    width, pitch = 16 * 7910, 9596

    def edge(k):
        return (2 * k * width + pitch - 1) // (2 * pitch)

    return [edge(index), edge(index + 1) - 1, (2 * index + 1) * width // (2 * pitch)]


def layer(case, root=ROOT):
    if case not in CASES:
        raise ValueError("Unknown scroll")
    filename = case + "-plan.json"
    raw = (root / filename).read_bytes()
    freeze = json.loads((root / "freeze.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != freeze["results/earlier/" + filename]:
        raise ValueError("Survey plan differs from the recorded freeze")
    plan = json.loads(raw)
    rows = plan["eligible"]
    counts = {name: plan["counts"][name]["ok_blocks"] for name in GROUPS}
    blocks = [r["block"] for r in rows]
    if (
        plan["case"] != case
        or len({tuple(b) for b in blocks}) != len(rows)
        or any(
            len(b) != 2 or any(type(i) is not int or i < 0 for i in b) for b in blocks
        )
        or [r["group"] for r in rows] != [g for g in GROUPS for _ in range(counts[g])]
        or min(counts.values()) < 1
    ):
        raise ValueError("Expected distinct model windows in both groups")
    receipt = json.loads((root / f"{case}-scores.json").read_bytes())
    with np.load(root / f"{case}-scores.npz", allow_pickle=False) as z:
        arrays = dict(z)
    if (
        set(arrays) != {"block", *VIEWS}
        or arrays["block"].dtype != np.int32
        or arrays["block"].tolist() != blocks
        or {k: digest(a) for k, a in arrays.items()} != receipt
    ):
        raise ValueError("Wrong block coordinates or response hashes")
    scores = {}
    for name in VIEWS:
        a = arrays[name]
        if (
            a.dtype != np.float32
            or a.shape != (len(rows), 4, 4)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected a finite 4 by 4 float32 logit map per window")
        scores[name] = base64.b64encode(a.astype("<f4", copy=False).tobytes()).decode(
            "ascii"
        )
    return {
        "case": case,
        "sample": CASES[case],
        "blocks": blocks,
        "nval": counts["validation"],
        "scores": scores,
    }


def contents(root=ROOT):
    panels = [layer(case, root) for case in CASES]
    maximum = max(max(ij) for panel in panels for ij in panel["blocks"])
    return {
        "panels": panels,
        "names": NAMES,
        "addresses": [cell_addresses(i) for i in range(4 * (maximum + 1))],
    }


def build(root=ROOT):
    payload = json.dumps(contents(root), separators=(",", ":"), allow_nan=False)
    template = (
        Path(__file__).with_name("earlier_view.html.in").read_text(encoding="utf-8")
    )
    marker = "/*MAPS*/{}"
    if template.count(marker) != 1:
        raise ValueError("Missing or repeated insertion point")
    return template.replace(marker, payload.replace("<", r"\u003c")).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT, help="Output directory")
    parser.add_argument("--verify", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    html = build(args.source)
    path = args.out / "review.html"
    if args.verify:
        if html != path.read_bytes():
            raise ValueError("Offline viewer differs")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(html)
    print(len(html), "bytes", hashlib.sha256(html).hexdigest())


if __name__ == "__main__":
    main()
