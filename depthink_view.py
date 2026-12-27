# SPDX-License-Identifier: MIT
"""Build a portable page-order exercise with four precomputed detector pairs."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from depthink import ROOT, digest, example, require


def build():
    meta = json.loads((ROOT / "consumer.json").read_bytes())["fields"]
    payload = {}
    for key in "ABCD":
        x, card = example(key)
        row = meta[key]
        with np.load(ROOT / (key + ".npz"), allow_pickle=False) as z:
            for k, h in row["arrays"].items():
                require(digest(z[k]) == h, "Changed data for " + key)

            def b64(a):
                return base64.b64encode(a.tobytes()).decode("ascii")

            valid = z["valid"]
            known = z["known"] & valid
            require(
                int((known & z["labels"]).sum()) == row["positives"], "Invalid support"
            )
            payload[key] = {
                "ct": b64(x),
                "card": card,
                "origin": row["origin_rc"],
                "valid": b64(valid),
                "marks": b64(
                    np.where(known, z["labels"].astype(np.uint8), 2).astype(np.uint8)
                ),
                "supports": row["supervised"],
                "positives": row["positives"],
                "scores": [b64(z[v].astype("<f4")) for v in ("reverse", "forward")],
                "ap": [row[v]["ap"] for v in ("reverse", "forward")],
            }
    path = Path(__file__).with_name("depthink_view.html.in")
    html = path.read_text(encoding="utf-8")
    require(html.count("@@DATA@@") == 1, "Viewer template missing")
    return html.replace(
        "@@DATA@@", json.dumps(payload, allow_nan=False, separators=(",", ":"))
    ).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    arg = parser.parse_args()
    data = build()
    if arg.out is not None:
        with arg.out.open("xb") as f:
            f.write(data)
    else:
        require(
            (ROOT / "order.html").read_bytes() == data,
            "Viewer differs from the rebuild.",
        )
    print(len(data), "bytes")
