"""Turn exact, common-support detail planes into a local comparison page."""

import base64
import json
from pathlib import Path

import numpy as np

from paired_layers import DATA, detail, plan
from paired_coords import VIEWS, check


def scaled(stack, mask):
    values = detail(stack, mask)
    bound = 3 * float(values[0, mask].std())
    check(bound > 0 and mask.all(), "Viewer requires complete, nonconstant support")
    return np.rint((np.clip(values / bound, -1, 1) + 1) * 127.5).astype("u1")


def gallery(doc, pictures):
    lookup = {
        (v["segment"], w["stratum"]): w
        for v in plan()["segments"]
        for w in v["windows"]
    }
    rows = []
    for row, (image, mask) in zip(doc["rows"], pictures, strict=True):
        w = lookup[row["segment"], row["stratum"]]
        r = {**row, "geometry": w["geometry"], "chunks": w["chunks"]}
        if "failure" not in row:
            r["img"] = base64.b64encode(scaled(image, mask).tobytes()).decode("ascii")
        rows.append(r)
    data = json.dumps(
        {"rows": rows, "views": VIEWS}, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("paired_render.html.in").read_text()
    check(template.count("%%DATA%%") == 1, "Missing insertion point")
    return template.replace("%%DATA%%", data).encode()


if __name__ == "__main__":
    from paired_window import Inputs, run

    rendered = gallery(*run(Inputs()))
    check((DATA / "compare.html").read_bytes() == rendered, "Comparison page mismatch")
    print(len(rendered), "bytes")
