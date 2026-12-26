"""Build the offline label lookup and image comparison from the numerical replay."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from canvas_guard import index
from canvas_score import DATA, KEYS, compare, require


def encode(views):
    # A shared linear display scale for all six views in a window.
    scale = 3 * views["target"].std()
    require(scale > 0, "No display contrast")
    stack = np.stack([views[k] for k in ("target", *KEYS)])
    require(np.isfinite(stack).all(), "Incomplete image support")
    return base64.b64encode(
        np.rint(np.clip(127.5 + stack * (127.5 / scale), 0, 255)).astype("u1").tobytes()
    ).decode("ascii")


def build():
    doc, images = compare()
    require(doc == json.loads((DATA / "scores.json").read_bytes()), "Unexpected scores")
    rows = [
        {"rc": item["origin"], "score": item["detail"], "img": encode(views)}
        for item, views in zip(doc["fields"], images, strict=True)
    ]
    payload = {
        "pairs": index(),
        "windows": rows,
        "keys": KEYS,
        "summary": doc["detail"]["methods"],
    }
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_name("canvas.html.in").read_text()
    require(template.count("%%DATA%%") == 1, "Template error")
    return template.replace("%%DATA%%", text).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--write", type=Path, help="write to a new file instead of verifying"
    )
    args = p.parse_args()
    raw = build()
    if args.write:
        with args.write.open("xb") as f:
            f.write(raw)
    else:
        require(raw == (DATA / "check.html").read_bytes(), "Viewer mismatch")
    print(len(raw), "bytes")
