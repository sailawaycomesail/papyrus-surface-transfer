# SPDX-License-Identifier: MIT
"""Build a fully offline inspection of one registered PHerc0814 example."""

import json
from base64 import b64encode
from pathlib import Path

import physical as ph


def build(site=ph.EXAMPLE):
    data = ph.example(site)
    _image, valid = ph.layers(data)
    record = ph.catalog()[site]
    packet = {
        "site": site,
        "origin": record["origin_rc"],
        "corner": record["origin_zyx"],
        "support": int(valid.sum()),
        "volume": "20261223201937",
    }
    for k in ("ct", "xyz", "normals", "layers"):
        arr = data[k]
        packet[k] = b64encode(
            arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes()
        ).decode("ascii")
    template = (
        Path(__file__).with_name("physical_view.html.in").read_text(encoding="utf-8")
    )
    ph.require(template.count("##DATA##") == 1, "Missing data slot.")
    return template.replace(
        "##DATA##", json.dumps(packet, separators=(",", ":"), allow_nan=False)
    ).encode("utf-8")


if __name__ == "__main__":
    result = build()
    ph.require(
        result == (ph.ROOT / "depth.html").read_bytes(), "Viewer differs from source."
    )
    print(ph.digest(result))
