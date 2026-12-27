# SPDX-License-Identifier: MIT
"""Build a self-contained CT and surface viewer from verified local cubes."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import bounded_ct as bc
import bounded_render as br
import bounded_tiff as bt
import range_recovery as rr

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "results/bounded/inspect.html"


def slug(key):
    return "bounded/" + key.replace("/", "-")


def cubes(folder=None):
    """Only read specific pinned raw members, without extracting archive paths."""
    for key, record in bc.cases().items():
        if not record["available"]:
            continue
        if folder is not None:
            cube = bc.load(Path(folder) / Path(slug(key)).name)
            rr.require(cube.key == key, "Wrong cube in folder.")
        else:
            cube = bc.fixture(key)
        yield cube


def build(folder=None):
    cases = bc.cases()
    windows = br.mesh()["windows"]
    data = {}
    for cube in cubes(folder):
        key = cube.key
        row = cases[key]
        image = bt.tiff(cube)
        rr.require(image.endswith(cube.data), "Unexpected TIFF layout.")
        data[key] = {
            "segment": row["segment"],
            "rc": row["rc"],
            "whole": row["whole"],
            "origin": row["origin_zyx"],
            "grid": windows[key]["xyz"],
            "tiff": base64.b64encode(image).decode("ascii"),
            "sidecar": bt.sidecar(cube).decode("utf-8"),
        }
    rr.require(len(data) == 13, "Incomplete page.")
    return _page(data)


def local_page(data, original_xyz, origin_zyx):
    """Embed user data directly. No pretense of reference verification."""
    volume = np.asarray(data)
    rr.require(
        volume.shape == (64, 64, 64) and volume.dtype == np.uint8, "Expected uint8 ZYX."
    )
    xyz, _ = br.geometry(original_xyz)
    rr.require(xyz.shape == (65, 65, 3), "Expected 65 by 65 XYZ.")
    origin = np.asarray(origin_zyx)
    rr.require(
        origin.shape == (3,)
        and origin.dtype.kind in "ui"
        and (origin >= 0).all()
        and (origin <= 999_937).all(),
        "Expected a native integer ZYX origin.",
    )
    coords = np.where(np.isfinite(xyz), xyz, -1).reshape(-1, 3).tolist()
    raw = base64.b64encode(volume.tobytes(order="C")).decode("ascii")
    return _page({"local": {"origin": origin.tolist(), "dense": coords, "raw": raw}})


def _page(data):
    template = (ROOT / "bounded_view.html.in").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    rr.require(template.count("@DATA@") == 1, "Incomplete page.")
    return template.replace("@DATA@", payload).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--folder",
        type=Path,
        help="Extracted bounded folder instead of the repository ZIP.",
    )
    p.add_argument(
        "--out", type=Path, help="Write a new HTML file instead of comparing."
    )
    args = p.parse_args()
    page = build(args.folder)
    if args.out:
        with args.out.open("xb") as f:
            f.write(page)
    elif page != PAGE.read_bytes():
        raise SystemExit("Viewer differs.")
    print(len(page), sha256(page).hexdigest())
