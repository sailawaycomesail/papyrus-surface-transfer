"""Build the self-contained CT slice browser from the frozen prospective windows."""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from coverage_measure import pixels
from coverage_plan import ROOT, SAMPLES, digest, path_for, verify_freeze
from coverage_score import observations
from ct import Volume
from expand_measure import extra_catalog
from PIL import Image
from selected_support import read

RADIUS = 18
SIDE = 2 * RADIUS + 1
TEMPLATE = Path(__file__).with_name("coverage_gallery.html.in")
DEST = ROOT / "inspect.html"


def planes():
    v, u = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1]
    zero = np.zeros_like(u)
    return np.array([np.stack((u, v, zero), axis=-1), np.stack((u, zero, v), axis=-1)])


OFFSETS = planes()


def cross_sections(row, source, target):
    """Two orthogonal views at each actual vertex, same 0–255 scaling for all crops."""
    origin = (np.asarray(row["block_zyx"]) - [1, 0, 0]) * 64
    first = np.asarray(row["source"])
    second = np.asarray(row["selected"])
    views = []
    for cube, center in ((source, first), (target, first), (target, second)):
        values = pixels(cube, OFFSETS + center, origin)
        if values is None:
            raise ValueError("Crop outside frozen volume window")
        views.append(np.rint(values).clip(0, 255).astype("u1"))
    return np.stack(views, axis=1)


def pack(tiles):
    if tiles.shape != (2, 3, SIDE, SIDE) or tiles.dtype != np.uint8:
        raise ValueError("Expected six grayscale frames")
    montage = tiles.transpose(0, 2, 1, 3).reshape(2 * SIDE, 3 * SIDE)
    stream = BytesIO()
    Image.fromarray(montage).save(stream, format="PNG", compress_level=4)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def render(sample):
    rows = observations(sample)
    doc = read(path_for(sample))
    with extra_catalog():
        volumes = [Volume(sample, doc[k]) for k in ("source", "target")]
    values = []
    for row in rows:
        origin = (np.asarray(row["block_zyx"]) - [1, 0, 0]) * 64
        a, b = [vol.box(origin, (192, 64, 64)) for vol in volumes]
        if (
            sha256(a).hexdigest() != row["source_sha256"]
            or sha256(b).hexdigest() != row["target_sha256"]
        ):
            raise ValueError("Different CT bytes")
        values.append(pack(cross_sections(row, a, b)))
    print(sample, "rendered", len(values), "sites", flush=True)
    return dict(plan_sha256=digest(path_for(sample)), images=values)


def build(cache=None):
    verify_freeze()
    records = []
    for name in SAMPLES:
        doc = read(path_for(name))
        if cache is None:
            imgs = render(name)
        else:
            imgs = read(cache / (name + ".json"))
            if digest(path_for(name)) != imgs["plan_sha256"]:
                raise ValueError("Unmatched gallery cache")
        for row, data in zip(observations(name), imgs["images"], strict=True):
            rec = {
                k: row[k]
                for k in (
                    "sample",
                    "segment",
                    "rc",
                    "arm",
                    "flags",
                    "index",
                    "source",
                    "selected",
                    "forward",
                    "reciprocal",
                    "supported",
                    "peak",
                    "reverse_peak",
                    "possible_blank",
                    "closure",
                    "error",
                    "cube_selected",
                    "cube_unchanged",
                    "uv_selected",
                    "uv_unchanged",
                )
            }
            rec.update(
                old_id=doc["source"],
                new_id=doc["target"],
                method=doc["model"],
                png=data,
            )
            records.append(rec)
    raw = json.dumps(records, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = TEMPLATE.read_text()
    if template.count("/*DATA*/[]") != 1:
        raise ValueError("Invalid template")
    DEST.write_text(template.replace("/*DATA*/[]", raw))
    print("Wrote", len(records), "sites to", DEST)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache",
        type=Path,
        help="Read or store pre-rendered windows in a separate scratch directory",
    )
    ap.add_argument("--sample", choices=SAMPLES, help="Render one sample to --cache")
    args = ap.parse_args()
    if args.sample:
        if not args.cache:
            ap.error("Give a --cache folder for one sample")
        verify_freeze()
        args.cache.mkdir(parents=True, exist_ok=True)
        (args.cache / (args.sample + ".json")).write_text(
            json.dumps(render(args.sample))
        )
    else:
        build(args.cache)
