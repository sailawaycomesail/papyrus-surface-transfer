"""Pinned sources and native, unchanged TIFXYZ controls for the two local registrations."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent / "results" / "local"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SAMPLES = ("PHerc0343", "PHerc0343P")
PINS = {
    "provenance.json": "5404b7cfc288dcb212887d60faa185b959a24dc54e7820e690750568b7f89fde",
    "test_measurements.json": "490c68010e947d390e63a7a91b0f14072008640a2c62ca4748b907fbed74f047",
    "train_measurements.json": "7a0fa1781caa9ef56b11b50fc1250d1586085e6c4cc4a48424034e28e53340b0",
    "test_bytes.json": "cee8071c4ba52649595a0b5ceb2abce7d1c4a91c23bb74c86ec5fef3d90adb34",
    "train_bytes.json": "b5cb868ccd3d40b9cd9d2d2072063dffd1db48243c2e5468835b10089fcf3987",
    "inventory.json": "09b53b84d06b6646f730c56fca96bcbfa790644f29089031c94e729598b6a766",
    "measurement.md": "cbb73594102d6d3ef7a5a811494242861083fe6e5d59a91d82d5bfddbe34bd7c",
    "protocol.md": "1413c68216e623a2e4bdc436597443029020ac628995bc2b95e31473a6d965b7",
    "roster.json": "680e774d5043d0d9e993ddf73748dac24146fcd3aeea870f82e7a3c4f4ad5fd2",
    "scans.json": "82a123d480f3c216ec8e0862f17b29d7bb88c52598195487da258452905d2a12",
    "source.json": "2a260b318d8e3ff9f44a5a1f75c2443d71da8984f6b084468a7eec38af36cdac",
    "testing.json": "fd93ab75e34018ba4f262bc90cd7b5af560e3093312e613badfabf96029c658f",
    "training.json": "d2628eb8a67d64ff1484418275a1cb0d83b478ceb17a2c5e0aa183a95470a883",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return raw


def load(name):
    """Load one of the pinned study JSONs by basename, e.g. load('roster')."""
    filename = name + ".json"
    return json.loads(checked(ROOT / filename, PINS[filename]))


def scan(sample, side):
    """Return an exact level-zero scan descriptor. Side is 'old' or 'new'."""
    if sample not in SAMPLES or side not in {"old", "new"}:
        raise ValueError("Unknown sample or scan role")
    record = load("scans")[sample][side]
    raw = (
        json.dumps(record["header"], indent=2).encode()
        + b"\n" * record["final_newline"]
    )
    if digest(raw) != record["sha256"]:
        raise ValueError("Inconsistent scan header")
    return record


def grid(sample, segment):
    """Read and authenticate one native H × W × XYZ float32 grid. Holes are (-1,-1,-1)."""
    mesh = load("source")[f"{sample}/{segment}"]
    if sample not in SAMPLES or not str(segment).isdecimal() or len(str(segment)) != 14:
        raise ValueError("Invalid mesh identity")
    folder = ROOT / "source" / sample / str(segment)
    parts = {name: checked(folder / name, pin) for name, pin in mesh["sha256"].items()}
    header = json.loads(parts["meta.json"])
    xyz = np.stack(
        [tifffile.imread(io.BytesIO(parts[f"{axis}.tif"])) for axis in "xyz"], axis=-1
    )
    if xyz.ndim != 3 or xyz.dtype != np.float32 or not np.isfinite(xyz).all():
        raise ValueError("Invalid TIFXYZ components")
    keep = (xyz >= 0).all(-1)
    if (
        not keep.any()
        or not (xyz[~keep] == -1).all()
        or header["format"] != "tifxyz"
        or header["scale"] != [0.05, 0.05]
        or not np.array_equal(header["bbox"], [xyz[keep].min(0), xyz[keep].max(0)])
    ):
        raise ValueError("Invalid native controls, bounds or grid scale")
    return xyz
