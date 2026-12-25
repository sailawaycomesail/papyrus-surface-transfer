"""Measure independent level-0 CT correspondences for ten December scan pairs."""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import ct
import numpy as np
import requests
from coarse import preview
from register import match
from scipy.spatial.distance import cdist

OUTPUT = Path(__file__).resolve().parent / "results" / "expansion"
SOURCES = json.loads((OUTPUT / "sources.json").read_text())
N_HEIGHTS = 28
SITES_PER_HEIGHT = 6
EXCLUSION = 320.0


def public_reference(sample):
    """Read the pinned third-party comparison, never copy it to the release."""
    src = SOURCES[sample]
    file = ct.CACHE / (sample + ".json")
    if file.exists():
        raw = file.read_bytes()
    else:
        url = src["comparison_url"]
        org, repo, commit, path = url.split("githubusercontent.com/")[1].split("/", 3)
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=20)
                if r.ok:
                    raw = r.content
                else:
                    backup = (
                        f"https://api.github.com/repos/{org}/{repo}/contents/{path}"
                    )
                    r = requests.get(backup, params={"ref": commit}, timeout=20)
                    r.raise_for_status()
                    raw = base64.b64decode(r.json()["content"])
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    if sha256(raw).hexdigest() != src["comparison_sha256"]:
        raise ValueError(f"Baseline digest mismatch for {sample}")
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
    doc = json.loads(raw)
    if not doc["fixed_volume"].startswith(src["old_id"] + "-"):
        raise ValueError("Reference matrix does not map to original scan")
    return doc


@contextlib.contextmanager
def extra_catalog():
    """Temporarily add the pinned 20 volumes inside this standalone CLI process."""
    with patch.dict(ct.catalog(), {s: rec["volumes"] for s, rec in SOURCES.items()}):
        yield


def sites(sample, source, ref):
    """Training and tests use source geometry only, with published locations vetoed."""
    rng = np.random.default_rng(261225 + int(sample[5:]))
    avoid = np.asarray(ref["fixed_landmarks"])
    full = (source > 60).mean(axis=(1, 2)) > 0.04
    runs = np.flatnonzero(np.diff(np.r_[False, full, False])).reshape(-1, 2)
    lo, hi = max(runs, key=lambda r: r[1] - r[0])
    pad = max(5, (hi - lo) * 0.035)
    heights = np.linspace((lo + pad) / 2, (hi - pad) / 2, N_HEIGHTS).round().astype(int)
    if np.diff(heights).min() < 3:
        raise ValueError(
            "Selected axial ranges too close for independent search windows"
        )
    for k, z in enumerate(heights):
        plane = source[2 * z : 2 * z + 2].mean(axis=0)
        h, w = np.array(plane.shape) // 2
        blocks = plane[: 2 * h, : 2 * w].reshape(h, 2, w, 2).mean(axis=(1, 3))
        choices = np.argwhere(blocks >= max(45, np.percentile(blocks, 99.2) * 0.72))
        xyz = np.column_stack((choices[:, ::-1], np.full(len(choices), z))) * 64 + 31.5
        choices = choices[cdist(xyz, avoid).min(axis=1) > EXCLUSION]
        if len(choices) < SITES_PER_HEIGHT:
            raise ValueError(f"Insufficient tissue at source chunk z={z}")
        test = k % 3 == 1
        # Training represents both center and extremes. Held-out tissue is sampled
        # uniformly among bright, unoccupied, eligible blocks at an unused height.
        if test:
            picked = choices[rng.choice(len(choices), SITES_PER_HEIGHT, replace=False)]
        else:
            picked = [
                choices[np.argmin(np.linalg.norm(choices - choices.mean(0), axis=1))]
            ]
            while len(picked) < SITES_PER_HEIGHT:
                distance = cdist(choices, picked).min(axis=1)
                found = (
                    np.argmax(distance)
                    if len(picked) < 4
                    else rng.choice(np.flatnonzero(distance >= distance.max() * 0.45))
                )
                picked.append(choices[found])
        for y, x in picked:
            yield "test" if test else "train", tuple(map(int, (z, y, x)))


def measure_one(old, new, item):
    p = match(old, new, 0, item)
    idx = item[1]
    old_block = old.chunk(idx)
    new_window = new.box(np.asarray(idx) * 64 - [64, 0, 0], (192, 64, 64))
    p["old_block_sha256"] = sha256(old_block).hexdigest()
    p["new_window_sha256"] = sha256(new_window).hexdigest()
    return p


def collect(sample, workers):
    src = SOURCES[sample]
    old_id, new_id = src["old_id"], src["new_id"]
    ref = public_reference(sample)
    with extra_catalog():
        old, new = [ct.Volume(sample, ident) for ident in [old_id, new_id]]
        a = preview(sample, old_id)
    selection = list(sites(sample, a, ref))
    points = []
    print(sample, "measuring", len(selection), "locations", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for p in pool.map(partial(measure_one, old, new), selection):
            points.append(p)
            if len(points) % 24 == 0:
                print(
                    sample,
                    len(points),
                    "accepted",
                    sum(q["reliable"] for q in points),
                    flush=True,
                )
    data = {
        "sample": sample,
        "old_id": old_id,
        "new_id": new_id,
        "source_shape_zyx": old.shape,
        "target_shape_zyx": new.shape,
        "source_preview_sha256": sha256(a).hexdigest(),
        "points": points,
    }
    # Preserve the published snapshot if a cloud object has been replaced.
    archive = OUTPUT / f"{sample}.json"
    if archive.exists():
        old_record = json.loads(archive.read_text())
        identity = ("old_xyz", "split", "old_block_sha256", "new_window_sha256")
        before = [[p[k] for k in identity] for p in old_record["points"]]
        after = [[p[k] for k in identity] for p in points]
        if (
            old_record["source_preview_sha256"] != data["source_preview_sha256"]
            or before != after
        ):
            raise ValueError(
                "Decoded CT blocks or sampled locations disagree with archived digests"
            )
    folder = OUTPUT / "measurements"
    folder.mkdir(exist_ok=True)
    (folder / f"{sample}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="*", help="Default is all ten pairs.")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = parser.parse_args()
    failed = {}
    for name in args.samples or SOURCES:
        try:
            collect(name, args.workers)
        except (ValueError, OSError, requests.RequestException) as exc:
            failed[name] = str(exc)
            print(name, repr(exc), flush=True)
    if failed:
        raise SystemExit(f"Incomplete pairs: {failed}")
