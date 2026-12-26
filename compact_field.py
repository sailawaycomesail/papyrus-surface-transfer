# SPDX-License-Identifier: MIT
"""Plan or build a PHerc0343P crop with fewer source blocks. Offline without --fetch."""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import field_desktop
import fieldmap_build as primary
import fieldmap_geometry as geo
import fine_projection as fine
import fine_reader as raw
import numpy as np
import requests
from field_return import require
from local_source import checked

ROOT = Path(__file__).resolve().parent / "results" / "compact"
HISTORY = "4db6d41d8abcc4eec00137b3a2752437aa0d9aa2cb07d0fc819e63d674117d41"
TRIAL = "48b6b4b98666d92d921f1c8f94b1068e2474f411002334423b275ece033b2df5"
CREDIT = "PHerc0343P, Vesuvius Challenge and contributors, CC BY-NC 4.0. Crop planning and checks by OpenAI Codex agents."


def history():
    """The one HTTP failure is an observation, never a rule for selecting an origin."""
    return json.loads(checked(ROOT / "history.json", HISTORY))


def shift(start_zyx, shape_zyx, patch_xyz):
    """Minimize touched chunks, then movement, then signed shift on each axis."""
    start, shape = map(np.asarray, (start_zyx, shape_zyx))
    xyz = np.asarray(patch_xyz, dtype=float)
    require(
        start.shape == shape.shape == (3,)
        and all(a.dtype.kind in "iu" for a in (start, shape))
        and (start >= 0).all()
        and (start < raw.SHAPE).all()
        and (shape > 0).all()
        and (shape <= 640).all()
        and int(np.prod(shape.astype(int))) <= 64 * 1024**2
        and xyz.shape == (5, 5, 3)
        and np.isfinite(xyz).all()
        and (xyz >= 0).all()
        and (xyz[..., ::-1] < raw.SHAPE).all(),
        "Invalid canonical crop or controls",
    )
    start, shape = start.astype(int), shape.astype(int)
    pts = xyz[..., ::-1]
    low = np.floor(pts.min((0, 1))).astype(int) - 24
    high = np.ceil(pts.max((0, 1))).astype(int) + 25
    slack = shape - (high - low)
    require(
        (start + shape <= raw.SHAPE).all()
        and (shape % 16 == 0).all()
        and ((slack >= 0) & (slack < 16)).all()
        and np.array_equal(start, low - slack // 2),
        "Expected the centered crop with the complete 24-voxel guard",
    )
    moves = []
    for a, b, l, h, limit in zip(
        start, start + shape, low, high, raw.SHAPE, strict=True
    ):
        # The product of three positive chunk counts is minimized axis by axis.
        left = max(int(h - b), -int(a))
        right = min(int(l - a), int(limit - b))

        def score(d, a=a, b=b):
            return ((b + d - 1) // raw.SIDE - (a + d) // raw.SIDE + 1, abs(d), d)

        moves.append(min(range(left + left % 2, right + 1, 2), key=score))
    origin = start + moves
    local = (pts - origin).astype("<f4")
    require(
        np.array_equal(local.astype(float) + origin, pts)
        and np.array_equal(np.rint(local) + origin, np.rint(pts - start) + start),
        "Changed a control or rounded address",
    )
    return moves


def plan(segment, center):
    """No CT access. Omit the build when every original block is still needed."""
    g = geo.geometry(geo.ROOT, segment)
    origin, shape = g.envelope(center)
    patch = g.original["fine"][geo.square(g.shape, center, 2)]
    a = origin[::-1]
    delta = shift(a, shape, patch)
    first = [a, np.add(a, shape).tolist()]
    box = (np.asarray(first) + delta).tolist()
    before, after = (raw.prepare([v]) for v in (first, box))
    old, new = set(before["objects"]), set(after["objects"])
    require(new <= old and (first == box) == (old == new), "Invalid source subset")
    return {
        "segment": segment,
        "center_rc": list(center),
        "canonical_box_zyx": first,
        "box_zyx": box,
        "origin_xyz": box[0][::-1],
        "shape_zyx": shape,
        "shift_zyx": delta,
        "canonical_chunks": before["chunk_count"],
        "chunks": after["chunk_count"],
        "saved_bytes": (len(old) - len(new)) * raw.CHUNK_BYTES,
        "grid_origin_rc": [int(x) - 2 for x in center],
        "scale": list(geo.FINE),
        "source_plan": after,
        "avoided_keys": sorted(old - new),
        "credit": CREDIT,
    }


def _targets(reader, missing):
    for dest in [reader._path(k).parent for k in missing] + [reader.cache / "receipts"]:
        for node in [dest, *dest.parents]:
            require(
                not node.is_symlink() and (not node.exists() or node.is_dir()),
                "Invalid cache path",
            )


def build(
    segment,
    center,
    *,
    cache=None,
    fetch=False,
    max_mib=None,
    output=None,
    appimage=None,
):
    """Only read a new source with explicit permission and a sufficient payload cap."""
    require(
        type(fetch) is bool
        and (
            (fetch and type(max_mib) is int and max_mib > 0)
            or (not fetch and max_mib is None)
        ),
        "Use --fetch with a positive --max-mib",
    )
    require(not fetch or cache is not None, "Supply --cache with --fetch")
    cache, output, appimage = primary._paths(cache, output, appimage)
    info = plan(segment, center)
    if fetch or output is not None:
        require(
            info["saved_bytes"] > 0,
            "No saving at this center. Use fieldmap_build.py instead.",
        )
    prior = history()
    # Keep the original 1,158-block history separate from the later source trial.
    trial = json.loads(checked(ROOT / "trial/objects.json", TRIAL))["sha256"]
    require(
        len(trial) == 169
        and trial.get(raw.HEADER) == raw.HEADER_PIN
        and set(trial).isdisjoint(prior["sha256"]),
        "Unexpected trial source pins",
    )
    pins = {**prior["sha256"], **trial}
    budget = (max_mib or 0) * primary.MIB
    reader = None if cache is None else primary._Reader(cache, budget, pins)
    source = info["source_plan"]
    missing, unknown = primary._inspect(reader, source, pins)
    needed = sum(raw._size(k) for k in missing)
    info.update(
        known_http_failure=prior["failed"]
        if prior["failed"]["key"] in source["objects"] + info["avoided_keys"]
        else None,
        cache_checked=cache is not None,
        missing_before=missing,
        missing_bytes_before=needed,
        required_mib=primary._mib(needed),
        new_unpinned=unknown,
        built=False,
    )
    if fetch:
        require(needed <= budget, f"Need {needed} payload bytes. No requests sent.")
        if missing:
            _targets(reader, missing)
            receipt = reader.fetch([info["box_zyx"]])
            require(
                receipt["plan"] == source and receipt["sha256"] == reader.reads,
                "Source receipt changed",
            )
    info.update(
        sha256=dict(reader.reads) if reader else {},
        charged_bytes=budget - reader.remaining if reader else 0,
    )
    info["verified"] = set(info["sha256"]) == set(source["objects"])
    require(not fetch or info["verified"], "Incomplete source set")
    if output is None:
        return info
    require(
        info["verified"],
        "Incomplete cache. No missing or padding blocks may be substituted.",
    )
    ct = reader.read(*info["box_zyx"])
    require(
        reader.reads == info["sha256"]
        and list(ct.shape) == info["shape_zyx"]
        and ct.dtype == np.uint8
        and np.any(ct),
        "Unexpected or empty CT",
    )
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "field"
        spec = primary._write(stage, info, ct)
        if appimage is not None:
            desktop = Path(tmp) / "project"
            info["desktop"] = field_desktop.build(stage, desktop, appimage)
            stage = desktop
        primary._validate(stage, info, spec, ct)
        fine.publish(stage, output)
    info["built"] = True
    return info


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("segment")
    cli.add_argument("row", type=int)
    cli.add_argument("col", type=int)
    cli.add_argument("--cache", type=Path, help="Dedicated fine scan cache")
    cli.add_argument(
        "--fetch", action="store_true", help="Allow missing native source reads"
    )
    cli.add_argument(
        "--max-mib", type=int, help="New payload limit including the scan header"
    )
    cli.add_argument(
        "--output", type=Path, help="New directory. Omit to plan or cache only."
    )
    cli.add_argument(
        "--appimage",
        type=Path,
        help="Use the pinned Linux VC3D image for a writable project",
    )
    a = cli.parse_args()
    try:
        info = build(
            a.segment,
            [a.row, a.col],
            cache=a.cache,
            fetch=a.fetch,
            max_mib=a.max_mib,
            output=a.output,
            appimage=a.appimage,
        )
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        sqlite3.Error,
        subprocess.SubprocessError,
        RuntimeError,
        requests.RequestException,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(info, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
