"""Render and assess the fixed PHerc0009B direction-test fields. No class inputs."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bridge_cli import render
from bridge_crop import save_volume
from bridge_depth import select
from bridge_protocol import ROOT, box, params, parent, patch, schedule
from bridge_volume import correlation, digest, read, require
from mesh import save_grid
from nine_render import DEC, access, layer, load_box, scan


def check():
    src = ROOT.parents[1]
    for key, h in read(ROOT / "freeze.json").items():
        require(
            sha256((src / key).read_bytes()).hexdigest() == h,
            "Frozen input differs " + key,
        )
    p = read(ROOT / "protocol.json")
    require(schedule() == p, "Different study addresses")
    return p


def prepare(folder, cli, fetch):
    """Use the official CPU program, one unrotated TIFF render per location."""
    p = check()
    recipe = params()
    folder.mkdir(parents=True)
    grid = parent()
    with access(fetch):
        volume = scan(DEC)
        for i, row in enumerate(p["fields"]):
            origin = row["origin"]
            s, start, lo, hi = patch(grid, origin)
            require(
                row["grid"] == digest(s) and row["grid_start"] == start.tolist(),
                "Local control drift",
            )
            ref, layer_pin = layer(origin)
            (data, base), pins = load_box(volume, box(lo, hi))
            vol = data[tuple(map(slice, lo[::-1] - base, hi[::-1] - base))].copy()
            require(vol.shape == tuple((hi - lo)[::-1]), "Scan crop clipped")
            with TemporaryDirectory(dir=folder) as td:
                d = Path(td)
                save_volume(d / "crop.zarr", vol, 8.64)
                save_grid(
                    d / "surface.tifxyz",
                    s,
                    {"type": "seg", "format": "tifxyz", "scale": [0.2, 0.2]},
                    {
                        "bbox": [
                            s.min(axis=(0, 1)).tolist(),
                            s.max(axis=(0, 1)).tolist(),
                        ]
                    },
                )
                a = render(
                    cli,
                    d / "crop.zarr",
                    d / "surface.tifxyz",
                    row["local_rc"],
                    [128, 128],
                    "bicubic",
                    recipe["num_slices"],
                    recipe["slice_step"],
                    row["flip"],
                    d / "tiff",
                )
            require(
                a.dtype == np.uint8 and a.shape == (82, 128, 128), "Wrong CLI result"
            )
            with (folder / f"{i:02d}.npz").open("xb") as f:
                np.savez_compressed(f, source=a, reference=ref)
            info = {
                "origin": origin,
                "grid": row["grid"],
                "donor_chunks": pins,
                "layer": layer_pin,
                "volume": digest(vol),
                "reference": digest(ref),
                "source": digest(a),
            }
            (folder / f"{i:02d}.json").write_text(
                json.dumps(info, sort_keys=True, indent=2) + "\n"
            )
            print(i + 1, origin, len(pins), "chunks", flush=True)


def ordered(source, ref, recipe):
    """Choose from image content only. The check never receives the expected sign."""
    aligned, stats = select(source, ref, recipe)
    stats["before"] = correlation(ref, source[recipe["forward"]])
    stats["after"] = correlation(ref, aligned) if aligned is not None else None
    stats["aligned"] = digest(aligned) if aligned is not None else None
    return stats


def assess(folder):
    p = check()
    inputs = []
    for i, item in enumerate(p["fields"]):
        record = read(folder / f"{i:02d}.json")
        with np.load(folder / f"{i:02d}.npz", allow_pickle=False) as z:
            src, ref = z["source"], z["reference"]
        require(
            src.dtype == ref.dtype == np.uint8
            and src.shape == (82, 128, 128)
            and ref.shape == (21, 128, 128)
            and record["source"] == digest(src)
            and record["reference"] == digest(ref)
            and item["origin"] == record["origin"]
            and record["grid"] == item["grid"],
            "Different input",
        )
        inputs.append((src, ref, record))
    summary = {
        "correct": 0,
        "wrong": 0,
        "abstain": 0,
        "always_forward": 0,
        "other": 0,
        "shifted": 0,
        "symmetric": 0,
    }
    rows = []
    for item, (src, ref, record) in zip(p["fields"], inputs, strict=True):
        other = inputs[item["other_reference"]][1]
        neutral = (ref.astype(np.float64) + ref[::-1]) / 2
        r = p["recipe"]
        report = {
            "paired": ordered(src, ref, r),
            "other": ordered(src, other, r),
            "shifted": ordered(src[:, :, :-16], ref[:, :, 16:], r),
            "symmetric": ordered(src, neutral, r),
        }
        correct = "forward" if item["flip"] else "reverse"
        summary["always_forward"] += int(correct == "forward")
        decision = report["paired"]["direction"]
        status = (
            "abstain"
            if decision is None
            else ("correct" if decision == correct else "wrong")
        )
        summary[status] += 1
        for kind in ("other", "shifted", "symmetric"):
            summary[kind] += int(report[kind]["direction"] is not None)
        rows.append(
            {
                "expected": correct,
                "outcome": status,
                "source": record,
                "results": report,
            }
        )
    return {"fields": rows, "summary": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cli", type=Path, help="Official vc_render_tifxyz binary")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Allow downloading missing public scan blocks",
    )
    p.add_argument("--reuse", action="store_true", help="Use a completed output folder")
    p.add_argument(
        "--out",
        type=Path,
        help="Save a new result instead of checking the published one",
    )
    args = p.parse_args()
    if not args.reuse:
        if not args.cli:
            p.error("Supply --cli or --reuse")
        prepare(args.folder, args.cli.resolve(), args.fetch)
    result = assess(args.folder)
    if args.out:
        with args.out.open("x") as f:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=f)
    else:
        require(read(ROOT / "trial.json") == result, "Direction trial differs")
    print(result["summary"])


if __name__ == "__main__":
    main()
