# SPDX-License-Identifier: MIT
"""Run all four depthink TIFF demos through pair.py, offline in the P2 CPU environment."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import depthink
import numpy as np
import pair
import tifffile
from depthink_consumer import ARCHIVES, PINS, WEIGHTS, require, source

EXPECTED = Path(__file__).resolve().parent / "results" / "depthink" / "replay.json"
P2 = Path(pair.__file__).resolve().parent / "results" / "p2"
REVERSE = list(range(20, -1, -1))


def command(*args, reject=False):
    p = subprocess.run(
        [sys.executable, "-B", depthink.__file__, *args],
        text=True,
        capture_output=True,
        check=False,
    )
    if reject:
        require(
            p.returncode == 1 and "is missing or has changed pixels" in p.stderr,
            "Expected page rejection. " + p.stderr,
        )
        return None
    require(p.returncode == 0, p.stderr)
    return json.loads(p.stdout)


def demos(root):
    for site in ARCHIVES:
        path = root / site
        report = command("demo", site, path, "--tiff")
        require(
            report == json.loads((path / "report.json").read_bytes()),
            "Different command report",
        )
    a = root / "A"
    changed = pair.read_tiff(a / "received.tif")
    changed[10, 64, 64] ^= np.uint8(1)
    damaged = root / "changed.tif"
    tifffile.imwrite(damaged, changed, metadata=None, photometric="minisblack")
    for source_file, card, name in [
        (damaged, a / "order.json", "changed_pixel"),
        (a / "received.tif", root / "B/order.json", "wrong_site"),
    ]:
        dest = root / name
        before = set(root.iterdir())
        command("restore", source_file, card, dest, "--tiff", reject=True)
        require(
            not dest.exists()
            and not dest.is_symlink()
            and before == set(root.iterdir()),
            "Rejected input created output",
        )


def score(root, checkpoint):
    import torch
    from continuous_cpu import hann

    torch.set_num_threads(1)
    for site in ARCHIVES:
        for name in ("ordered", "received"):
            folder = root / site
            pair.run(
                folder / (name + ".tif"),
                folder / ("pair_" + name),
                folder / "valid.tif",
                checkpoint,
            )
    return hann()


def outputs(folder, ct, mask, taper, raw):
    """Compare the *decoded* pair files with the isolated score and the mask."""
    info = json.loads((folder / "pair.json").read_bytes())
    require(
        info["checkpoint"] == WEIGHTS
        and info["stack"] == pair.digest(ct)
        and info["taper"] == pair.digest(taper)
        and info["mask"] == pair.digest(mask)
        and info["supported"] == int(mask.sum())
        and info["windows"] == 1
        and info["forward_passes"] == 2
        and info["signal_excluded_inside_mask"] == 0,
        "Wrong pair inputs or coverage",
    )
    data = {}
    for k in ("valid", "coverage", "baseline", "turn", "paired", "disagreement"):
        filename = k + ".tif"
        a = tifffile.imread(folder / filename, maxworkers=1)
        require(
            a.shape == mask.shape
            and info["outputs"][filename]
            == {"array_sha256": pair.digest(a), "dtype": a.dtype.name},
            "Changed TIFF output",
        )
        if k in ("valid", "coverage"):
            require(
                a.dtype == np.uint8 and np.array_equal(a, mask),
                "Incorrect TIFF support",
            )
        else:
            require(
                a.dtype == np.float32
                and np.isnan(a[~mask]).all()
                and np.all((0 <= a[mask]) & (a[mask] <= 1)),
                "Incorrect probability support",
            )
        data[k] = a
    base, turn = data["baseline"], data["turn"]
    # A one-window float32 weighted mean can differ by one ULP from raw sigmoid.
    expected = (raw * taper) / taper
    require(np.array_equal(base[mask], expected[mask]), "Different isolated baseline")
    require(
        np.array_equal(data["paired"][mask], ((base + turn) * np.float32(0.5))[mask])
        and np.array_equal(data["disagreement"][mask], np.abs(base - turn)[mask]),
        "Incorrect pair arithmetic",
    )
    delta = np.abs(base[mask] - raw[mask])
    require(np.all(delta <= np.spacing(raw[mask])), "Unexpected taper roundoff")
    return {
        "input_sha256": pair.digest(ct),
        "outputs": {k: pair.digest(a) for k, a in data.items()},
        "raw_baseline_changed": int(np.count_nonzero(delta)),
        "raw_baseline_max_abs": float(delta.max()),
    }


def collect(root, taper):
    view = json.loads(source(P2 / "view.json", PINS["view"]))
    cases = {}
    for site, pin in ARCHIVES.items():
        path = root / site
        card = json.loads((path / "order.json").read_bytes())
        report = json.loads((path / "report.json").read_bytes())
        original = P2 / "examples" / (site + ".npz")
        example = depthink.ROOT / (site + ".npz")
        source(original, view["fields"][site]["sha256"])
        source(example, pin)
        with (
            np.load(original, allow_pickle=False) as f,
            np.load(example, allow_pickle=False) as z,
        ):
            ct, valid = f["ct"][2], f["valid"][2]
            require(
                np.array_equal(ct, z["ct"])
                and np.array_equal(valid, z["valid"])
                and np.array_equal(f["origin"], z["origin"])
                and np.array_equal(valid, np.any(ct[2:19], axis=0))
                and not ct[:, ~valid].any(),
                "Different P2 input or validity",
            )
            ordered = pair.read_tiff(path / "ordered.tif")
            received = pair.read_tiff(path / "received.tif")
            mask = pair.read_tiff(path / "valid.tif", mask=True)
            for k, a, ref in (
                ("ordered", ordered, ct),
                ("received", received, ct[::-1]),
                ("valid", mask, valid),
            ):
                require(
                    np.array_equal(a, ref)
                    and np.array_equal(
                        np.load(path / (k + ".npy"), allow_pickle=False), ref
                    ),
                    "Wrong exported " + k,
                )
            pages = [pair.digest(x) for x in ct]
            require(
                card["planes"] == pages
                and len(set(pages)) == 21
                and [pair.digest(x) for x in received] == pages[::-1]
                and card["depth_um"] == report["depth_um"]
                and np.allclose(card["depth_um"], view["depth_um"], rtol=0, atol=1e-12)
                and card["stack_sha256"] == report["stack_sha256"] == pair.digest(ct)
                and report["input_sha256"] == pair.digest(received)
                and card["valid_sha256"] == report["valid_sha256"] == pair.digest(valid)
                and np.array_equal(depthink.decode(card), valid)
                and report["supported_rays"] == int(valid.sum())
                and report["unsupported_rays"] == int((~valid).sum())
                and report["status"] == "restored"
                and report["output_to_input"] == REVERSE,
                "Card, order, mask or report changed",
            )
            cases[site] = {
                "origin_rc": f["origin"].tolist(),
                "valid": int(valid.sum()),
                "ordered_pages_sha256": pages,
                "ordered": outputs(
                    path / "pair_ordered", ordered, mask, taper, z["forward"]
                ),
                "received": outputs(
                    path / "pair_received", received, mask, taper, z["reverse"]
                ),
            }
    return {
        "credit": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Analysis assisted by OpenAI Codex. See DATA.md.",
        "scope": "PHerc0500P2, 20250825181859--1. Each TIFF has a single 128-square context. The reported checks concern data transfer and detector replay only.",
        "hashes": "Decoded little-endian array bytes in C order. Received stacks have the ordered page hashes in reverse. Raw baseline changes count valid values rounded by the one-window float32 taper multiply and divide.",
        "checkpoint_sha256": WEIGHTS,
        "taper_sha256": pair.digest(taper),
        "output_to_input": REVERSE,
        "rejected_without_output": ["changed_pixel", "wrong_site"],
        "examples": cases,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=os.getenv("INK_REFERENCE_CHECKPOINT"),
        help="Pinned local step-075000.pth or INK_REFERENCE_CHECKPOINT",
    )
    p.add_argument(
        "--keep",
        type=Path,
        help="Retain the exported TIFFs and pair outputs in a new directory",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Compare with the released JSON instead of printing it",
    )
    a = p.parse_args()
    if not a.checkpoint:
        p.error("Provide --checkpoint or set INK_REFERENCE_CHECKPOINT")
    source(a.checkpoint, WEIGHTS)
    if a.keep:
        a.keep.mkdir()
    with nullcontext(a.keep) if a.keep else TemporaryDirectory() as tmp:
        root = Path(tmp)
        demos(root)
        result = collect(root, score(root, a.checkpoint))
    if a.verify:
        require(
            result == json.loads(EXPECTED.read_bytes()), "Different end-to-end replay"
        )
        print(
            "Verified four demo exports, eight pair runs, 48 decoded outputs and two rejected inputs."
        )
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
