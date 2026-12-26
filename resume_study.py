# SPDX-License-Identifier: MIT
"""Replay the five local CT block-withholding experiments without a network.

From a checkout with the CPU ink dependencies and a local seed-42 step-075000
checkpoint, run `python resume_study.py --checkpoint FILE` to verify all measured
outputs. Use `--output NEW` to generate study.json and example/ elsewhere.
Optional `--maps NEW_DIR` writes the local visualization inputs, one NPZ per scan.
The sensitivity experiment uses only previously released development fields.
No annotation values or accuracy measurements are involved.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import depth_check as dc
import ink_reference
import ink_sweep
import numpy as np
import tifffile
from continuous_blend import encode, merge, windows
from continuous_cpu import hann, sigmoid
from ink_orient import Detector

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "results/resume"
KITS = ROOT / "results/projects"
CREDIT = (
    "Vesuvius Challenge and contributors, CC BY-NC 4.0 "
    "(https://creativecommons.org/licenses/by-nc/4.0/). "
    "CT derivatives prepared with OpenAI Codex. See DATA.md. MIT code."
)
# Pinned versions of the original public field bundles in results/projects.
# The final entry in each row is the prespecified local block address in Z,Y,X.
FIELDS = {
    "PHerc0814": (
        "712c45cfd3b681d0acb744a03f677326a60193f1f818de98a0434f5a8a76070b",
        (3, 1, 2),
    ),
    "PHerc0139": (
        "f2f34ab29a83940163927dac1d4865d64e59bfbc2776f8169aa1865ccde60111",
        (2, 0, 1),
    ),
    "PHerc0211": (
        "6be574b02ed768b94823fc8511b40f23f34597bcbdd272b41f5bb8f3a12f8cd9",
        (3, 0, 2),
    ),
    "PHerc0009B": (
        "4fd02dd6b0b367ea9dfa81548415d9b186a6b5637e6954909213e28d16ca3a02",
        (1, 0, 3),
    ),
    "PHerc1447": (
        "188ff0f3a60c40d6bac1938a0249f517fb40c4bec6a771ed86c1a8cc1c765db4",
        (1, 3, 2),
    ),
}
D = 20
ORIGINS = windows((161, 161), (0, 0), (161, 161))
EXAMPLE = "PHerc0814"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_kit(root, kits, sample):
    import io

    filename = kits / f"{sample}-field.zip"
    raw = dc.regular(filename, 16 * dc.MIB).read_bytes()
    need(sha(raw) == FIELDS[sample][0], "Unexpected field archive")
    surface, store = root / "local.tifxyz", root / "ct.zarr"
    surface.mkdir()
    store.mkdir()
    # Load only known data members. Ignore all scripts, project databases and edits.
    with ZipFile(io.BytesIO(raw)) as z:
        info = json.loads(z.read("field.json"))
        metadata = json.loads(z.read("ct.zarr/meta.json"))
        sources = (
            json.loads((ROOT / "volumes.json").read_bytes())
            if sample not in ("PHerc0211", "PHerc1447")
            else None
        )
        if sources is None:
            ext = json.loads((ROOT / "results/expansion/sources.json").read_bytes())
            source = ext[sample]["volumes"][info["target"]]
        else:
            source = sources[sample][info["target"]]
        need(
            info["sample"] == sample
            and info["voxel_um"] == metadata["voxelsize"] == source["pixel_size_um"],
            "Scan pitch mismatch",
        )
        for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
            (surface / name).write_bytes(z.read("local.tifxyz/" + name))
        h = z.read("ct.zarr/.zarray")
        (store / ".zarray").write_bytes(h)
        grid = json.loads(h)
        need(
            grid["chunks"] == [64] * 3 and info["shape_zyx"] == grid["shape"],
            "Unexpected CT layout",
        )
        for key in itertools.product(
            *(range((size + 63) // 64) for size in grid["shape"])
        ):
            address = ".".join(map(str, key))
            (store / address).write_bytes(z.read("ct.zarr/" + address))
    need(sha(dc.raw_zarr(store).tobytes()) == info["ct_sha256"], "CT identity mismatch")
    return info, surface, store


def key_plan(surface, info):
    """Select by geometry alone, including every positive-weight stencil corner."""
    pitch = info["voxel_um"]
    # PITCH_METHODS.md uses row cross column. depth_check uses column cross row.
    offsets = (-(4 * np.arange(21) + 14.5 - 54) * 2.399 / pitch).tolist()
    g, parts = dc.read_grid(surface, with_components=True)
    pos, n = dc.sample_grid(g, D, components=parts)
    need(
        pos.shape == (161, 161, 3) and np.isfinite(n).all(),
        "Unexpected sampling lattice",
    )
    independent = np.cross(*np.gradient(pos, axis=(0, 1)))
    independent /= np.linalg.norm(independent, axis=2, keepdims=True)
    dot_min = float(np.sum(independent * (-n), axis=-1).min())
    need(dot_min > 0, "Unexpected signed depth direction")
    spacing = {}
    for axis, name in enumerate(("row", "column")):
        distances = np.linalg.norm(np.diff(pos, axis=axis), axis=-1) * pitch
        spacing[name] = dict(
            zip(
                ("min", "p05", "median", "p95", "max"),
                np.percentile(distances, [0, 5, 50, 95, 100]).tolist(),
                strict=True,
            )
        )
    q = (pos[None] + np.array(offsets[2:19])[:, None, None, None] * n[None])[..., ::-1]
    need(
        (q >= 0).all() and (q <= np.array(info["shape_zyx"]) - 1).all(),
        "Baseline exceeds the crop",
    )
    low = np.floor(q).astype(np.int32) // 64
    high = np.ceil(q).astype(np.int32) // 64
    counts = (np.array(info["shape_zyx"]) + 63) // 64
    candidates = []
    for k in np.ndindex(tuple(counts)):
        hit = np.all((low <= k) & (high >= k), axis=-1)
        if not hit.any():
            continue
        gaps = hit.any(axis=0)
        affected = sum(int(gaps[y : y + 128, x : x + 128].any()) for y, x in ORIGINS)
        # Keep at least one whole window where possible, prefer two damaged
        # windows, then a gap of 1% of XY positions, then the lowest ZYX address.
        rank = (
            affected == len(ORIGINS),
            abs(affected - 2),
            abs(100 * int(gaps.sum()) - gaps.size),
            k,
        )
        candidates.append((rank, hit))
    (_, _, _, key), expected = min(candidates, key=lambda item: item[0])
    return (
        key,
        expected,
        {
            "candidate_blocks": len(candidates),
            "depth_check_offsets": offsets,
            "orientation_dot_to_dense_row_cross_column_min": dot_min,
            "measured_adjacent_um": spacing,
        },
    )


def read_depth(folder):
    z = tifffile.imread(folder / "depth.tif")
    ok = tifffile.imread(folder / "valid.tif").astype(bool)
    need(
        np.array_equal(ok, np.isfinite(z)) and z.shape == (21, 161, 161),
        "Invalid layer stack",
    )
    need(np.all((0 <= z[ok]) & (z[ok] <= 255)), "CT values out of range")
    values = np.zeros_like(z, dtype=np.uint8)
    values[ok] = np.rint(z[ok]).astype(np.uint8)
    return values, ok


def layers(root, kits, sample):
    info, surface, store = read_kit(root, kits, sample)
    key, hit, report = key_plan(surface, info)
    need(key == FIELDS[sample][1], "Geometry no longer selects the recorded block")
    args = {"subdivide": D, "offsets": report["depth_check_offsets"], "store": store}
    baseline = dc.run(surface, root / "full", **args)
    address = store / ".".join(map(str, key))
    # Only this disposable reconstruction is ever changed.
    removed = address.read_bytes()
    address.unlink()
    try:
        dc.run(surface, root / "reject", **args)
    except ValueError as exc:
        if "Missing 1 of " not in str(exc) or (root / "reject").exists():
            raise
    else:
        raise ValueError("Strict CT read accepted incomplete input")
    partial = dc.run(surface, root / "partial", allow_missing=True, **args)
    need(partial["store"]["missing_zyx"] == [list(key)], "Wrong missing block")
    address.write_bytes(removed)
    dc.run(surface, root / "restored", verify_against=root / "full/chunks.json", **args)
    for name in ("depth.tif", "valid.tif", "status.tif"):
        need(
            (root / "full" / name).read_bytes()
            == (root / "restored" / name).read_bytes(),
            "Restored CT product changed",
        )
    a, complete = read_depth(root / "full")
    b, ok = read_depth(root / "partial")
    c, _ = read_depth(root / "restored")
    need(
        complete.all()
        and np.array_equal(~ok[2:19], hit)
        and np.array_equal(a[ok], b[ok]),
        "Unexpected block footprint",
    )
    report.update(
        sample=sample,
        segment=info["segment"],
        center_rc=info["center_rc"],
        target=info["target"],
        voxel_um=info["voxel_um"],
        archive_sha256=FIELDS[sample][0],
        block_zyx=list(key),
        removed_sha256=sha(removed),
        required_blocks=baseline["store"]["required"],
        affected17=int(hit.sum()),
        affected21=int((~ok).sum()),
        affected_xy=int(hit.any(0).sum()),
        source_ct_sha256=info["ct_sha256"],
    )
    return a, b, c, ok, report


class Recorder:
    """Observe the published single-view call path or reuse a verified whole window."""

    def __init__(self, net, reuse, bad):
        self.net = net
        self.reuse = reuse
        self.bad = bad
        self.maps = []
        self.digests = []
        self.calls = []

    def logits(self, batch, views):
        i = len(self.maps)
        need(
            tuple(views) == (0,) and batch.shape == (1, 21, 128, 128),
            "Unexpected batch",
        )
        h = sha(batch[:, 2:19].tobytes())
        self.digests.append(h)
        if self.reuse is not None and not self.bad[i]:
            need(self.reuse["inputs"][i] == h, "Changed input scheduled for reuse")
            value = self.reuse["logits"][i][None, None]
        else:
            value = self.net.logits(batch, views=views)
            self.calls.append(i)
        self.maps.append(value[0, 0])
        return value


def evaluate(net, buf, bad, taper, reuse=None):
    ok, batches, plan = ink_sweep.prepare(
        buf, mode="single", batch_size=1, device="cpu"
    )
    need([g[0] for _, g in batches] == ORIGINS, "Expected all four fixed windows")
    log = Recorder(net, reuse, bad)
    result = ink_sweep.combine(buf, ok, batches, plan["roi"], taper, log, sigmoid)
    logits = np.stack(log.maps)
    prob = np.stack([sigmoid(v[None, None])[0, 0] for v in logits])
    return dict(result, prob=prob, logits=logits, inputs=log.digests, calls=log.calls)


def delta(a, b, selected):
    """Paired finite score differences. Encoding truncates each sigmoid score times 255."""
    use = selected & np.isfinite(a) & np.isfinite(b)
    diff = np.abs(a - b)
    display = np.abs(encode(a).astype(np.int16) - encode(b).astype(np.int16))
    d = diff[use]
    need(d.size > 0, "No matched pixels")
    at = np.unravel_index(np.argmax(np.where(use, diff, -1)), use.shape)
    return {
        "n": int(d.size),
        "changed_float": int((d != 0).sum()),
        "changed_byte": int((display[use] > 0).sum()),
        "delta_ge_1pct": int((d >= 0.01).sum()),
        "delta_ge_5pct": int((d >= 0.05).sum()),
        "mean_abs": float(d.mean(dtype=np.float64)),
        "p95_abs": float(np.quantile(d, 0.95)),
        "max_abs": float(d.max()),
        "max_byte": int(display[use].max()),
        "max_rc": list(map(int, at)),
        "at_max": [float(a[at]), float(b[at])],
    }


def far(missing, radius):
    """Count missing columns in each centered Chebyshev ball with an integral image."""
    padded = np.pad(missing.astype(np.int32), radius)
    sums = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    d = 2 * radius + 1
    return sums[d:, d:] + sums[:-d, :-d] == sums[d:, :-d] + sums[:-d, d:]


def compare(net, full, partial, restored, ok):
    complete = ok[2:19].all(0)
    safe = np.ones_like(complete)
    bad = []
    for r, c in ORIGINS:
        part = np.s_[r : r + 128, c : c + 128]
        bad.append(not bool(complete[part].all()))
        if bad[-1]:
            safe[part] = False
    taper = hann()
    a = evaluate(net, full, bad, taper)
    b = evaluate(net, partial, bad, taper)
    c = evaluate(net, restored, bad, taper, reuse=b)
    for name in ("logits", "prob", "score", "valid", "coverage"):
        need(
            a[name].tobytes() == c[name].tobytes(),
            "Incremental recovery differs from full inference",
        )
    healthy = a["valid"].astype(bool)
    point = healthy & complete
    strict = safe & healthy
    need(
        a["score"][strict].tobytes() == b["score"][strict].tobytes(),
        "Retained prediction changed",
    )
    need(np.isfinite(b["score"][point]).all(), "Missing pointwise baseline")
    # Compare the coverage trade-off if we discard damaged patches and
    # renormalize the remaining contributors instead of promising exact reuse.
    partial_maps = b["prob"].copy()
    partial_maps[bad] = np.nan
    weighted = merge((0, 0), point, ORIGINS, partial_maps, taper)
    masks = {
        "pointwise_17": point,
        "pointwise_21": healthy & ok.all(0),
        "strict_valid": strict,
        "supported_but_bad_context": point & ~safe,
        "farther_than_32": point & far(~complete, 32),
        "farther_than_64": point & far(~complete, 64),
    }
    counts = {k: delta(a["score"], b["score"], v) for k, v in masks.items()}
    counts["alternative_reweight"] = delta(a["score"], weighted["score"], point)
    counts["recovered"] = delta(a["score"], c["score"], healthy)
    report = {
        "primary_counts": counts,
        "full_valid": int(healthy.sum()),
        "strict_supported": int(strict.sum()),
        "partial_observed_as_signal": int(b["valid"].sum()),
        "rerun_only": c["calls"],
        "reused_unchanged": np.flatnonzero(~np.asarray(bad)).tolist(),
        "full_repair_bitwise": True,
        "input_sha256_full": sha(full.tobytes()),
        "input_sha256_partial": sha(partial.tobytes()),
        "scores_sha256": {
            tag: sha(data["score"].astype("<f4").tobytes())
            for tag, data in (("full", a), ("partial", b), ("restored", c))
        },
    }
    maps = {
        "full_score": a["score"],
        "partial_score": b["score"],
        "center": full[10],
        "strict_valid": strict,
        "pointwise_valid": point,
        "missing": ~complete,
    }
    return report, maps


def write_example(dst, full, partial, valid):
    dst.mkdir()
    files = {}
    for name, arr in (
        ("partial", partial),
        ("full", full),
        ("valid", valid),
        ("complete", np.ones(valid.shape[1:], dtype=bool)),
    ):
        path = dst / (name + ".tif")
        image = arr.astype(np.uint8)
        tifffile.imwrite(
            path,
            image,
            photometric="minisblack",
            metadata=None,
            compression=None,
            description=f"PHerc0814, segment 20250925161630, scan 20261223201937. {name}. {CREDIT}",
            software=False,
            datetime=False,
        )
        need(np.array_equal(tifffile.imread(path), image), "Example TIFF mismatch")
        files[path.name] = sha(path.read_bytes())
    return files


def replay(checkpoint, dst, maps=None, kits=KITS):
    net = Detector(checkpoint, device="cpu", batch_size=1)
    result = {
        "format": "resume-study-1",
        "credit": CREDIT,
        "checkpoint": ink_reference.URL,
        "weights_sha256": ink_reference.WEIGHTS_SHA256,
        "layout_sha256": ink_reference.LAYOUT_SHA256,
        "scope": "Five prior development fields. This checks computational support. Ink accuracy was not measured.",
        "selection": "One inner-17 block per field by geometry. Prefer leaving some windows intact, then closest to two damaged windows, then closest to 1% of columns missing, then lowest ZYX.",
        "primary": EXAMPLE,
        "subdivide": D,
        "origins_rc": ORIGINS,
        "layer_step_um": 9.596,
        "method": "Single orientation, CPU, batch 1, robust normalization, Hann blend. Missing CT samples replaced by zero only for the sensitivity comparator.",
        "cases": [],
    }
    for sample in FIELDS:
        with tempfile.TemporaryDirectory() as tmp:
            full, partial, restored, ok, record = layers(Path(tmp), kits, sample)
        metrics, pixels = compare(net, full, partial, restored, ok)
        result["cases"].append(record | metrics)
        if sample == EXAMPLE:
            result["example_sha256"] = write_example(dst / "example", full, partial, ok)
        if maps is not None:
            np.savez_compressed(maps / (sample + ".npz"), **pixels)
        m = metrics["primary_counts"]["pointwise_17"]
        print(
            f"{sample}  {m['changed_byte']}/{m['n']} complete input columns changed byte score. Full map restored exactly.",
            flush=True,
        )
    (dst / "study.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="pinned local step-075000.pth"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="generate into a new directory instead of verifying the checked-in results",
    )
    parser.add_argument(
        "--maps",
        type=Path,
        help="also write NPZs of full and zero-filled scores, masks and center CT into a new directory",
    )
    args = parser.parse_args()
    try:
        for p in (args.output, args.maps):
            if p is not None:
                need(
                    not p.exists() and not p.is_symlink() and p.parent.is_dir(),
                    "Choose new output directories",
                )
        if args.maps is not None:
            args.maps.mkdir()
        if args.output is not None:
            args.output.mkdir()
            replay(args.checkpoint, args.output, args.maps)
            return
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            replay(args.checkpoint, out, args.maps)
            for f in out.rglob("*"):
                if f.is_file():
                    name = f.relative_to(out)
                    need(
                        (TARGET / name).read_bytes() == f.read_bytes(),
                        f"Replay differs in {name}. Check CPU, software versions and inputs.",
                    )
        print("Study and example TIFFs match the released bytes.")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
