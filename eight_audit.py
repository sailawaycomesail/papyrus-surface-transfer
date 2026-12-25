"""Verify PHerc0841 donor rays and source pooling offline after eight_study.py."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import google_crc32c
import numpy as np
import tifffile
from vc_delta3d import Delta3D

from ct import CACHE
from ray_check import bounds
from ray_verify import blur, correction, directions, masks, unit

ROOT = Path(__file__).resolve().parent / "results" / "eight"
PLAN = "4cbe44f0dfbadc090dc6832b7d1d0429c1a5f4531e4ffc394c0bee9955511733"
GRIDS = "c92d9332f63556fb0891ac642a9a3425b428c92cec5a13b67f0f4a3c88ef1417"
VOLUMES = "e492254a8ed6ccbb154abb502abe774dfcd2dc060762dd699a449d208f08f1cc"
STUDIES = {
    "20260220213127": "6837a14ac6aeb97a184fe6c36983923140a5ac13da5b217995ab8e10e5558f37",
    "20260220214732": "222eab99f542f4f15fb6271d6aabd813b2e99736bb87248ac3aa59e90772454d",
    "20260221022814": "9f71767f6d0c10d49c13155035a865214998923caa3e99e286bce03002a001c1",
}
ORDER = ["reference", "raw", "native", "wide", "smooth", "guard"]
INDEX = np.array([0, 1, 16, 32, 63, 64, 95, 110, 126, 127])
# Means of planes 13+4k through 16+4k, relative to fine plane 54.
DEPTH = (np.arange(21, dtype=float) * 8 - 79) * 2403 / (2 * 9366)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def checked(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "Different input " + path.name)
    return raw


@lru_cache(maxsize=24)
def index(path):
    """The cached suffix is a little-endian 16³ index and CRC32C trailer."""
    raw = Path(str(path) + ".-65540").read_bytes()
    if not raw:
        return None
    require(
        len(raw) == 65540
        and google_crc32c.value(raw[:-4]) == int.from_bytes(raw[-4:], "little"),
        "Invalid shard index",
    )
    return np.frombuffer(raw[:-4], dtype="<u8").reshape(16, 16, 16, 2)


@lru_cache(maxsize=52)
def block(volume, key, pin):
    """Decode only the byte ranges cached by the original rendering run."""
    path = volume / "c" / ("/".join(str(i // 16) for i in key))
    idx = index(path)
    record = None if idx is None else idx[tuple(i % 16 for i in key)]
    if record is None or int(record[0]) == 2**64 - 1:
        out = np.zeros((64,) * 3, "u1")
    else:
        start, n = map(int, record)
        data = Path(str(path) + f".{start}-{start + n - 1}").read_bytes()
        require(len(data) == n, "Incorrect byte range length")
        out = np.frombuffer(Delta3D().decode(data), dtype="u1").reshape((64,) * 3)
    require(digest(out) == pin, f"Decoded donor chunk differs at {key}")
    return out


def box(volume, row, pins, seen):
    lo, hi = np.asarray(row["box"])
    shape = (hi - lo + 1) * 64
    require(
        np.all(lo >= 0) and np.all(hi >= lo) and np.prod(shape) <= 192 * 64**3,
        "Bad field footprint",
    )
    a = np.empty(shape, dtype="u1")
    keys = product(*(range(int(v), int(w) + 1) for v, w in zip(lo, hi, strict=True)))
    for k in keys:
        origin = (np.asarray(k) - lo) * 64
        pin = pins[",".join(map(str, k))]
        a[tuple(slice(t, t + 64) for t in origin)] = block(volume, k, pin)
        require(seen.setdefault(k, pin) == pin, "Overlapping chunk hash differs")
    return a, lo[::-1] * 64


def tri(data, x):
    """Evaluate X, then Y, then Z, from the eight native uint8 neighbors."""
    require(
        (x >= 0).all() and (x < np.asarray(data.shape[::-1]) - 1).all(),
        "Stencil outside recorded box",
    )
    i, j, k = np.floor(x).astype(int).transpose(2, 0, 1)
    dx, dy, dz = x.transpose(2, 0, 1) - [i, j, k]

    def plane(q):
        a = (1 - dx) * data[q, j, i] + dx * data[q, j, i + 1]
        b = (1 - dx) * data[q, j + 1, i] + dx * data[q, j + 1, i + 1]
        return a * (1 - dy) + b * dy

    return plane(k) * (1 - dz) + plane(k + 1) * dz


def surface(g, off, origin):
    """Rational tenths of a control interval, including the 14-pixel halo."""
    y, x = [np.arange(i - 14, i + 142) * 2 + 1 for i in origin]
    a, u = np.divmod(y[:, None], 10)
    b, v = np.divmod(x[None, :], 10)
    require(
        min(a.min(), b.min()) >= 0
        and a.max() + 1 < len(g)
        and b.max() + 1 < g.shape[1],
        "Outside the control lattice",
    )
    region = np.s_[a.min() : a.max() + 2, b.min() : b.max() + 2]
    require(
        (g[region] >= 0).all() and not off[region].any(),
        "Missing or extrapolated control",
    )
    p = np.zeros((156, 156, 3))
    for r, c in product((0, 1), repeat=2):
        wt = (u if r else 10 - u) * (v if c else 10 - v)
        p += g[a + r, b + c].astype(float) * wt[..., None]
    return p / 100


def replay_geometry(x):
    """Use the independent Bernstein check and closed-form taper verifier."""
    p = x[4:-4, 4:-4]
    n = directions(x, 1)
    mean = blur(n)
    vectors = {"native": n, "wide": directions(x, 4), "smooth": unit(mean)}
    passed = {}
    for method in ORDER[2:]:
        lower, surf = bounds(p, vectors[method], DEPTH)
        if method == "native":
            base = surf
        original = base if method == "guard" else surf
        keep = (
            (lower > 1e-6)
            & (surf > 1e-6)
            & (original > 1e-6)
            & (lower > 0.1 * np.maximum(surf, original))
        )
        _, passed[method] = masks(keep)
        if method == "native":
            vectors["guard"] = correction(n, mean, keep, max(abs(DEPTH)))
    crop = np.s_[10:-10, 10:-10]
    return p[crop], {k: v[crop] for k, v in vectors.items()}, passed


def pool(raw):
    """Integer division with explicit nearest-even handling of half ties."""
    u = np.frombuffer(raw, "u1").reshape(109, 128, 128)
    sums = u[13:97].reshape(21, 4, 128, 128).sum(axis=1, dtype=np.uint16)
    q, rem = np.divmod(sums, 4)
    down = (rem == 2) & (q % 2 == 0)
    up = (rem == 2) & ~down
    return q + ((rem > 2) | up), int(down.sum()), int(up.sum())


def compare(a, gate, p, vectors, points, data, offset, stats):
    for j, method in enumerate(ORDER[1:], 1):
        selected = points & gate[j]
        if not selected.any():
            continue
        n = vectors["native" if method == "raw" else method]
        xyz = (
            p[selected][None, :, :]
            - offset
            + DEPTH[:, None, None] * n[selected][None, :, :]
        )
        vals = tri(data, xyz).astype("f4")
        rounded = np.rint(vals).astype("u1")
        stored = a[j][:, selected]
        require(
            np.array_equal(rounded, stored), "Different trilinear samples for " + method
        )
        stats[method + "_valid_voxels"] += stored.size
        stats["checked_donor_voxels"] += stored.size
        stats["half_tie_float32"] += int(np.count_nonzero(np.mod(vals, 1) == 0.5))
        stats["reversed_mismatch"] += int(np.count_nonzero(rounded[::-1] != stored))


def field(row, a, gate, grid, off, reference, donor, stats):
    pooled, down, up = pool(reference)
    require(np.array_equal(pooled, a[0]), "Different pooled layer values")
    stats["layer_values"] += pooled.size
    stats["layer_half_ties_even_down"] += down
    stats["layer_half_ties_odd_up"] += up
    require(
        gate[:2].all() and np.array_equal(a[2], a[1] * gate[2]), "Different native gate"
    )
    p, vectors, passed = replay_geometry(surface(grid, off, row["origin"]))
    for j, m in enumerate(ORDER[2:], 2):
        require(
            digest(gate[j]) == row["mask_hashes"][m]
            and np.array_equal(passed[m], gate[j])
            and not a[j][:, ~gate[j]].any(),
            "Wrong mask or invalid fill for " + m,
        )
        stats[m + "_excluded"] += int((~gate[j]).sum())
        stats["gate_pixels"] += gate[j].size
    restored = gate[5] & ~gate[2]
    lost = ~gate[5] & gate[2]
    chosen = restored | lost
    chosen[np.ix_(INDEX, INDEX)] = True
    stats["rays"] += int(chosen.sum())
    stats["restored_rays"] += int(restored.sum())
    stats["lost_rays"] += int(lost.sum())
    stats["fields_with_restoration"] += int(restored.any())
    compare(a, gate, p, vectors, chosen, *donor, stats)
    stats["guard_restored_voxels"] += int(restored.sum()) * 21
    stats["fields"] += 1


def load_grid(z, record):
    grid = np.stack(
        [
            tifffile.imread(BytesIO(z.read(record["folder"] + "/" + axis + ".tif")))
            for axis in "xyz"
        ],
        axis=-1,
    )
    off = tifffile.imread(BytesIO(z.read(record["outside_fine_file"])))
    require(
        digest(grid) == record["xyz_sha256"] and off.shape == grid.shape[:2],
        "Unexpected grid",
    )
    return grid, off


def run(folder, cache=CACHE):
    index.cache_clear()
    block.cache_clear()
    plan = json.loads(checked(ROOT / "plan.json", PLAN))
    meta = json.loads(checked(ROOT / "volumes.json", VOLUMES))
    volume = cache / meta["path"] / "0"
    header = json.loads(checked(volume / "zarr.json", meta["sha256"]))
    require(
        header["shape"] == [19400, 7703, 7703]
        and header["chunk_grid"]["configuration"]["chunk_shape"] == [1024] * 3
        and header["codecs"][0]["configuration"]["chunk_shape"] == [64] * 3,
        "Unexpected donor schema",
    )
    require(
        plan["order"] == ORDER and set(plan["segments"]) == set(STUDIES),
        "Different study roster",
    )
    summary = {}
    seen = {}
    total = Counter()
    with ZipFile(BytesIO(checked(ROOT / "grids.zip", GRIDS))) as z:
        records = json.loads(z.read("manifest.json"))["geometry"]["segments"]
        for s, pin in STUDIES.items():
            rec = json.loads(checked(folder / f"{s}-study.json", pin))
            rows = plan["segments"][s]["fields"]
            require(
                rec["order"] == ORDER
                and rec["segment"] == s
                and len(rows) == len(rec["fields"]),
                "Wrong field ledger",
            )
            with np.load(folder / f"{s}-valid.npz", allow_pickle=False) as f:
                require(f.files == ["valid"], "Unexpected mask archive")
                gates = f["valid"]
            require(
                gates.shape == (len(rows), 6, 128, 128)
                and gates.dtype == bool
                and digest(gates) == rec["valid"],
                "Different geometric gates",
            )
            grid, off = load_grid(z, records[s])
            layers = meta["layers"][s]
            source = layers["path"] + "2/"
            hdr = json.loads(checked(cache / source / ".zarray", layers["sha256"]))
            require(
                hdr["shape"] == [109, *records[s]["canvas_rc"]]
                and hdr["chunks"] == [109, 128, 128],
                "Wrong layer metadata",
            )
            stats = Counter()
            for i, row in enumerate(rows):
                r, c = row["origin"]
                key = source + f"0/{r // 128}/{c // 128}"
                item = rec["fields"][i]
                require(
                    item["origin"] == [r, c] and r % 128 == c % 128 == 0,
                    "Wrong field address",
                )
                a = np.load(folder / "fields" / s / f"{i:03d}.npy", allow_pickle=False)
                require(
                    a.shape == (6, 21, 128, 128)
                    and a.dtype == np.uint8
                    and digest(a) == item["ct"],
                    f"Different CT field {s} {i}",
                )
                raw = checked(cache / key, rec["layers"][key])
                donor = box(volume, row, rec["donor"], seen)
                try:
                    field(row, a, gates[i], grid, off, raw, donor, stats)
                except ValueError as exc:
                    raise ValueError(f"{s} field {i} at {r},{c} — {exc}") from exc
            summary[s] = dict(stats)
            total.update(stats)
            print(s, stats["fields"], "fields verified", flush=True)
    require(total["fields"] == 323 and len(seen) == plan["chunks"], "Incomplete audit")
    return {
        "methods": ORDER,
        "raster_indices_cartesian": INDEX.tolist(),
        "additional_rays": "Every change in native versus guard validity across the complete fields",
        "chunks_decoded": len(seen),
        "segments": summary,
        "total": dict(total),
        "plan_sha256": PLAN,
        "grids_sha256": GRIDS,
        "volumes_sha256": VOLUMES,
        "study_sha256": STUDIES,
        "depth_um": ((8 * np.arange(21) - 79) * 2403 / 2000).tolist(),
        "result": "Exact reference, geometric validity, masked fills and sampled donor values",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("folder", type=Path, help="Completed output of eight_study.py")
    p.add_argument(
        "--cache", type=Path, default=CACHE, help="Existing SCROLL_CACHE root"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Compare with the shipped audit receipt (default)",
    )
    mode.add_argument("--out", type=Path, help="Write the replay receipt to a new file")
    args = p.parse_args()
    try:
        if args.out:
            require(
                not args.out.exists()
                and not args.out.is_symlink()
                and args.out.parent.is_dir(),
                "Choose a new file in an existing directory",
            )
        result = run(args.folder, args.cache)
        if args.out:
            with args.out.open("x") as f:
                print(
                    json.dumps(result, sort_keys=True, indent=2, allow_nan=False),
                    file=f,
                )
        else:
            require(
                result == json.loads((ROOT / "audit.json").read_bytes()),
                "Audit receipt differs",
            )
        print("Verified", result["total"]["checked_donor_voxels"], "donor samples")
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
