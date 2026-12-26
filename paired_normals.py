# SPDX-License-Identifier: MIT
"""Reproduce five PHerc0343P comparisons of equal-address and normal-line CT.

All inputs are local. The crops and published range inventory refer to one
December scan. This is a post hoc geometric contrast, with no true sheet labels.
"""

from __future__ import annotations

import argparse
import itertools
import json
from io import BytesIO
from pathlib import Path

import fieldmap_geometry as geo
import fine_view
import google_crc32c
import local_ct
import local_source as src
import numpy as np
import paired_gap as gap
from atlas_figure import SUB, TEAL, Art, S
from field_return import require
from fieldmap_plate import intersection, signed, tone
from local_source import checked, digest
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent / "results/paired/normals"
SOURCE_PIN = "2218295c3fa4e5dcadd8f372cbdaec07639ab387f8dd080ec2e7a7f37439c694"
GROUPS = ("high", "low")
SIZE = 80
PITCH = 8.64


def load(cache=None):
    """Check the compact archive and reconstruct the pre-existing block inventory.

    Optional cache is a read-only directory of pinned original ranges. It is
    unnecessary for the default replay from the exact decoded crops.
    """
    meta = json.loads(checked(ROOT / "sources.json", SOURCE_PIN))
    scan = src.scan(geo.SAMPLE, "new")
    prefix = scan["path"] + "0/c/"
    require(
        (
            meta["sample"],
            meta["scan"],
            meta["header_sha256"],
            meta["prefix"],
            meta["shape_zyx"],
            meta["pitch_um"],
        )
        == (
            geo.SAMPLE,
            scan["id"],
            scan["sha256"],
            prefix,
            scan["header"]["shape"],
            PITCH,
        ),
        "Wrong CT header",
    )
    pins = {}
    for stem, sha in meta["prior_sha256"].items():
        item = json.loads(checked(src.ROOT.parent / (stem + ".json"), sha))
        for k, v in item.get("ranges", item).items():
            if k.startswith(prefix):
                name = k[len(prefix) :]
                require(pins.setdefault(name, v) == v, "Conflicting range hashes")
    require(
        {k.split(".")[0] for k in pins if k.endswith(".-65540")}
        == set(meta["index_sha256"]),
        "Wrong shard inventory",
    )
    ranges = meta["ranges"]
    require(all(pins.get(k) == v for k, v in ranges.items()), "Unknown source range")
    archive = checked(ROOT / "ct.npz", meta["ct_sha256"])
    with np.load(BytesIO(archive), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    blocks = {}
    for stem, sha in meta["index_sha256"].items():
        idx = stem + ".-65540"
        data = arrays.pop("index_" + stem.replace("/", "_")).tobytes()
        require(
            [len(data), digest(data)] == pins[idx] == [65540, sha]
            and google_crc32c.value(data[:-4]) == int.from_bytes(data[-4:], "little"),
            "Wrong shard index",
        )
        base = np.array([int(i) * 16 for i in stem.split("/")])
        table = np.frombuffer(data[:-4], dtype="<u8").reshape(16, 16, 16, 2)
        for address in np.argwhere(table[..., 0] != local_ct.EMPTY):
            off, n = map(int, table[tuple(address)])
            key = f"{stem}.{off}-{off + n - 1}"
            if key in pins:
                require(0 < n == pins[key][0], "Wrong payload length")
                blocks[tuple(base + address)] = (idx, key)
    require(
        len(blocks) + len(meta["index_sha256"]) == len(pins), "Unresolved source blocks"
    )
    require(arrays.keys() == meta["crops"].keys(), "Unexpected crops")
    used = set()
    if cache is not None:
        reader = local_ct.volume(
            geo.SAMPLE,
            "new",
            Path(cache),
            fetch=False,
            pins={prefix + k: v for k, v in ranges.items()},
        )
    crops = {}
    for k, a in arrays.items():
        info = meta["crops"][k]
        origin = np.asarray(info["origin_xyz"], dtype=int)
        require(
            a.dtype == np.uint8
            and list(a.shape) == info["shape_zyx"]
            and digest(a.tobytes()) == info["sha256"],
            "Unexpected crop bytes",
        )
        lo = origin[::-1]
        hi = lo + a.shape
        require(np.all(lo >= 0) and np.all(hi <= meta["shape_zyx"]), "Crop outside CT")
        for address in chunk_keys(lo, hi):
            require(address in blocks, "Unpublished or absent CT block")
            used.update(blocks[address])
        if cache is not None:
            require(
                np.array_equal(a, reader.box(lo.tolist(), list(a.shape))),
                "Different source crop",
            )
        crops[k] = (a, origin)
    require(used == ranges.keys(), "Inexact range footprint")
    if cache is not None:
        require(
            reader.reads.keys() == {prefix + k for k in ranges}, "Different cache reads"
        )
    return crops, blocks


def chunk_keys(lo, hi):
    return itertools.product(
        *(range(a // 64, (b - 1) // 64 + 1) for a, b in zip(lo, hi, strict=True))
    )


def grids(segment):
    scene = geo.geometry(geo.ROOT, segment).original
    return np.stack([scene[m] for m in ("axial", "profile")]).astype(float)


def bounds(patch):
    """Exclusive upper ZYX limits with three extra voxels beyond both grids."""
    q = patch.reshape(-1, 3)[:, ::-1]
    require(
        patch.shape == (2, 5, 5, 3) and (q > 0).all() and np.isfinite(q).all(),
        "Incomplete geometry",
    )
    return np.floor(q.min(0)).astype(int) - 3, np.ceil(q.max(0)).astype(int) + 4


def choose(rc, shift, high, low):
    """Order ties by row-major high index then row-major low index."""
    options = []
    for i in high:
        far = low[np.max(abs(rc[low] - rc[i]), axis=1) >= 6]
        if len(far):
            j = far[np.argmin(abs(shift[far] - shift[i]))]
            options.append((float(abs(shift[j] - shift[i])), int(i), int(j)))
    return min(options, default=None)


def select(blocks):
    """Use geometry and pre-existing block membership only. No gray-level tests."""
    counts = {}
    study = []
    for segment in geo.SEGMENTS:
        flags, caution, _, values = gap._segment(segment)
        eligible = flags == 0
        clear = caution[eligible] == 0
        rc = np.argwhere(eligible)
        f = gap._field_table(values, eligible)
        # 0 center pair, 3 min pair, 5 min lower, 8 max upper.
        high = clear & (f[:, 5] > 8.86)
        low = clear & (f[:, 8] < 2.215) & (f[:, 3] > 8.86)
        g = grids(segment)
        pools = []
        counts[segment] = {}
        for group, mask in zip(GROUPS, (high, low), strict=True):
            ids = []
            for i in np.flatnonzero(mask):
                r, c = rc[i]
                lo, hi = bounds(g[:, r - 2 : r + 3, c - 2 : c + 3])
                keys = list(chunk_keys(lo, hi))
                if 0 < len(keys) <= 64 and all(k in blocks for k in keys):
                    ids.append(i)
            pools.append(np.array(ids, dtype=int))
            counts[segment][group] = {
                "geometry": int(mask.sum()),
                "available": len(ids),
            }
        best = choose(rc, f[:, 0], *pools)
        if best is not None:
            delta, a, b = best
            row = {"segment": segment, "difference_um": delta}
            for group, i in zip(GROUPS, (a, b), strict=True):
                row[group] = {"rc": rc[i].tolist(), "center_um": float(f[i, 0])}
            study.append(row)
    return counts, sorted(study, key=lambda p: (p["difference_um"], p["segment"]))


def raster():
    x = 1 + (np.arange(SIZE) + 0.5) * 2 / SIZE
    return np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    require((length > 1e-8).all(), "Degenerate interpolated normal")
    return x / length


def xyz(g, rc):
    """Bilinear XYZ, row derivative and column derivative at each row-column pair."""
    i, j = np.floor(rc).astype(int).T
    u, v = (rc - np.floor(rc)).T[:, :, None]
    a = g[i, j]
    b = g[i + 1, j] - a
    c = g[i, j + 1] - a
    d = g[i + 1, j + 1] - g[i + 1, j] - g[i, j + 1] + a
    return a + b * u + c * v + u * v * d, b + v * d, c + u * d


def rays(g, rc):
    p = xyz(g, rc)[0]
    n = unit(xyz(fine_view.normals(g), rc)[0])
    return p, n


def solve(g, opposed, rc):
    """Newton solve for opposite RC and signed voxel travel on the reference line."""
    rc = np.asarray(rc, dtype=float)
    require(
        rc.ndim == 2 and rc.shape[1] == 2 and np.all((rc >= 1) & (rc <= 3)),
        "Expected central sample addresses",
    )
    require(
        g.shape == opposed.shape == (5, 5, 3)
        and np.isfinite(g).all()
        and np.isfinite(opposed).all(),
        "Expected two finite 5 × 5 grids",
    )
    p, n = rays(g, rc)
    at = rc.copy()
    t = np.zeros(len(at))
    live = np.ones(len(at), bool)
    for _ in range(8):
        v, r, c = xyz(opposed, at)
        f = v - p - t[:, None] * n
        m = np.stack([r, c, -n], axis=-1)
        live &= np.abs(np.linalg.det(m)) > 1e-5
        ix = np.flatnonzero(live & (np.max(abs(f), axis=1) > 1.0e-11))
        if not len(ix):
            break
        step = np.linalg.solve(m[ix], f[ix, :, None])[:, :, 0]
        u = at[ix] - step[:, :2]
        ok = (
            (np.abs(u - rc[ix]).max(1) <= 0.5)
            & (u.min(1) >= 0)
            & (u.max(1) < 4)
            & (np.abs(t[ix] - step[:, 2]) <= 10)
        )
        live[ix[~ok]] = False
        at[ix[ok]] = u[ok]
        t[ix[ok]] -= step[ok, 2]
    q = xyz(opposed, at)[0]
    residual = np.linalg.norm(q - p - t[:, None] * n, axis=1)
    live &= residual < 1e-8
    return p, q, n, t, at, live, residual


def probe(ct, origin, p):
    """Return trilinear CT and a flag for complete eight-corner support."""
    x = p - origin
    ok = np.all((x >= 0) & (np.floor(x) + 1 < ct.shape[::-1]), axis=1)
    out = map_coordinates(
        ct,
        x[:, ::-1].T,
        output=np.float64,
        order=1,
        mode="constant",
        cval=np.nan,
        prefilter=False,
    )
    return out, ok


def stats(x, y):
    d = abs(x - y)
    return {
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "correlation": float(np.corrcoef(x, y)[0, 1]),
    }


def measure(g, b, volume, origin, rc):
    p, q, n, t, at, accepted, res = solve(g, b, rc)
    direct = xyz(b, rc)[0]
    values = []
    support = np.ones(len(p), bool)
    for coord in [p, direct, q]:
        intensity, ok = probe(volume, origin, coord)
        support &= ok
        values.append(intensity)
    keep = accepted & support
    require(keep.all(), "Expected all frozen samples supported and converged")
    pix = np.array(values)
    a, o, w = pix[:, keep]
    metrics = {
        "total": len(rc),
        "converged": int(accepted.sum()),
        "complete_stencil": int(support.sum()),
        "n": int(keep.sum()),
        "max_residual": float(res[keep].max()),
        "max_rc_shift": float(abs(at[keep] - rc[keep]).max()),
        "matched_distance_um": float(
            PITCH * np.median(np.linalg.norm(direct[keep] - p[keep], axis=1))
        ),
        "normal_um": float(PITCH * np.median(abs(t[keep]))),
        "direct": stats(a, o),
        "normal": stats(a, w),
    }
    arr = np.column_stack([rc, p, q, n, t, at, keep.astype(float), pix.T])
    return metrics, arr


def summary(study, group):
    """Descriptive medians over both directions, with no independence assumption."""
    cases = [s[group][m] for s in study for m in geo.METHODS]

    def mid(path):
        return float(np.median([path(c) for c in cases]))

    return {
        "directions": len(cases),
        "samples": sum(c["n"] for c in cases),
        "matched_distance_um": mid(lambda c: c["matched_distance_um"]),
        "normal_um": mid(lambda c: c["normal_um"]),
        "direct_mean": mid(lambda c: c["direct"]["mean"]),
        "normal_mean": mid(lambda c: c["normal"]["mean"]),
        "direct_correlation": mid(lambda c: c["direct"]["correlation"]),
        "normal_correlation": mid(lambda c: c["normal"]["correlation"]),
        "larger_mean_difference": sum(
            c["normal"]["mean"] > c["direct"]["mean"] for c in cases
        ),
    }


def replay(crops, blocks):
    """Select before using intensity. Retain all available pairs in both directions."""
    counts, study = select(blocks)
    rc = raster()
    values = {}
    for row in study:
        s = row["segment"]
        scene = grids(s)
        for group in GROUPS:
            v = row[group]
            r, c = v["rc"]
            g = scene[:, r - 2 : r + 3, c - 2 : c + 3]
            volume, origin = crops[s + "_" + group]
            lo, hi = bounds(g)
            require(
                np.array_equal(lo, origin[::-1])
                and np.array_equal(hi - lo, volume.shape),
                "CT box mismatch",
            )
            for j, k in enumerate(geo.METHODS):
                v[k], values[s + "_" + group + "_" + k] = measure(
                    g[j], g[1 - j], volume, origin, rc
                )
    result = {
        "available_blocks": len(blocks),
        "candidates": counts,
        "study": study,
        "medians": {group: summary(study, group) for group in GROUPS},
    }
    return result, values


def figure(roster, pairs, crops):
    """The closest matched pair by center displacement, with axial reference."""
    s = roster["segment"]
    fields = grids(s)
    p = Art(1280)
    p.text(
        60,
        35,
        "PHerc0343P    /    DECEMBER CT    /    " + s + "    /    TWO PLACEMENTS",
        20,
        TEAL,
        "Sans-Bold",
    )
    p.text(57, 83, "Similar shifts can cross or follow a surface", 48, style="Serif")
    p.text(
        60,
        156,
        "Both centers move about 18.745 µm. The normal points across the local surface.",
        22,
        SUB,
    )
    p.rule(60, 211, 1380, 211)
    for x, t in zip(
        (60, 396, 732, 1068),
        ("Native XY", "Axial surface", "Δ at same address", "Δ along the normal"),
    ):
        p.text(x, 238, t, 23, style="Sans-Bold")
    for group, base in [("high", 290), ("low", 702)]:
        case = roster[group]
        r, c = case["rc"]
        patch = fields[:, r - 2 : r + 3, c - 2 : c + 3]
        mid = patch[:, 2, 2].mean(axis=0)
        x, y, z = np.rint(mid).astype(int)
        planes, origin = crops[s + "_" + group + "_xy"]
        require(
            planes.shape == (1, 55, 55) and np.array_equal(origin, [x - 27, y - 27, z]),
            "Unexpected XY slice",
        )
        ct = planes[0]
        row = case["axial"]
        require(row["n"] == SIZE**2, "Partial sample grid")
        samples = pairs[s + "_" + group + "_axial"][:, 15:].T.reshape(3, 80, 80)
        A, B, C = samples
        ys = [tone(ct), tone(A), signed(B - A), signed(C - A)]
        for i, img in enumerate(ys):
            px = 312 * S
            plate = img.resize((px, px), Image.Resampling.NEAREST)
            if i == 0:
                ink = ImageDraw.Draw(plate)
                for j, color in enumerate(["#52ffe3", "#ffb647"]):
                    xy = (intersection(patch[j], z) - [x - 27, y - 27] + 0.5) * px / 55
                    if j == 1:
                        for k in range(0, len(xy), 16):
                            ink.line(
                                [tuple(v) for v in xy[k : k + 8]],
                                fill="#342600",
                                width=7,
                            )
                            ink.line(
                                [tuple(v) for v in xy[k : k + 8]],
                                fill=color,
                                width=4,
                            )
                    else:
                        ink.line([tuple(v) for v in xy], fill="#012c27", width=7)
                        ink.line([tuple(v) for v in xy], fill=color, width=4)
            p.image.paste(plate, ((60 + 336 * i) * S, base * S))
        texts = [
            f"Z {z}  ·  row {r}, col {c}",
            f"Normal gap {row['normal_um']:.2f} µm",
            f"Mean |Δ|   {row['direct']['mean']:.2f}",
            f"Mean |Δ|   {row['normal']['mean']:.2f}",
        ]
        for i, t in enumerate(texts):
            p.text(
                60 + 336 * i,
                base + 330,
                t,
                20,
                TEAL if i == 1 else SUB,
                "Sans-Bold" if i == 1 else "Sans",
            )
    p.rule(60, 1095, 1380, 1095)
    p.text(60, 1121, "XY traces", 20, style="Sans-Bold")
    p.text(
        190,
        1121,
        "Axial in teal, profile in amber dashes. Each section spans 55 × 55 voxels at 8.64 µm.",
        20,
        SUB,
    )
    p.text(60, 1159, "Difference", 20, style="Sans-Bold")
    p.text(
        190,
        1159,
        "Profile minus axial in gray levels, clipped at ±32. Blue is darker and orange is brighter.",
        20,
        SUB,
    )
    p.text(60, 1197, "Normal gap", 20, style="Sans-Bold")
    p.text(
        206,
        1197,
        "Median over 6,400 samples. Chosen for contrasting geometry. Neither placement is ground truth.",
        20,
        SUB,
    )
    p.text(
        60,
        1243,
        "Vesuvius Challenge contributors · CC BY-NC 4.0 · exploratory resampling and comparison by OpenAI Codex agents",
        17,
        SUB,
    )
    return p.bytes()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild the roster, all 20 measurements and the plate in memory",
    )
    mode.add_argument(
        "--output",
        type=Path,
        metavar="NEW_DIR",
        help="Write regenerated JSON, PNG and sample arrays to a new directory",
    )
    cli.add_argument(
        "--cache",
        type=Path,
        help="Also decode the original 77 cached byte ranges locally, with no downloads",
    )
    args = cli.parse_args()
    try:
        if args.output is not None:
            require(
                not args.output.exists() and not args.output.is_symlink(),
                "Output must be a new directory",
            )
        crops, blocks = load(args.cache)
        report, pairs = replay(crops, blocks)
        plate = figure(report["study"][0], pairs, crops)
        if args.verify:
            gap._check(
                report,
                json.loads((ROOT / "measurements.json").read_bytes()),
                "measurements",
            )
            with (
                Image.open(BytesIO(plate)) as got,
                Image.open(ROOT / "same-shift.png") as ref,
            ):
                require(
                    got.mode == ref.mode == "RGB"
                    and got.size == ref.size
                    and got.tobytes() == ref.tobytes(),
                    "Different figure pixels",
                )
        else:
            dest = args.output
            dest.mkdir()
            (dest / "measurements.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            (dest / "same-shift.png").write_bytes(plate)
            np.savez_compressed(dest / "pairs.npz", **pairs)
        print(
            json.dumps(
                {
                    "verified": args.verify,
                    "original_ranges_checked": args.cache is not None,
                    "summary": report["medians"],
                },
                indent=2,
            )
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
