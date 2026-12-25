"""Inspect all four accepted matches on PHerc1447 segment 20250502180708.

Default replay uses the bundled crops and occupancy bits offline. The optional
full replay reads four pairs of level-0 windows and verifies their v2 hashes.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import ct
import numpy as np
from expand_measure import extra_catalog
from field_test import read_ct, sample_cube
from PIL import Image, ImageDraw
from probes import font, ncc
from register import highpass, subvoxel
from register import ncc as search_ncc
from scipy.ndimage import binary_erosion
from score_field import read
from transfer import mapping

SAMPLE = "PHerc1447"
SEGMENT = "20250502180708"
SITES = (1, 4, 14, 35)
OUT = Path(__file__).resolve().parent / "results" / "failure"
SOURCE_SHAPE = (64, 64, 64)
TARGET_SHAPE = (192, 64, 64)
TEMPLATE = np.s_[12:52, 12:52, 12:52]


def cached_only(key, byte_range=None, *, sparse=False):
    """Fail on a miss, including sparse objects with no cached 404 marker."""
    if Path(key).is_absolute() or ".." in Path(key).parts:
        raise ValueError("Expected a relative object key")
    return (ct.CACHE / (key + ("." + byte_range if byte_range else ""))).read_bytes()


def cube(start):
    start = np.asarray(start)
    if np.any(start < 0) or np.any(start + 40 > TARGET_SHAPE):
        raise ValueError("Candidate outside archived search window")
    return tuple(slice(v, v + 40) for v in start)


def sites():
    plan, records, old, matched = read(SAMPLE)
    reg, method, warp = mapping(SAMPLE)
    if method != "affine" or (reg["old_id"], reg["new_id"]) != (
        plan["source"],
        plan["target"],
    ):
        raise ValueError("Wrong model or volume pair")
    chosen = tuple(
        i
        for i, s in enumerate(plan["sites"])
        if s["segment"] == SEGMENT and records[i]["reliable"]
    )
    if chosen != SITES:
        raise ValueError("The accepted set has changed")
    result = []
    for i in chosen:
        row, obs = plan["sites"][i], records[i]
        predicted = warp(old[i])
        # Window starts one 64-voxel chunk before the source along Z.
        # A width-40 template has its centre at index 19.5.
        origin = np.array(row["block_zyx"]) * 64 - [64, 0, 0]
        starts = [
            np.rint(p[::-1] - origin - 19.5).astype(int)
            for p in (matched[i], predicted)
        ]
        result.append(
            {
                "index": i,
                "row_col": row["uv_row_col"],
                "xyz": row["xyz"],
                "block_zyx": row["block_zyx"],
                "inside_fit_hull": row["inside_fit_hull"],
                "source_sha256": obs["source_sha256"],
                "target_sha256": obs["target_sha256"],
                "peak_start_zyx": starts[0].tolist(),
                "affine_start_zyx": starts[1].tolist(),
                "match_xyz": matched[i].tolist(),
                "predicted_xyz": predicted.tolist(),
                "distance_voxels": float(np.linalg.norm(predicted - matched[i])),
                "archived_peak_ncc": obs["peak"],
                "vertex_texture_ncc": obs["texture"]["selected"],
            }
        )
    return plan, result


def extract(a, b, rec):
    """Replay the original full NCC search before extracting smaller evidence."""
    for block, key, shape in [
        (a, "source_sha256", SOURCE_SHAPE),
        (b, "target_sha256", TARGET_SHAPE),
    ]:
        if (
            block.shape != shape
            or block.dtype != np.uint8
            or sha256(block).hexdigest() != rec[key]
        ):
            raise ValueError("Decoded CT differs from v2 for site " + str(rec["index"]))
    field = search_ncc(highpass(b), highpass(a)[TEMPLATE])
    top = np.array(np.unravel_index(field.argmax(), field.shape))
    if not np.array_equal(top, rec["peak_start_zyx"]):
        raise ValueError("CT peak changed")
    origin = np.array(rec["block_zyx"]) * 64 - [64, 0, 0]
    xyz = (origin + top + 19.5 + subvoxel(field, top))[::-1]
    np.testing.assert_allclose(xyz, rec["match_xyz"], atol=1e-4, rtol=0)
    np.testing.assert_allclose(
        field[tuple(top)], rec["archived_peak_ncc"], atol=1e-5, rtol=0
    )
    return {
        "source": a[TEMPLATE].copy(),
        "peak": b[cube(top)].copy(),
        "affine": b[cube(rec["affine_start_zyx"])].copy(),
        "source_occupancy": np.packbits(a > 0),
        "target_occupancy": np.packbits(b > 0),
    }


def load_pairs(plan, records, allow_public=False):
    """No previews, other CT sites, comparison files or registrations are fetched."""
    ctx = nullcontext() if allow_public else patch.object(ct, "fetch", cached_only)
    with ctx, extra_catalog():
        old, new = [ct.Volume(SAMPLE, plan[k]) for k in ("source", "target")]
        rows = [extract(*read_ct(old, new, r), r) for r in records]
    return {key: np.stack([q[key] for q in rows]) for key in rows[0]}


def paired_ncc(src, peak, affine, mask):
    def corr(t):
        return ncc(src[mask], t[mask]) if mask.any() else None

    return {"n": int(mask.sum()), "peak": corr(peak), "affine": corr(affine)}


def analyse(row, data):
    a, peak, affine = [data[k] for k in ("source", "peak", "affine")]
    source = np.unpackbits(data["source_occupancy"]).reshape(SOURCE_SHAPE)
    target = np.unpackbits(data["target_occupancy"]).reshape(TARGET_SHAPE)
    wp, wf = [cube(row[k]) for k in ("peak_start_zyx", "affine_start_zyx")]
    for m, v in [(source[TEMPLATE], a), (target[wp], peak), (target[wf], affine)]:
        if v.shape != (40,) * 3 or v.dtype != np.uint8 or not np.array_equal(m, v > 0):
            raise ValueError("Occupancy and intensity crops disagree")
    # Keep the full filtering context and the original peak. No second search.
    ha, hb = highpass(source)[TEMPLATE], highpass(target)
    common = (a > 0) & (peak > 0) & (affine > 0)
    vertex = np.array(row["xyz"])[::-1] - np.array(row["block_zyx"]) * 64 - 12
    patch = sample_cube(a, vertex)
    if patch is None:
        raise ValueError("Missing source vertex support")
    return {
        **row,
        "source_nonzero": int(np.count_nonzero(a)),
        "peak_nonzero": int(np.count_nonzero(peak)),
        "affine_nonzero": int(np.count_nonzero(affine)),
        "source_vertex_nonzero_interpolated": int(np.count_nonzero(patch)),
        "binary_filtered_ncc_at_peak": ncc(ha, hb[wp]),
        "binary_filtered_ncc_at_affine": ncc(ha, hb[wf]),
        "raw_with_zeros": paired_ncc(a, peak, affine, np.ones_like(common)),
        "raw_common_nonzero": paired_ncc(a, peak, affine, common),
        "raw_common_eroded_once": paired_ncc(
            a, peak, affine, binary_erosion(common, iterations=1)
        ),
    }


def analyse_all(plan, records, inputs):
    if any(len(v) != len(records) for v in inputs.values()):
        raise ValueError("Incorrect pair count")
    return {
        "sample": SAMPLE,
        "segment": SEGMENT,
        "source": plan["source"],
        "target": plan["target"],
        "attribution": "Vesuvius Challenge CT data and derived crops, CC BY-NC 4.0. See DATA.md.",
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "voxel_pitch_um": 8.64,
        "template_shape_zyx": [40, 40, 40],
        "vertex_shape_zyx": [19, 19, 19],
        "array_sha256": {
            k: sha256(np.ascontiguousarray(v)).hexdigest() for k, v in inputs.items()
        },
        "sites": [
            analyse(r, {k: v[j] for k, v in inputs.items()})
            for j, r in enumerate(records)
        ],
    }


def picture(v):
    """Central ZY slice, X index 20, nearest-neighbour 5x zoom and fixed scale."""
    a = v[:, :, 20].astype(float)
    intensity = np.rint(48 + 207 * np.minimum(a, 180) / 180).astype(np.uint8)
    rgb = np.repeat(intensity[..., None], 3, axis=2)
    rgb[a == 0] = [10, 33, 49]
    return Image.fromarray(rgb).resize((200, 200), Image.Resampling.NEAREST)


def plate(report, inputs):
    bg = "#f7f6f1"
    ink = "#18383c"
    gold = "#a44d1c"
    green = "#14695d"
    top, step = 221, 257
    img = Image.new("RGB", (1560, top + 4 * step + 119), bg)
    draw = ImageDraw.Draw(img)

    def text(x, y, s, size=18, bold=False, tint=ink):
        draw.text((x, y), s, font=font(size, bold), fill=tint)

    def val(f):
        return "undefined" if f is None else f"{f:.3f}"

    text(42, 26, "Why two high-scoring CT matches need review", 38, True)
    text(
        44,
        86,
        "PHerc1447  /  Grid 20250502180708  /  All four accepted sites, out of 40 sampled. The two large disagreements are shown first.",
        20,
    )
    for x, t in [
        (42, "V2 SITE"),
        (251, "CENTRAL SLICES  ·  Y RIGHT, Z DOWN"),
        (933, "AT SEARCH PEAK"),
        (1197, "SHARED NONZERO VOXELS"),
    ]:
        text(x, 139, t, 15, True, green)
    for left, right in [(43, 221), (251, 889), (933, 1160), (1197, 1516)]:
        draw.line((left, 165, right, 165), fill="#b1c4bb", width=2)
    cols = (251, 470, 689)
    for x, t in zip(
        (43, *cols, 933, 1197),
        (
            "Disagreement",
            "Source template",
            "Search peak",
            "Affine prediction",
            "Filtered NCC",
            "Raw intensity NCC",
        ),
    ):
        text(x, 177, t, 19, True)
    for r, index in enumerate((14, 35, 1, 4)):
        y = top + step * r
        j = SITES.index(index)
        row = report["sites"][j]
        draw.line((42, y - 10, 1517, y - 10), fill="#c9d2cd")
        text(43, y + 4, f"Site {index}", 27, True)
        text(43, y + 48, "UV row, column", 16)
        text(43, y + 73, ", ".join(map(str, row["row_col"])), 20, True)
        text(
            43,
            y + 133,
            f"{row['distance_voxels']:.2f}",
            32,
            True,
            gold if index in (14, 35) else green,
        )
        text(43, y + 179, "voxels apart", 16)
        for col, k in zip(cols, ("source", "peak", "affine")):
            img.paste(picture(inputs[k][j]), (col, y))
            count = row[k + "_nonzero"]
            text(col, y + 208, f"{count:,} nonzero", 16, True)
        for dy, key, t in [
            (6, "archived_peak_ncc", "CT intensities"),
            (108, "binary_filtered_ncc_at_peak", "Binary occupancy"),
        ]:
            text(933, y + dy, t, 17, True)
            text(933, y + dy + 30, val(row[key]), 26, True, gold if dy == 108 else ink)
        shared = row["raw_common_nonzero"]
        for dy, k, t, color in [
            (6, "peak", "Search peak", gold),
            (76, "affine", "Affine prediction", green),
        ]:
            text(1197, y + dy, t, 17, True, color)
            text(1430, y + dy, val(shared[k]), 19, True, color)
            x0 = 1254
            draw.line((1194, y + dy + 40, 1494, y + dy + 40), fill="#d6ddd7", width=3)
            draw.line((x0, y + dy + 31, x0, y + dy + 49), fill=ink, width=2)
            dot = x0 + 240 * shared[k]
            draw.line((x0, y + dy + 40, dot, y + dy + 40), fill=color, width=5)
            draw.ellipse((dot - 5, y + dy + 35, dot + 5, y + dy + 45), fill=color)
        for x_label, caption in (
            (1194, "−0.25"),
            (1254, "0"),
            (1374, "0.5"),
            (1494, "1"),
        ):
            draw.text((x_label, y + 148), caption, font=font(14), fill=ink, anchor="mt")
        text(1197, y + 175, f"{shared['n']:,} shared voxels", 18, True)
    y = top + step * 4
    text(
        44,
        y,
        "Dark blue marks exact zeros. Counts cover each 40³ cube. Binary occupancy replaces every positive voxel with one before filtering at the fixed peak.",
        17,
    )
    text(
        44,
        y + 32,
        "The right column compares both positions on identical nonzero support. Its vertical tick marks zero correlation. Automatic matches cannot certify sheet identity.",
        17,
    )
    text(
        44,
        y + 65,
        "Vesuvius Challenge CT and derived images  ·  8.64 µm voxels  ·  CC BY-NC 4.0",
        16,
        False,
        green,
    )
    return img


def compare(expected, actual):
    """Metadata and array hashes are exact. Permit tiny platform float differences."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Different fields in archived report")
        for k in expected:
            compare(expected[k], actual[k])
    elif isinstance(expected, list):
        for x, y in zip(expected, actual, strict=True):
            compare(x, y)
    elif isinstance(expected, float):
        if not np.isclose(expected, actual, atol=1e-6, rtol=0):
            raise ValueError("Measurement does not reproduce")
    elif expected != actual:
        raise ValueError("Archived evidence differs from the input")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--from-cache",
        action="store_true",
        help="Replay four complete pairs from SCROLL_CACHE only",
    )
    source.add_argument(
        "--fetch-public",
        action="store_true",
        help="Allow downloading missing public CT data for just these four pairs",
    )
    parser.add_argument(
        "--out", type=Path, help="Write evidence into a new, unused directory"
    )
    args = parser.parse_args()
    plan, records = sites()
    if args.fetch_public or args.from_cache:
        inputs = load_pairs(plan, records, allow_public=args.fetch_public)
    else:
        with np.load(OUT / "crops.npz", allow_pickle=False) as archive:
            inputs = dict(archive)
    result = analyse_all(plan, records, inputs)
    if not args.out:
        compare(json.loads((OUT / "measurements.json").read_text()), result)
        print("Verified all four accepted sites.")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.out / "crops.npz", **inputs)
        (args.out / "measurements.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        plate(result, inputs).save(args.out / "comparison.png")
        print("Wrote", args.out)


if __name__ == "__main__":
    main()
