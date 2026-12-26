# SPDX-License-Identifier: MIT
"""Secondary PHerc0343P check of sixteen saved edits against complete source blocks."""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import fine_reader as raw
import numpy as np
import support_render
import support_study as study
import tifffile
from field_return import require
from local_source import checked, digest
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parent / "results/support"
PIN = "86e730802f521caa5a0baa0177c3877c98af8c63d0c96aa0bc75ad46f3ff0a6b"
SHAPE = (5, 312, 312)
CREDIT = (
    "PHerc0343P, Vesuvius Challenge and contributors, CC BY-NC 4.0. "
    "Secondary full-block check by OpenAI Codex agents. See DATA.md and SUPPORT_WIDE.md."
)


def rays(local, origin_xyz):
    """Interpolate in absolute fine XYZ. No translated local float32 grid."""
    grid = local.astype(np.float64) + origin_xyz
    require(
        grid.shape == (5, 5, 3) and np.isfinite(grid).all() and (local >= 0).all(),
        "Invalid XYZ",
    )
    scale = float(np.float32(2.215 / 172.8))
    axis = (np.arange(312) + float(np.float32(2.5 / scale)) - 194.5) * scale
    rc = np.stack(np.meshgrid(axis, axis, indexing="ij"))

    def interpolate(a):
        return np.stack(
            [
                map_coordinates(
                    t, rc, order=1, prefilter=False, mode="constant", cval=np.nan
                )
                for t in np.moveaxis(a, -1, 0)
            ],
            axis=-1,
        )

    def unit(v):
        length = np.linalg.norm(v, axis=-1, keepdims=True)
        require((length > 1e-8).all(), "Degenerate surface")
        return v / length

    # Central chords. At a boundary use the two available vertices.
    dc = np.diff(grid, axis=1)
    dr = np.diff(grid, axis=0)
    u = np.concatenate([dc[:, :1], dc[:, 1:] + dc[:, :-1], dc[:, -1:]], axis=1)
    v = np.concatenate([dr[:1], dr[1:] + dr[:-1], dr[-1:]], axis=0)
    normal = unit(interpolate(unit(np.cross(u, v))))
    offsets = np.arange(-2, 3) * 25.92 / 2.215
    return interpolate(grid) + offsets[:, None, None, None] * normal


def _layout(row):
    """Complete rectangular set of 128-cubes touched by the original field."""
    start = np.asarray(row["origin_zyx"])
    stop = start + row["shape_zyx"]
    first = start // 128
    end = (stop + 127) // 128
    require(
        (first >= 0).all() and (end * 128 <= raw.SHAPE).all(), "Partial source block"
    )
    count = end - first
    require(
        (count > 0).all() and np.prod(count) == row["chunks"] <= 24,
        "Invalid source footprint",
    )
    return 128 * first, 128 * count


def blocks(row, cache, pins):
    """Assemble full native blocks directly. No shifted or recovered CT is used."""
    origin, shape = _layout(row)
    volume = np.empty(shape, dtype="u1")
    for indices in product(*(range(n) for n in shape // 128)):
        offset = np.array(indices) * 128
        key = raw.PREFIX + "/".join(map(str, (origin + offset) // 128))
        buf = raw._read_file(cache / key, 128**3)
        require(key in pins and digest(buf) == pins[key], "Unexpected source object")
        span = tuple(slice(n, n + 128) for n in offset)
        volume[span] = np.frombuffer(buf, "u1").reshape((128,) * 3)
    return volume


def sample(volume, origin_zyx, xyz):
    """Require the complete 2×2×2 source interpolation stencil at every sample."""
    q = xyz[..., ::-1] - origin_zyx
    require(
        volume.dtype == np.uint8
        and volume.ndim == 3
        and np.isfinite(q).all()
        and (q >= 0).all()
        and (np.floor(q) + 1 < volume.shape).all(),
        "Missing source stencil",
    )
    v = map_coordinates(
        volume,
        np.moveaxis(q, -1, 0),
        order=1,
        prefilter=False,
        output=np.float64,
        mode="constant",
        cval=np.nan,
    )
    require(
        np.isfinite(v).all() and v.min() >= -1e-10 and v.max() <= 255 + 1e-10,
        "Invalid interpolation",
    )
    return np.rint(v).astype("u1")


def compare(a, ref, mask):
    """No intensity-based exclusions. The two partitions cover the entire stack."""
    require(
        a.shape == ref.shape == mask.shape
        and a.dtype == ref.dtype == np.uint8
        and mask.dtype == bool,
        "Invalid input stack",
    )
    err = np.abs(a.astype("i2") - ref)
    result = {}
    for name, use in (("inside", ~mask), ("outside", mask)):
        e = err[use]
        result[name] = {
            "samples": int(e.size),
            "different": int(np.count_nonzero(e)),
            "over_one": int((e > 1).sum()),
            "maximum": int(e.max()) if e.size else None,
            "absolute_sum": int(e.sum()),
            "zeros": int((a[use] == 0).sum()),
            "reference_zeros": int((ref[use] == 0).sum()),
        }
    return result


def _total(rows, which):
    entries = [r[which] for r in rows if r[which] is not None]
    result = {"edits": len(entries)}
    for region in ("inside", "outside"):
        section = [r[region] for r in entries]
        result[region] = (
            {
                k: (
                    max((v[k] for v in section if v[k] is not None), default=None)
                    if k == "maximum"
                    else sum(v[k] for v in section)
                )
                for k in section[0]
            }
            if section
            else None
        )
    return result


def _new_native(cache, image):
    """Run only the additional tight and expanded stacks, in study order."""
    require(
        cache is not None and image is not None,
        "Provide a source cache and pinned AppImage",
    )
    tight, expanded = [], []
    for _, x, case in study.rebuild(cache):
        if x["mode"] == "stress" or x["reference_shift_y"] is not None:
            continue
        # The tight result is intentionally diagnostic, even when the plan is blocked.
        tight.append(support_render.render(case.original_ct, (case.edited,), image)[0])
        if x["status"] == "extended":
            ct, (_, grid) = case.crop(cache)
            expanded.append(support_render.render(ct, (grid,), image)[0])
    require((len(tight), len(expanded)) == (6, 2), "Incomplete native replay")
    return {"extra_tight": np.stack(tight), "extra_extended": np.stack(expanded)}


def _original():
    index = study.load("cases.json")
    with np.load(
        BytesIO(checked(study.ROOT / "stacks.npz", study.PINS["stacks.npz"])),
        allow_pickle=False,
    ) as f:
        arrays = {k: f[k] for k in ("tight", "extended", "outside")}
    return {(r["segment"], r["mode"]): i for i, r in enumerate(index)}, arrays


def evaluate(arrays, cache=None):
    """Recheck masks and all pixel comparisons, optionally regenerating references."""
    roster, measurements, pins = study.inputs()
    generating = "reference" not in arrays
    require(
        not generating or cache is not None, "Source cache required to build references"
    )
    if cache is not None:
        require(
            digest(raw._read_file(cache / raw.HEADER, raw.HEADER_BYTES))
            == raw.HEADER_PIN,
            "Source header differs",
        )
    old, stacks = _original()
    edits = [x for x in measurements if x["mode"] in ("saved", "directed")]
    require(len(edits) == 16, "Expected two saved edits per site")
    if generating:
        arrays["reference"] = np.empty((16, *SHAPE), "u1")
        arrays["outside"] = np.empty((16, *SHAPE), bool)
    if cache is not None:
        require(
            len(pins) == 149 and pins[raw.HEADER] == raw.HEADER_PIN,
            "Unexpected trial cache pins",
        )
    rows = []
    next_tight = next_expanded = 0
    with ZipFile(
        BytesIO(checked(study.ROOT / "exports.zip", study.PINS["exports.zip"]))
    ) as z:
        for i, x in enumerate(edits):
            row = roster[i // 2]
            s, m = x["segment"], x["mode"]
            require(s == row["segment"], "Unexpected segment order")
            if i % 2 == 0:
                anchor, shape = _layout(row)
                if cache is not None:
                    volume = blocks(row, cache, pins)
            folder = f"{s}/{m}.tifxyz"
            grid = np.stack(
                [tifffile.imread(BytesIO(z.read(f"{folder}/{a}.tif"))) for a in "xyz"],
                axis=-1,
            )
            require(
                grid.dtype == np.dtype("<f4")
                and digest(grid.tobytes()) == x["receipt"]["edit_sha256"],
                "Export changed",
            )
            origin = np.array(row["origin_zyx"])[::-1]
            xyz = rays(grid, origin)
            p = xyz - origin
            missing = ((p < 0) | (p > np.array(row["shape_zyx"])[::-1] - 1)).any(-1)
            plan = x["receipt"]["plan"]
            require(
                np.count_nonzero(missing, axis=(1, 2)).tolist()
                == plan["original"]["edited"]["outside_by_depth"],
                "Coverage mismatch",
            )
            q = xyz[..., ::-1] - anchor
            require(
                (q >= 0).all() and (np.floor(q) + 1 < shape).all(),
                "Unsupported wide ray",
            )
            if cache is not None:
                fresh = sample(volume, anchor, xyz)
                if generating:
                    arrays["reference"][i] = fresh
                    arrays["outside"][i] = missing
                require(
                    np.array_equal(fresh, arrays["reference"][i]),
                    "Source replay differs",
                )
            ref = arrays["reference"][i]
            require(
                np.array_equal(missing, arrays["outside"][i]), "Archived mask changed"
            )
            status = x["status"]
            require(status in ("blocked", "unchanged", "extended"), "Unknown status")
            require(
                ((s, m) in old) == (x["reference_shift_y"] is not None),
                "Original row mismatch",
            )
            if (s, m) in old:
                j = old[s, m]
                for key in stacks:
                    require(
                        digest(stacks[key][j].tobytes()) == x["hashes"][key],
                        "Original array changed",
                    )
                require(
                    np.array_equal(missing, stacks["outside"][j]),
                    "Original mask differs",
                )
                tight = stacks["tight"][j]
                recovered = stacks["extended"][j]
                indices = {"stacks": j}
            else:
                indices = {"extra_tight": next_tight}
                tight = arrays["extra_tight"][next_tight]
                next_tight += 1
                recovered = None
                if status == "unchanged":
                    recovered = tight
                if status == "extended":
                    indices["extra_extended"] = next_expanded
                    recovered = arrays["extra_extended"][next_expanded]
                    next_expanded += 1
            require(
                (recovered is None) == (status == "blocked"),
                "Incorrect recovery decision",
            )
            if status == "unchanged":
                require(np.array_equal(recovered, tight), "Unexpected unchanged stack")
            rows.append(
                {
                    "segment": s,
                    "mode": m,
                    "center_rc": row["center_rc"],
                    "status": status,
                    "reference_index": i,
                    "native_index": indices,
                    "source_origin_zyx": anchor.tolist(),
                    "source_shape_zyx": shape.tolist(),
                    "reference_sha256": digest(ref.tobytes()),
                    "tight": compare(tight, ref, missing),
                    "recovered": None
                    if recovered is None
                    else compare(recovered, ref, missing),
                }
            )
    require((next_tight, next_expanded) == (6, 2), "Wrong extra stack count")
    return {"credit": CREDIT, "rows": rows, "totals": summarize(rows)}


def summarize(rows):
    result = {}
    for mode in ("all", "saved", "directed"):
        cohort = [r for r in rows if mode == "all" or mode == r["mode"]]
        paired = [r for r in cohort if r["recovered"] is not None]
        result[mode] = {
            "tight": _total(cohort, "tight"),
            "blocked": _total([r for r in cohort if r["recovered"] is None], "tight"),
            "paired_tight": _total(paired, "tight"),
            "paired_recovered": _total(paired, "recovered"),
        }
    return result


def _archive(arrays):
    buf = BytesIO()
    np.savez_compressed(buf, **{k: arrays[k] for k in sorted(arrays)})
    return buf.getvalue()


def _read():
    with np.load(BytesIO(checked(ROOT / "wide.npz", PIN)), allow_pickle=False) as f:
        sizes = {"reference": 16, "outside": 16, "extra_tight": 6, "extra_extended": 2}
        require(sorted(f.files) == sorted(sizes), "Unexpected arrays")
        result = {k: f[k] for k in sizes}
    for k, n in sizes.items():
        require(
            result[k].shape == (n, *SHAPE)
            and result[k].dtype == (bool if k == "outside" else np.uint8),
            "Incorrect stack shape or type",
        )
    return result


def write(arrays, cache, folder):
    report = evaluate(arrays, cache)
    payload = _archive(arrays)
    report["archive_sha256"] = digest(payload)
    folder.mkdir()
    with (folder / "wide.npz").open("xb") as f:
        f.write(payload)
    with (folder / "wide.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return report


def verify(cache=None, appimage=None):
    arrays = _read()
    result = evaluate(arrays, cache)
    result["archive_sha256"] = PIN
    require(
        result == json.loads((ROOT / "wide.json").read_bytes()),
        "Wide measurements changed",
    )
    if appimage is not None:
        for key, a in _new_native(cache, appimage).items():
            require(np.array_equal(arrays[key], a), "Additional native pixels changed")
    return result


def main():
    tool = argparse.ArgumentParser(description=__doc__)
    tool.add_argument("--cache", type=Path, help="Verify the full source cache offline")
    tool.add_argument(
        "--appimage", type=Path, help="Rerun the eight additional native stacks"
    )
    action = tool.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true")
    action.add_argument(
        "--rebuild",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Requires both the source cache and pinned AppImage",
    )
    args = tool.parse_args()
    if args.appimage and not args.cache:
        tool.error("--appimage requires --cache")
    cache = args.cache.absolute() if args.cache else None
    image = args.appimage.absolute() if args.appimage else None
    if args.verify:
        result = verify(cache, image)
    else:
        if image is None or args.rebuild.exists() or args.rebuild.is_symlink():
            tool.error("Use a new directory and supply --cache and --appimage")
        result = write(_new_native(cache, image), cache, args.rebuild)
    print(json.dumps(result["totals"]["all"], sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
