# SPDX-License-Identifier: MIT
"""Build the compact crop explainer from archived PHerc0343P measurements offline.

The default check uses the small evidence archive. --projects also compares
the underlying voxels and saved edits in both public ZIPs. --appimage explicitly
runs eight native renders in isolated, disposable directories on Linux.
"""

import argparse
import base64
import json
import shutil
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import compact_census as census
import compact_field as compact
import field_project as builder
import field_return as field
import fieldmap_index as index
import fine_native as app
import fine_reader as raw
import numpy as np
import paired_gap
import tifffile
from contrast_census import GAP_PIN
from field_return import require
from local_source import checked, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/compact"
PAGE = ROOT / "view.html"
KIT = ROOT / "PHerc0343P-compact.zip"
CONTRAST = HERE / "results/contrast/PHerc0343P-contrast.zip"
ASSET = ROOT / "view.npz"
DATA_SHA = "4c169ad46d65d311cf1c8835579cfb3c39d9553ab8fd3532c61492d6243b640e"
SEG = "20250511003658"
SITES = {134: 69, 131: 78}
NAMES = {"recovered": 134, "compact": 131, "canonical": 131}
# Canonical JSON digest of {relative member: content SHA-256}. No ZIP metadata.
PROJECT_INPUTS = {
    "recovered": "603ffd94da14033b306be75fa778a96d49380529e1471f934e233f27068d1d45",
    "compact": "5100b750eeba303ea8a12f5e67b7d1ffa42294f1ff6c95520e4215ce41773f81",
    "canonical": "e11f0236e6eec4becc3f61a4095292413256daaeaa99e17c58917467cacf0206",
}
CT = {
    "recovered": "01a73c57e7988b53b2cfcbc8d26a2dbd49e42231f7f4c9213d63e484b70a7773",
    "compact": "a019d43f8d97a6841183895567b358972d83f60cf845b6c1aa77f519b2b985ca",
    "canonical": "b4f7805e780e86bccc4d6981cfcabba9b39956f1b271fa5dd663ead3aa7df449",
}
# Native uint8 stacks and source local XYZ from the recorded experiments.
HASHES = {
    "canonical_base": "bb83632bf2eb47e4c05a8ff9bf53f7c2d88d0c564f2a422ea25c9aa70730500b",
    "canonical_saved": "fe5e3733c8eb9f660ab6ef4321235c8744dae4f016146bf19def9d7cc26b9d8f",
    "canonical_other": "fe5e3733c8eb9f660ab6ef4321235c8744dae4f016146bf19def9d7cc26b9d8f",
    "compact_base": "c99c7648085e42ab70971164af2f1fec5dc8af3713902fa457a0f69e5a508438",
    "compact_other": "beb63fd844ae6e88a415e8650b31e42a017b38c07b3948c269988ec59e2f1161",
    "compact_saved": "039512999bb3111470340ac2ac5325e71a9799111e025dc715be8ba7e8217853",
    "recovered_base": "caf6287fb809c9f72fe090d717c14e2a800e89653b1ca0e3546584c44380f762",
    "recovered_saved": "8a39577c5066149cf02977337561e71876bb15637753835a460f77247d0bb98a",
    "recovered_edit": "28c8675adc57523563b54466311bc049f9abad68a2c60d6d66abd496bdf6a3d3",
    "compact_edit": "622125ed76bed7a0cb1b329d4d4ce5183e06013c2c2ec5b45783a40b4d40591f",
    "canonical_edit": "046c67c8d9e501d65ca46aa3b48e4b7d676fbc84f460f02abc21a4274f5d94ed",
}
# Record sparse byte differences losslessly. Arithmetic is modulo 256.
PARENTS = {
    "compact_base": "canonical_base",
    "canonical_other": "canonical_saved",
    "compact_saved": "canonical_saved",
    "compact_other": "canonical_saved",
}
PAIRS = [
    ("canonical_saved", "compact_saved", 3),
    ("canonical_base", "compact_base", 9),
    ("canonical_saved", "compact_other", 4),
    ("canonical_other", "compact_saved", 3),
    ("canonical_saved", "canonical_other", 0),
    ("compact_other", "compact_saved", 1),
]


def encode(a):
    return base64.b64encode(a.tobytes()).decode("ascii")


def cuts(a, n):
    """Number of requested source planes per 128-voxel block in [a, a+n)."""
    require(a >= 0 and n > 0, "Invalid half-open range")
    return [
        [t, min(a + n, (t + 1) * 128) - max(a, t * 128)]
        for t in range(a // 128, (a + n - 1) // 128 + 1)
    ]


def offsets(start, n, lo, hi, limit):
    """Every even shift retaining the full guard and the original block subset."""
    require(0 <= start <= lo < hi <= start + n <= limit, "Invalid guard or scan limits")
    original = {k for k, _ in cuts(start, n)}
    candidates = []
    for d in range(max(-start, hi - start - n), min(limit - start - n, lo - start) + 1):
        if d % 2:
            continue
        parts = cuts(start + d, n)
        if all(k in original for k, _ in parts):
            candidates.append([d, parts])
    best = min(candidates, key=lambda pair: (len(pair[1]), abs(pair[0]), pair[0]))
    return best[0], candidates


def field_info(row, grids=None):
    """Independently enumerate all lawful Z moves in absolute scan coordinates."""
    col = SITES[row]
    ref = compact.plan(SEG, [row, col])
    if grids is None:
        grids = index.grids(SEG)
    xyz = grids["fine"][row - 2 : row + 3, col - 2 : col + 3].astype(float)
    start = np.array(ref["canonical_box_zyx"][0][::-1], int)
    size = np.array(ref["shape_zyx"][::-1], int)
    low = np.floor(xyz.min((0, 1))).astype(int) - 24
    stop = np.ceil(xyz.max((0, 1))).astype(int) + 25
    axes = [
        offsets(*map(int, q))
        for q in zip(start, size, low, stop, raw.SHAPE[::-1], strict=True)
    ]
    optimum = [a[0] for a in axes]
    alt = start + optimum
    require(
        optimum == [0, 0, (-2 if row == 134 else -6)]
        and alt.tolist() == ref["origin_xyz"],
        "Unexpected compact choice",
    )
    grid = np.rint(xyz - start) + start
    xy = [cuts(int(a), int(n)) for a, n in zip(start[:2], size[:2], strict=True)]
    count = len(xy[0]) * len(xy[1])
    for d, parts in axes[2][1]:
        origin = start + [0, 0, d]
        local = (xyz - origin).astype("<f4")
        require(
            np.array_equal(local.astype(float) + origin, xyz)
            and np.array_equal(np.rint(local) + origin, grid)
            and sum(v for _, v in parts) == size[2],
            "Control position or address changed",
        )
    base = count * len(cuts(int(start[2]), int(size[2])))
    reduced = count * len(cuts(int(alt[2]), int(size[2])))
    require(
        (ref["canonical_chunks"], ref["chunks"]) == (base, reduced)
        and raw.CHUNK_BYTES == 2 * 1024**2,
        "Block inventory differs",
    )
    info = compact.history()
    failure = info["failed"]
    require(
        failure["key"] == raw.PREFIX + "103/46/57" and failure["status"] == 404,
        "Wrong failure",
    )
    require(
        (failure["key"] in ref["avoided_keys"]) == (row == 134),
        "Wrong failed block coverage",
    )
    objects = ref["source_plan"]["objects"]
    require(
        all(q == raw.HEADER or q in info["sha256"] for q in objects), "Unrecorded input"
    )
    return {
        "row": row,
        "col": col,
        "points": xyz.reshape(25, 3).tolist(),
        "size": size.tolist(),
        "start": start.tolist(),
        "origin": alt.tolist(),
        "guard": [low.tolist(), stop.tolist()],
        "moves": axes[2][1],
        "best": optimum[2],
        "xy": xy,
        "original": base,
        "compact": reduced,
    }


def load_data(path=ASSET):
    """Recover the eight measured native stacks, three edits and six CT planes."""
    with np.load(BytesIO(checked(path, DATA_SHA)), allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    planes = {n + "_" + a for n in ("recovered", "compact") for a in "xyz"}
    require(set(data) == set(HASHES) | planes, "Inconsistent asset inventory")
    for k, parent in PARENTS.items():
        data[k] = data[k] + data[parent]
    for k, h in HASHES.items():
        a = data[k]
        dims, dtype = (
            ((5, 5, 3), np.dtype("<f4"))
            if k.endswith("edit")
            else ((5, 312, 312), np.dtype("u1"))
        )
        require(
            (a.shape, a.dtype) == (dims, dtype) and digest(a.tobytes()) == h,
            "Bad input " + k,
        )
    return data


def signed(a, b):
    """Return every unequal native address as [plane,row,column,first,second]."""
    require(
        a.dtype == b.dtype == np.uint8 and a.shape == b.shape == (5, 312, 312),
        "Wrong native stack",
    )
    delta = b.astype(int) - a
    require(np.abs(delta).max() <= 1, "Larger native change than recorded")
    return [
        [*p.tolist(), int(a[tuple(p)]), int(b[tuple(p)])] for p in np.argwhere(delta)
    ]


def catalog():
    """Encode the entire authenticated planning lattice, including refused addresses.

    Each palette row is flags, standard/compact block counts, signed Z/Y/X
    movement, planner caution bits, failure status, placement warning, then
    standard/compact/saved MiB and the builder selector (1 standard, 2 compact).
    Each run is two little-endian uint16 values, length followed by palette ID.
    """
    arrays = index.load()
    warning = json.loads(checked(paired_gap.REFERENCE, GAP_PIN))
    require(warning["index_sha256"] == index.INDEX_PIN, "Changed placement index")
    gap = set(map(tuple, warning["extremes"]))
    require(len(gap) == 82, "Changed placement warnings")
    known = compact.history()["failed"]
    require(
        known["status"] == 404 and known["key"] == raw._key(census.FAILED),
        "Incorrect HTTP failure record",
    )
    failed = np.asarray(census.FAILED) * raw.SIDE
    unit = raw.CHUNK_BYTES // 2**20
    require(unit == 2, "Unexpected CT block size")
    segments = {}
    totals = np.zeros(6, dtype=np.int64)
    for sid in sorted(index.SEGMENTS):
        plans = census.plans(sid, arrays)
        flags = arrays["flags_" + sid]
        rows, cols = flags.shape
        rc = plans["rc"]
        require(
            np.array_equal(np.argwhere(flags == 0), rc), "Incorrect accepted addresses"
        )
        r, c = rc.T
        a, b = plans["canonical_chunks"], plans["compact_chunks"]
        require(np.all((a >= b) & (b > 0)), "Unexpected plan size")
        shape = plans["shape_zyx"]

        def intersects(origin, shape=shape):
            return ((origin < failed + raw.SIDE) & (origin + shape > failed)).all(
                axis=1
            )

        was = intersects(plans["canonical_zyx"])
        kept = intersects(plans["compact_zyx"])
        require(not np.any(kept & ~was), "Unexpected new exposure")
        # 0 unrelated, 1 avoids the key, 2 still needs the key.
        alert = was.astype(int) + kept
        placement = np.zeros((rows, cols), bool)
        for segment, i, j in gap:
            if segment == sid:
                placement[i, j] = True
        caution = arrays["caution_" + sid][r, c]
        table = np.zeros((rows, cols, 13), dtype="<i2")
        table[:, :, 0] = flags
        table[r, c, 1:] = np.column_stack(
            (
                a,
                b,
                plans["shift_zyx"],
                caution,
                alert,
                placement[r, c],
                a * unit,
                b * unit,
                (a - b) * unit,
                1 + (a > b),
            )
        )
        palette, code = np.unique(table.reshape(-1, 13), axis=0, return_inverse=True)
        code = code.ravel()
        boundaries = np.r_[0, np.flatnonzero(np.diff(code)) + 1, code.size]
        runs = np.column_stack((np.diff(boundaries), code[boundaries[:-1]]))
        require(np.max(runs) < 65536 and len(palette) < 65536, "Run out of range")
        require(
            np.array_equal(
                np.repeat(palette[runs[:, 1]], runs[:, 0], axis=0),
                table.reshape(-1, 13),
            ),
            "Non-reversible planning table",
        )
        gains = a > b
        pick = np.argmax(a - b)
        segments[sid] = {
            "shape": [rows, cols],
            "n": len(rc),
            "wins": int(gains.sum()),
            "sample": rc[pick].tolist(),
            "palette": palette.tolist(),
            "runs": encode(runs.astype("<u2")),
        }
        totals += np.asarray(
            [
                len(rc),
                gains.sum(),
                was.sum(),
                kept.sum(),
                placement[r, c].sum(),
                np.count_nonzero(caution),
            ],
            dtype=np.int64,
        )
    require(
        totals.tolist() == [59682, 7551, 20, 18, 82, 1042], "Unexpected planning totals"
    )
    return segments


def panel(data):
    grids = index.grids(SEG)
    plans = [field_info(n, grids) for n in SITES]
    for plan, k in zip(plans, ("recovered", "compact"), strict=True):
        plan["sections"] = {}
        points = np.array(plan["points"])
        local = points - plan["origin"]
        grid = data[k + "_edit"].reshape(25, 3)
        distance = np.linalg.norm(grid - local, axis=1)
        require((distance > 0).all() and distance.max() <= 4, "Invalid edit")
        plan["motion"] = round(float(distance[12]), 6)
        if plan["row"] == 134:
            require(plan["motion"] == 2.461048, "Incorrect point motion")
        for i, axis in enumerate("xyz"):
            a = data[k + "_" + axis]
            require(
                a.dtype == np.uint8
                and a.shape == tuple(np.delete(plan["size"], i)[::-1]),
                "Wrong CT section",
            )
            plan["sections"][axis] = encode(a)
    world = [
        data[k + "_edit"].astype(float) + a
        for k, a in [("canonical", plans[1]["start"]), ("compact", plans[1]["origin"])]
    ]
    require(
        np.argwhere(world[0] != world[1]).tolist() == [[0, 0, 2]],
        "Different saved controls",
    )
    z = [float(a[0, 0, 2]) for a in world]
    places = [float(np.float32(q)) for q in z]

    def change(name):
        return int(
            np.count_nonzero(data[name + "_base"][2] != data[name + "_saved"][2])
        )

    require(change("recovered") == 74836, "Wrong recovered edit")
    values = {}
    for k in HASHES:
        if k.endswith("_edit") or k.startswith("recovered"):
            continue
        if k in PARENTS:
            key = PARENTS[k]
            values[k] = [key, signed(data[key], data[k])]
        else:
            values[k] = encode(data[k])
    comparisons = []
    for a, b, expected in PAIRS:
        diff = signed(data[a], data[b])
        require(len(diff) == expected, "Native changes differ")
        comparisons.append([a, b, diff])
    return {
        "fields": plans,
        "stacks": values,
        "pairs": comparisons,
        "recovered": [encode(data["recovered_" + k][2]) for k in ("base", "saved")],
        "corners": [z, places],
        "source": compact.history()["failed"],
        "plans": catalog(),
    }


def page(data):
    body = json.dumps(
        panel(data), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    template = (HERE / "compact_view.html.in").read_text(encoding="utf8")
    require(
        not any(x in body for x in "<>&") and template.count("__EVIDENCE__") == 1,
        "Invalid page inputs",
    )
    return template.replace("__EVIDENCE__", body).encode()


def project(path, name, plan):
    """Read only named crop members. Do not execute or extract an archive."""
    row = NAMES[name]
    origin = plan["start" if name == "canonical" else "origin"]
    shape = tuple(plan["size"][::-1])
    with ZipFile(path) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "Repeated ZIP member")
        inputs = {}
        keys = ["field.json", "ct.zarr/.zattrs", "ct.zarr/.zarray", "ct.zarr/meta.json"]
        keys.extend(
            f"{folder}.tifxyz/{part}"
            for folder in ("local", "saved")
            for part in field.COMPONENTS
        )
        keys.extend(
            "ct.zarr/" + ".".join(map(str, q))
            for q in product(*(range((d + 63) // 64) for d in shape))
        )
        for key in keys:
            info = z.getinfo(f"row-{row}/" + key)
            require(info.file_size <= 262144, "Oversized project member")
            inputs[key] = z.read(info)
        pins = {k: digest(v) for k, v in inputs.items()}
        require(
            digest(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode())
            == PROJECT_INPUTS[name],
            "Changed project input",
        )
        get = inputs.__getitem__
        s = json.loads(get("field.json"))
        require(
            s["origin_xyz"] == origin
            and s["center_rc"] == [row, SITES[row]]
            and s["shape_zyx"] == list(shape)
            and s["ct_sha256"] == CT[name]
            and s["segment"] == SEG
            and s["target"] == raw.VOLUME
            and s["voxel_um"] == 2.215,
            "Unrecognized crop",
        )
        header = json.loads(get("ct.zarr/.zarray"))
        require(
            header["shape"] == list(shape)
            and header["chunks"] == [64] * 3
            and header["dtype"] == "|u1"
            and header["order"] == "C"
            and header["compressor"] is None
            and not header["filters"],
            "Wrong CT format",
        )
        ct = np.empty(shape, dtype=np.uint8)
        for idx in product(*(range((d + 63) // 64) for d in shape)):
            chunk = np.frombuffer(
                get("ct.zarr/" + ".".join(map(str, idx))), "u1"
            ).reshape((64,) * 3)
            region = tuple(slice(64 * v, 64 * v + 64) for v in idx)
            ct[region] = chunk[tuple(slice(0, d) for d in ct[region].shape)]
        require(digest(ct.tobytes()) == CT[name], "Crop bytes differ")
        base = np.array(plan["points"]).reshape(5, 5, 3) - origin
        for folder in ("local", "saved"):
            xyz = np.stack(
                [
                    tifffile.imread(BytesIO(get(folder + ".tifxyz/" + k + ".tif")))
                    for k in "xyz"
                ],
                -1,
            )
            require(
                xyz.dtype == np.float32 and xyz.shape == (5, 5, 3),
                "Unexpected XYZ format",
            )
            if folder == "local":
                require(np.array_equal(xyz, base), "Changed original controls")
            else:
                require(
                    digest(xyz.tobytes()) == HASHES[name + "_edit"],
                    "Changed saved edit",
                )
        if name == "recovered":
            for point in (base[2, 2], xyz[2, 2]):
                lower = np.floor(point[::-1]).astype(int)
                require(
                    np.all(ct[tuple(slice(q, q + 2) for q in lower)] == 31),
                    "Unexpected center sample",
                )
        return s, ct, xyz


def native(data, plans, appimage):
    """Optional offline rendering with the pinned Linux Villa build."""
    world = {
        name: data[name + "_edit"].astype(float)
        + plan["start" if name == "canonical" else "origin"]
        for name, plan in plans.items()
    }
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "work"
        root.mkdir()
        command = app.app_command(Path(appimage).resolve(), root)
        for name, p in plans.items():
            # Generate the identical uncompressed 64³ array from the checked voxels.
            s, ct, _ = project(CONTRAST if name == "canonical" else KIT, name, p)
            grid = np.array(p["points"]).reshape(5, 5, 3)
            other = "canonical" if name == "compact" else "compact"
            jobs = {"base": grid, "saved": world[name]}
            if name != "recovered":
                jobs["other"] = world[other]
            builder.write_volume(ct, root / "ct.zarr", s["volume"], s["voxel_um"])
            for mode, g in jobs.items():
                local = (g - s["origin_xyz"]).astype("<f4")
                require(
                    np.array_equal(local.astype(float) + s["origin_xyz"], g),
                    "Nonexact projection",
                )
                dst = root / "local.tifxyz"
                builder.grid_files(dst, local, s["scale"], field.numeric_id(s))
                a = app.render(command, root, s, "base")
                require(
                    digest(a.tobytes()) == HASHES[name + "_" + mode],
                    "Stock render differs",
                )
                data[name + "_" + mode] = a
                shutil.rmtree(dst)
                shutil.rmtree(root / "base")
            shutil.rmtree(root / "ct.zarr")


def project_assets(kit=KIT, contrast=CONTRAST):
    """Check every CT voxel, saved control and embedded plane against the paired archives."""
    plans = {n: field_info(r) for n, r in NAMES.items()}
    assets = {}
    for n, plan in plans.items():
        _, ct, edit = project(contrast if n == "canonical" else kit, n, plan)
        assets[n + "_edit"] = edit
        if n != "canonical":
            pos = np.rint(np.array(plan["points"][12]) - plan["origin"]).astype(int)
            for i, k in enumerate("xyz"):
                assets[n + "_" + k] = np.ascontiguousarray(
                    np.take(ct, int(pos[i]), axis=2 - i)
                )
    return plans, assets


def packed(data):
    """Recreate the compact evidence ZIP with fixed order and lossless differences."""
    values = data.copy()
    for k, parent in PARENTS.items():
        values[k] = data[k] - data[parent]
    out = BytesIO()
    np.savez_compressed(out, **dict(sorted(values.items())))
    return out.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--assets-out",
        type=Path,
        help="Rebuild the NPZ from both kits in a new file, requires --appimage",
    )
    mode.add_argument("--output", type=Path, help="Write a new standalone page")
    mode.add_argument(
        "--verify", action="store_true", help="Compare with the released page (default)"
    )
    cli.add_argument(
        "--projects",
        action="store_true",
        help="Also read both project archives, with no network",
    )
    cli.add_argument(
        "--appimage", type=Path, help="Run isolated stock replay, implies --projects"
    )
    a = cli.parse_args()
    try:
        if a.assets_out and not a.appimage:
            cli.error("--assets-out requires --appimage")
        if a.projects or a.appimage:
            plans, inputs = project_assets()
            if a.appimage:
                native(inputs, plans, a.appimage)
            if a.assets_out:
                body = packed(inputs)
                require(
                    digest(body) == DATA_SHA,
                    "Different NPZ encoding or render. Use the pinned environment.",
                )
                with a.assets_out.open("xb") as target:
                    target.write(body)
                print("Built evidence", len(body), "bytes · SHA-256", digest(body))
                return
        data = load_data()
        if a.projects or a.appimage:
            for k, value in inputs.items():
                require(np.array_equal(value, data[k]), "Changed project data " + k)
        body = page(data)
        if a.output:
            with a.output.open("xb") as target:
                target.write(body)
        else:
            require(PAGE.read_bytes() == body, "Released HTML differs")
        print("Verified", len(body), "bytes · SHA-256", digest(body))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, BadZipFile) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
