"""Build and check six PHerc0814 December grids on the original level-0 UV canvas."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np
import tifffile

from pitch_villa import COMMIT, FILES, invoke, read, require, unpack

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "pitch"
ZIP = ROOT / "grids.zip"
RECEIPT = ROOT / "grids.json"
SELECTED = ROOT.parent / "selected"
SAMPLE = "PHerc0814"
SOURCE, TARGET, FINE = "20250804134230", "20261223201937", "20260309142202"
CONTROL = "20260226000000"
STEP, SIDE = 0.05, 128
PROJECT = "https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.8.0"
DATA = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
NOTE = f"""PHerc0814 / six level-0 surface grids for the December reconstruction

Extract the ZIP. Open a .tifxyz directory against PHerc0814 volume {TARGET}
(9.362 micrometers per voxel). Keep its three coordinate TIFFs together with
meta.json. The target scan is separate. The six grids contain geometry only.

Vesuvius Challenge contributors traced the fine surfaces on {FINE}.
The selected smooth transfer maps the corresponding historical t2 grids on
{SOURCE} into the December volume. This download preserves every December
XYZ byte and every hole. It gives each copy a new UUID and changes the raster
scale to [0.05, 0.05] to match the level-0 UV canvas of the fine surface layers.
Each control interval spans 20 pixels in each direction. The sign and size of
the coordinate values are unchanged. Do not resize the XYZ values.

Use zero-based row and column indices. Villa fullRaster samples i * 0.05 in
control coordinates. The study samples (i + 0.5) * 0.05 on each axis. Set an
explicit origin to reproduce the latter. A final strip may have no complete
cell. Missing vertices are (-1, -1, -1). Check the intended sheet before use.
The grid pitch varies locally. Matching a canvas cannot confirm writing.

manifest.json identifies each source, canvas, selected site and file digest.
Keep DATA.md, this change notice and the manifest with any redistributed copy.
Vesuvius Challenge data and derivatives are licensed under CC BY-NC 4.0.
https://scrollprize.org/data
https://creativecommons.org/licenses/by-nc/4.0/
OpenAI Codex agents performed this independent work without human verification.
Versioned source files, relative links in DATA.md and reproduction instructions
{PROJECT}
"""


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def hashes(files):
    return {name: sha256(data).hexdigest() for name, data in files.items()}


def decode(files):
    a = np.stack([tifffile.imread(BytesIO(files[name])) for name in FILES[:3]], axis=-1)
    require(a.dtype == np.float32 and a.ndim == 3, "Unexpected XYZ encoding")
    valid = (np.isfinite(a) & (a >= 0)).all(-1)
    require(valid.any() and (a[~valid] == -1).all(), "Invalid vertex or missing marker")
    bounds = [a[valid].min(0).tolist(), a[valid].max(0).tolist()]
    return a, valid, bounds


def matching(row, source, plan, files):
    segment = row["segment"]
    require(hashes(files) == row["sha256"], "Different selected grid")
    xyz, valid, bbox = decode(files)
    require(
        sha256(xyz.tobytes()).hexdigest() == plan["selected_xyz"],
        "Study coordinates changed",
    )
    old = json.loads(files["meta.json"])
    expected = {
        "uuid": Path(row["directory"]).stem,
        "format": "tifxyz",
        "type": "seg",
        "scale": row["scale"],
        "bbox": bbox,
    }
    require(
        old == expected and row["bbox"] == bbox, "Unexpected metadata or bounding box"
    )
    h, w = valid.shape
    require(
        [h, w] == row["shape_rc"] and valid.sum() == row["retained"],
        "Shape or hole mismatch",
    )
    recipe = plan["recipe"]
    require(
        recipe["level"] == 0
        and recipe["aligned_step"] == STEP
        and recipe["native_step_rc"] == old["scale"][::-1],
        "Unexpected UV recipe",
    )
    uid = f"{SAMPLE}-{segment}-level0-on-{TARGET}"
    meta = {**old, "uuid": uid, "scale": [STEP, STEP]}
    files["meta.json"] = encode(meta)
    layer = source["fine_layers"] + "0/"
    require(
        f"volume-{FINE}.zarr/0/" in layer
        and f"{segment}-on-{FINE}-" in source["fine_grid"],
        "Unexpected reference layer",
    )
    sites = []
    for site in plan["sites"]:
        r, c = site["origin_rc"]
        require(
            0 <= r <= 20 * h - SIDE
            and 0 <= c <= 20 * w - SIDE
            and r % SIDE == c % SIDE == 0
            and site["layer"] == f"{layer}0/{r // SIDE}/{c // SIDE}",
            "Unexpected site address",
        )
        sites.append([r, c])
    require(
        len(sites) == 3 and len(set(map(tuple, sites))) == 3,
        "Duplicate or missing study site",
    )
    return {
        "segment": segment,
        "directory": uid + ".tifxyz",
        "shape_rc": [h, w],
        "canvas_rc": [20 * h, 20 * w],
        "bbox": bbox,
        "sites_rc": sites,
        "valid_vertices": int(valid.sum()),
        "holes": int((~valid).sum()),
        "source_t2": row["source_path"],
        "fine_grid": source["fine_grid"],
        "fine_layers_level0": layer,
        "fine_layer_metadata_sha256": source["pins"][layer + ".zarray"],
        "selected_directory": row["directory"],
        "selected_scale_xy": old["scale"],
        "selected_xyz_sha256": plan["selected_xyz"],
        "median_pitch_rc_um": recipe["aligned_pitch_rc_um"],
        "sha256": hashes(files),
    }


def contents():
    plan = read(ROOT / "plan.json")
    sources = read(ROOT / "sources.json")
    selected = read(SELECTED / (SAMPLE + ".json"))
    cases = sorted(set(sources) - {CONTROL})
    require(
        len(cases) == 6
        and set(plan["segments"]) == set(sources)
        and plan["size"] == SIDE,
        "Unexpected plan",
    )
    require(
        [selected[k] for k in ("sample", "source", "target", "method")]
        == [SAMPLE, SOURCE, TARGET, "smooth"],
        "Wrong transfer",
    )
    rows = {r["segment"]: r for r in selected["grids"]}
    files = {"DATA.md": (HERE / "DATA.md").read_bytes(), "README.txt": NOTE.encode()}
    records = []
    with ZipFile(SELECTED / selected["archive"]) as z:
        require(
            json.loads(z.read("manifest.json")) == selected,
            "Different selected manifests",
        )
        for key in cases:
            row = rows[key]
            raw = {f: z.read(row["directory"] + "/" + f) for f in FILES}
            record = matching(row, sources[key], plan["segments"][key], raw)
            records.append(record)
            for k, data in raw.items():
                files[record["directory"] + "/" + k] = data
    manifest = {
        "sample": SAMPLE,
        "source": SOURCE,
        "target": TARGET,
        "fine_volume": FINE,
        "target_voxel_um": 9.362,
        "scale_xy": [STEP, STEP],
        "site_shape_rc": [SIDE, SIDE],
        "coordinates": {
            "indices": "Zero-based (row, column), with each site specified by its upper-left pixel. Array shapes list rows then columns.",
            "scale": "Stored control intervals per raster pixel, in column then row order. Each interval spans 20 pixels.",
            "canvas": "Each raster dimension is the stored vertex count times 20. Use only complete four-corner cells.",
            "xyz": "X, Y, Z in target level-0 volume voxels. The missing marker is (-1, -1, -1). Bounds contain valid vertices only.",
            "native": "control = index * 0.05, per axis, in Villa fullRaster",
            "study": "control = (index + 0.5) * 0.05, per axis, matching the study samples",
            "selected_to_level0": "With the same phase p (0 or 0.5), new_index = (old_index + p) * selected_scale / 0.05 - p. Keep fractional positions.",
        },
        "project": PROJECT,
        "data_root": DATA,
        "license": "CC BY-NC 4.0",
        "selected_archive": selected["archive"],
        "inputs_sha256": hashes(
            {f: (ROOT / f).read_bytes() for f in ("plan.json", "sources.json")}
        ),
        "grids": records,
        "sha256": hashes(files),
    }
    files["manifest.json"] = encode(manifest)
    return files


def pack(path):
    files = contents()
    with ZipFile(path, "x") as z:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_STORED
            z.writestr(entry, data)


def positions(xyz, origin, offset):
    """Use exact study axes, all four corners and float64 bilinear arithmetic."""
    r, c = [(start + np.arange(SIDE) + offset) * STEP for start in origin]
    y, x = r.astype(int), c.astype(int)
    fy, fx = r - y, c - x
    result = np.zeros((SIDE, SIDE, 3), float)
    for i, wy in enumerate([1 - fy, fy]):
        for j, wx in enumerate([1 - fx, fx]):
            corner = xyz[y[:, None] + i, x + j]
            require((corner >= 0).all(), "Site intersects a missing cell")
            result += corner * (wy[:, None] * wx)[..., None]
    return result


def native(reader, grid, record, xyz, valid):
    requests = []
    for start in record["sites_rc"]:
        requests.append((start, None, [SIDE, SIDE]))
        requests.append(([(v + 0.5) * STEP for v in start], [STEP, STEP], [SIDE, SIDE]))
    head, points, mask, maps = invoke(reader, grid, requests, vertices=True)
    require(
        head["uuid"] == grid.stem
        and head["scale_rc"] == [STEP, STEP]
        and head["full_shape_rc"] == record["canvas_rc"],
        "Villa metadata mismatch",
    )
    require(
        np.array_equal(mask, valid) and points.tobytes() == xyz.tobytes(),
        "Villa vertex or validity mismatch",
    )
    rows = []
    for i, start in enumerate(record["sites_rc"]):
        integer, center = maps[2 * i : 2 * i + 2]
        ref = positions(xyz, start, 0.5)

        def delta(a, b):
            return np.linalg.norm(a.astype(float) - b, axis=-1)

        err = max(
            float(delta(integer, positions(xyz, start, 0)).max()),
            float(delta(center, ref).max()),
        )
        require(
            np.isfinite(integer).all() and np.isfinite(center).all() and err < 0.005,
            "Native raster comparison failed",
        )
        rows.append(
            {
                "segment": record["segment"],
                "origin_rc": start,
                "max_xyz_error_voxels": err,
                "center_max_error_voxels": float(delta(center, ref).max()),
                "integer_to_center_median_voxels": float(
                    np.median(delta(integer, ref))
                ),
            }
        )
    return rows


def verify(archive=ZIP, reader=None):
    files = contents()
    manifest = json.loads(files["manifest.json"])
    grids = manifest["grids"]
    checks = []
    with ZipFile(archive) as z:
        require(
            sorted(z.namelist()) == sorted(files), "Duplicate, absent or extra member"
        )
        for name, data in files.items():
            require(z.read(name) == data, "Different content in " + name)
        for record in grids:
            name = record["directory"]
            xyz, valid, _ = decode({k: z.read(name + "/" + k) for k in FILES})
            for start in record["sites_rc"]:
                positions(xyz, start, 0.5)
            if reader:
                with TemporaryDirectory() as tmp:
                    path = unpack(z, name, Path(tmp), record["sha256"])
                    checks.extend(native(reader, path, record, xyz, valid))
    summary = {
        "sha256": sha256(Path(archive).read_bytes()).hexdigest(),
        "bytes": Path(archive).stat().st_size,
        "members": len(files),
        "grids": len(grids),
        "valid_vertices": sum(g["valid_vertices"] for g in grids),
        "holes": sum(g["holes"] for g in grids),
        "sites": sum(len(g["sites_rc"]) for g in grids),
        "site_positions": sum(len(g["sites_rc"]) * SIDE * SIDE for g in grids),
    }
    if reader:
        summary["native"] = {
            "villa_commit": COMMIT,
            "sites": checks,
            "max_xyz_error_voxels": max(t["max_xyz_error_voxels"] for t in checks),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "verify"])
    parser.add_argument("--output", type=Path, help="Unused ZIP path for pack")
    parser.add_argument("--archive", type=Path, help="Alternate ZIP to verify")
    parser.add_argument("--reader", type=Path, help="Optional compiled pitch-villa")
    parser.add_argument(
        "--receipt", type=Path, help="Write a new JSON verification report"
    )
    args = parser.parse_args()
    if args.action == "pack":
        if not args.output or args.archive:
            parser.error("Use pack --output NEW.zip")
        path = args.output
        pack(path)
    else:
        if args.output:
            parser.error("Use verify --archive EXISTING.zip")
        path = args.archive or ZIP
    result = verify(path, args.reader)
    if args.action == "verify" and args.archive is None:
        saved = read(RECEIPT)
        require(
            all(saved[k] == v for k, v in result.items()), "Different published receipt"
        )
    if args.receipt:
        with args.receipt.open("xb") as f:
            f.write(encode(result))
    print(json.dumps({k: v for k, v in result.items() if k != "native"}, indent=2))


if __name__ == "__main__":
    main()
