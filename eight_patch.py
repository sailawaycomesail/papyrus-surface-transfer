"""Inspect or export a 128-square PHerc0841 donor field using the bundled grids."""

from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
import tifffile

import ct
import eight_grid as eg
import eight_render as render
from continuous import save, write_json
from ink import digest
from mesh import FILES, save_grid
from nine_export import frame_checks
from nine_render import chunks
from pitch_patch import destination
from pitch_plan import require
from ray_fields import METHODS
from ray_plan import HALO, SIDE, rect
from ray_villa import images, native, verify_export

GRID_SHA = "c92d9332f63556fb0891ac642a9a3425b428c92cec5a13b67f0f4a3c88ef1417"
EXAMPLES = {
    "20260220213127": [384, 3328],
    "20260220214732": [640, 2048],
    "20260221022814": [256, 2432],
}
EXAMPLE_SHA = "a98fbbbe955e6840525153924afd0911609e711f5334913ee680f7cfb0a98641"


def grid(segment):
    """Load one native control grid and its outside-source flags, without CT access."""
    folder = eg.grid_name(segment)
    payload = (eg.ROOT / "grids.zip").read_bytes()
    require(sha256(payload).hexdigest() == GRID_SHA, "Different donor archive")
    with ZipFile(BytesIO(payload)) as z:
        record = json.loads(z.read("manifest.json"))
        entry = record["geometry"]["segments"][segment]

        def member(key):
            data = z.read(key)
            require(
                sha256(data).hexdigest() == record["sha256"][key],
                "Different grid member",
            )
            return data

        a = np.stack(
            [
                tifffile.imread(BytesIO(member(f"{folder}/{axis}.tif")))
                for axis in "xyz"
            ],
            axis=-1,
        )
        outside = tifffile.imread(BytesIO(member(entry["outside_fine_file"])))
        meta = json.loads(member(folder + "/meta.json"))
    require(
        meta["scale"] == [eg.SCALE] * 2
        and a.shape == (*eg.SHAPES[segment], 3)
        and a.dtype == np.float32
        and eg.digest(a) == eg.TARGETS[segment]
        and outside.shape == a.shape[:2]
        and np.isin(outside, [0, 255]).all()
        and int(np.count_nonzero(outside)) == entry["outside_fine"],
        "Unexpected donor or flags",
    )
    return a, outside != 0


def geometry(segment, origin, method="guard"):
    """Use global centered coordinates. Include the full tangent and repair halo."""
    require(
        segment in eg.SEGMENTS and method in METHODS,
        "Use a known segment and checked ray method",
    )
    require(
        len(origin) == 2
        and all(
            type(i) is int and 0 <= i <= size - SIDE
            for i, size in zip(origin, eg.CANVAS[segment], strict=True)
        ),
        "Origin outside the pooled canvas",
    )
    origin = list(origin)
    lo, hi = rect(origin, eg.SCALE)
    require(
        all(
            0 <= i <= j < k for i, j, k in zip(lo, hi, eg.SHAPES[segment], strict=True)
        ),
        "Halo extends beyond the grid",
    )
    g, flags = grid(segment)
    ext = np.s_[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
    require(eg.present(g[ext]).all(), "A control in the field or halo is missing")
    frame = render.geometry(g, origin)[method]
    p, n, ok, valid = frame
    box = render.box_limits([frame], render.DEPTH)
    keys = list(chunks(box))
    require(
        len(keys) <= 192
        and min(box[0]) >= 0
        and (np.array(box[1]) * 64 < eg.DONOR_ZYX).all(),
        "Invalid donor footprint",
    )
    info = {
        "sample": eg.SAMPLE,
        "segment": segment,
        "volume": eg.DONOR,
        "method": method,
        "volume_url": ct.BASE + render.META["path"] + "0/",
        "volume_metadata_sha256": render.META["sha256"],
        "shape_zyx": list(eg.DONOR_ZYX),
        "voxel_um": 9.366,
        "grid_archive_sha256": GRID_SHA,
        "grid_sha256": eg.TARGETS[segment],
        "grid_sources_sha256": eg.SOURCES,
        "grid_directory": eg.grid_name(segment),
        "origin_rc": origin,
        "shape_rc": [SIDE, SIDE],
        "canvas_rc": list(eg.CANVAS[segment]),
        "control_rc": "(origin_rc + local_rc + 0.5) / 5",
        "control_vertices_rc_inclusive": [lo, hi],
        "halo_pixels": HALO,
        "outside_fine_controls_with_halo": int(flags[ext].sum()),
        "fine_volume": eg.FINE,
        "depth_um": render.DEPTH_UM.tolist(),
        "depth_voxels": render.DEPTH.tolist(),
        "center_plane": 10,
        "plane10_offset_um": float(render.DEPTH_UM[10]),
        "nominal_pitch_um": 9.612,
        "ray": "Level-zero XYZ + depth_voxels[k] * signed unit direction. XYZ is at zero offset.",
        "valid_pixels": int(valid.sum()),
        "certified_quads": int(ok.sum()),
        "xyz_sha256": digest(p.astype("<f8")),
        "direction_sha256": digest(n.astype("<f8")),
        "mask": "Keep valid.tif with the stack. Masked rays have zero CT, zero direction and XYZ (-1,-1,-1). CT can also be zero on valid rays.",
        "chunks_zyx": [list(k) for k in keys],
        "box_zyx": box,
    }
    return info, frame


def address(info):
    r, c = info["origin_rc"]
    return f"{info['segment']}-on-{eg.DONOR}-r{r}-c{c}-{info['method']}.tifxyz"


def check_data(info, stack, frame):
    frame_checks(stack, frame)
    p, n, ok, valid = frame
    require(
        info["sample"] == eg.SAMPLE
        and info["segment"] in eg.SEGMENTS
        and len(info["origin_rc"]) == 2
        and all(
            type(x) is int and 0 <= x <= limit - SIDE
            for x, limit in zip(
                info["origin_rc"], eg.CANVAS[info["segment"]], strict=True
            )
        )
        and info["grid_sha256"] == eg.TARGETS[info["segment"]]
        and info["volume"] == eg.DONOR
        and info["method"] in METHODS
        and info["valid_pixels"] == int(valid.sum())
        and info["certified_quads"] == int(ok.sum())
        and info["xyz_sha256"] == digest(p.astype("<f8"))
        and info["direction_sha256"] == digest(n.astype("<f8"))
        and info["depth_voxels"] == render.DEPTH.tolist()
        and info["depth_um"] == render.DEPTH_UM.tolist(),
        "Inconsistent rays or volume",
    )
    box = render.box_limits([frame], render.DEPTH)
    keys = list(chunks(box))
    hashes = info["chunk_sha256_zyx"]
    require(
        info["box_zyx"] == box
        and info["chunks_zyx"] == [list(k) for k in keys]
        and set(hashes) == {",".join(map(str, k)) for k in keys}
        and all(
            isinstance(h, str) and len(h) == 64 and set(h) <= set("0123456789abcdef")
            for h in hashes.values()
        ),
        "Wrong donor chunk ledger",
    )


def export(out, info, stack, frame, binary=None):
    """Write into a fresh folder only after verifying the emitted arrays."""
    out = Path(out)
    destination(out)
    check_data(info, stack, frame)
    p, n, ok, valid = frame
    xyz = np.where(valid[..., None], p, -1).astype("<f4")
    directions = np.where(valid[..., None], n, 0).astype("<f4")
    fields = {
        "stack": (stack, "ZYX"),
        "plane10": (stack[10], "YX"),
        "xyz": (xyz.transpose(2, 0, 1), "CYX"),
        "normal": (directions.transpose(2, 0, 1), "CYX"),
        "valid": (valid.astype("u1"), "YX"),
        "quad_ok": (ok.astype("u1"), "YX"),
    }
    result = {
        **info,
        "dense_grid": address(info),
        "stack_sha256": digest(stack),
        "zero_valid": int((valid & ~stack.any(axis=0)).sum()),
    }
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        result["files"] = {
            name + ".tif": save(stage, name, a, axes)
            for name, (a, axes) in fields.items()
        }
        dst = stage / result["dense_grid"]
        pts = xyz[valid]
        save_grid(
            dst,
            xyz,
            {"type": "seg", "format": "tifxyz", "scale": [1.0, 1.0]},
            {"bbox": [pts.min(0).tolist(), pts.max(0).tolist()]},
        )
        result["dense_grid_files_sha256"] = {
            k: sha256((dst / k).read_bytes()).hexdigest() for k in FILES
        }
        _, err = verify_export(images(stage, result), *frame, render.DEPTH)
        result["max_float32_location_error_voxels"] = err
        if binary:
            native(binary, dst, xyz, valid)
        write_json(stage / "map.json", result)
        (stage / "DATA.md").write_bytes((eg.HERE / "DATA.md").read_bytes())
        destination(out)
        stage.rename(out)
    return result


def run(
    segment,
    origin,
    out=None,
    *,
    method="guard",
    fetch=False,
    workers=2,
    binary=None,
    allow_extrapolated=False,
):
    require(
        type(fetch) is bool
        and type(allow_extrapolated) is bool
        and type(workers) is int
        and 1 <= workers <= 4,
        "Invalid access mode or worker count",
    )
    if out is not None:
        destination(Path(out))
    info, frame = geometry(segment, origin, method)
    if out is None:
        require(not fetch, "Geometry inspection does not fetch CT")
        return info
    require(
        allow_extrapolated or info["outside_fine_controls_with_halo"] == 0,
        "Outside fine CT. Use --allow-extrapolated only for donor inspection.",
    )
    with render.access(fetch):
        block, hashes = render.load_box(render.scan(), info["box_zyx"], workers)
    stack = render.sample(block, frame, render.DEPTH)
    return export(out, {**info, "chunk_sha256_zyx": hashes}, stack, frame, binary)


GUIDE = """PHerc0841 | Guarded CT from the 9.366 micrometer donor 20250821151531

Each segment folder is the first row-major field in its study roster.
Use stack.tif and valid.tif together. Each stack contains 21 CT planes.
The stored XYZ coordinates are at zero offset. Plane 10 lies +1.2015
micrometers along normal.tif. The plane interval is 9.612 micrometers.
Read map.json for coordinates, hashes and the exact signed offsets.
Excluded centers have zero CT and direction, with XYZ (-1,-1,-1).
The local TIFXYZ contains centered positions already. Use a unit step.
Linear interpolation near holes can discard more positions.
These are inspection examples. Check local sheet identity before use.
Source https://scrollprize.org/data
Keep DATA.md and the manifest. Data and derivatives are CC BY-NC 4.0.
"""


def bundle(root):
    files = {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }
    files["DATA.md"] = (eg.HERE / "DATA.md").read_bytes()
    files["README.txt"] = GUIDE.encode()
    manifest = {
        "sample": eg.SAMPLE,
        "volume": eg.DONOR,
        "method": "guard",
        "origins_rc": EXAMPLES,
        "grid_archive_sha256": GRID_SHA,
        "source": "Vesuvius Challenge and contributing surface authors, https://scrollprize.org/data",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
        "changes": "Transferred fine surfaces, centered donor CT interpolation and local ray checks.",
        "sha256": {k: sha256(v).hexdigest() for k, v in files.items()},
    }
    files["manifest.json"] = (
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    ).encode()
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            item = ZipInfo(name, (2026, 12, 25, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            item.compress_type = ZIP_DEFLATED
            z.writestr(item, data, compresslevel=6)
    return buf.getvalue()


def examples(*, fetch=False, workers=2, binary=None):
    """Reconstruct all three examples from donor CT and released control grids."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for segment, origin in EXAMPLES.items():
            run(
                segment,
                origin,
                root / segment,
                fetch=fetch,
                workers=workers,
                binary=binary,
            )
        return bundle(root)


def verify_examples(raw, binary=None):
    """Replay the geometry and all exports offline, reusing the three CT stacks."""
    require(sha256(raw).hexdigest() == EXAMPLE_SHA, "Different example archive")
    with ZipFile(BytesIO(raw)) as z, TemporaryDirectory() as tmp:
        manifest = json.loads(z.read("manifest.json"))
        files = manifest["sha256"]
        require(
            not z.comment
            and z.namelist() == sorted([*files, "manifest.json"])
            and all(
                not v.comment and not v.extra and not v.is_dir() for v in z.infolist()
            )
            and all(sha256(z.read(k)).hexdigest() == h for k, h in files.items()),
            "Example manifest mismatch",
        )
        root = Path(tmp)
        for segment, origin in EXAMPLES.items():
            info, frame = geometry(segment, origin)
            original = json.loads(z.read(segment + "/map.json"))
            info["chunk_sha256_zyx"] = original["chunk_sha256_zyx"]
            stack = tifffile.imread(BytesIO(z.read(segment + "/stack.tif")))
            regenerated = export(root / segment, info, stack, frame, binary)
            require(original == regenerated, "Example metadata differs")
        require(bundle(root) == raw, "Offline export differs")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("segment", nargs="?", choices=eg.SEGMENTS)
    p.add_argument("row", nargs="?", type=int)
    p.add_argument("column", nargs="?", type=int)
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--method", choices=METHODS, default="guard")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument(
        "--allow-extrapolated",
        action="store_true",
        help="Allow donor fields with controls outside fine CT",
    )
    p.add_argument(
        "--examples-out",
        type=Path,
        help="Recreate all three example fields in a new ZIP",
    )
    p.add_argument("--binary", type=Path, default=os.environ.get("PITCH_VILLA_BINARY"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Inspect the grid and CT footprint without reading CT",
    )
    mode.add_argument(
        "--cache-only",
        action="store_true",
        help="Read donor CT only from the local cache",
    )
    mode.add_argument(
        "--fetch", action="store_true", help="Allow download of missing donor CT chunks"
    )
    mode.add_argument(
        "--verify-examples",
        action="store_true",
        help="Replay the packaged exports without any CT cache",
    )
    args = p.parse_args()
    try:
        if args.examples_out or args.verify_examples:
            require(
                args.segment is None
                and args.method == "guard"
                and not args.allow_extrapolated,
                "Example mode fixes the method, segments and origins",
            )
            if args.verify_examples:
                require(not args.examples_out, "Use a separate mode for regeneration")
                raw = (eg.ROOT / "examples.zip").read_bytes()
                verify_examples(raw, args.binary)
            else:
                require(
                    not args.check,
                    "Choose --cache-only or --fetch to regenerate the examples",
                )
                destination(args.examples_out)
                raw = examples(
                    fetch=args.fetch, workers=args.workers, binary=args.binary
                )
                require(
                    sha256(raw).hexdigest() == EXAMPLE_SHA, "Different donor replay"
                )
                with args.examples_out.open("xb") as f:
                    f.write(raw)
            print("Verified three PHerc0841 examples", EXAMPLE_SHA)
            return
        require(
            args.column is not None and args.check == (args.out is None),
            "Use SEGMENT ROW COLUMN and add NEW_FOLDER except with --check",
        )
        info = run(
            args.segment,
            [args.row, args.column],
            args.out,
            method=args.method,
            fetch=args.fetch,
            workers=args.workers,
            binary=args.binary,
            allow_extrapolated=args.allow_extrapolated,
        )
        if args.check:
            print(json.dumps(info, indent=2))
        else:
            print(
                f"Wrote {info['valid_pixels']} valid rays to {args.out}. Keep valid.tif and normal.tif."
            )
    except (KeyError, ValueError, OSError, RuntimeError, BadZipFile) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
