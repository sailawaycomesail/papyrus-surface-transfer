"""Save checked PHerc0009B CT, XYZ, signed directions, validity and dense TIFXYZ."""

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

import ct
import nine_grid as ng
import nine_render as render
from continuous import save, write_json
from ink import digest
from mesh import FILES, save_grid
from pitch_patch import destination
from pitch_plan import require

ROOT = ng.ROOT
METHODS = ("previous", "unchanged", "axial", *render.METHODS)
SIDE = render.SIDE
OFFSET = float(render.DEPTH_UM[10])
EXAMPLE = (5632, 2304)
EXAMPLE_SHA = "c697744a75a9c8869195051602b0ea6f91c5ac4599441627d9f2f0bb378f2599"
CONTROLS_SHA = "7cd1dbbab22263b00d3c47fc7e45e7587faffc349e7e0c5d110b57a8f21dcced"
STUDY_SHA = "9928ef0e237f0765bed124bf92e17a17f63f28308ec1d48ef21d37d9e43d92b2"


def frame_checks(stack, frame):
    p, n, ok, valid = frame
    require(
        p.shape == n.shape == (SIDE, SIDE, 3)
        and p.dtype == n.dtype == np.float64
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.isfinite(n).all()
        and np.allclose(np.linalg.norm(n, axis=-1), 1, rtol=0, atol=1e-8),
        "Expected supported float64 XYZ and signed unit normals",
    )
    require(
        valid.shape == (SIDE, SIDE)
        and valid.dtype == bool
        and valid.any()
        and ok is not None
        and ok.shape == (SIDE - 1, SIDE - 1)
        and ok.dtype == bool,
        "Expected a nonempty vertex mask and a quad mask",
    )
    # Exterior quads can only remove additional boundary pixels.
    q = np.pad(ok, 1, constant_values=True)
    v = q[:-1, :-1] & q[:-1, 1:] & q[1:, :-1] & q[1:, 1:]
    require(
        not (valid & ~v).any() and np.array_equal(valid[1:-1, 1:-1], v[1:-1, 1:-1]),
        "Ray validity disagrees with incident cells",
    )
    require(
        stack.dtype == np.uint8
        and stack.shape == (21, SIDE, SIDE)
        and not stack[:, ~valid].any(),
        "Expected 21 uint8 planes with zero at every masked ray",
    )


def sidecar(report, stack, frame):
    p, n, ok, valid = frame
    method = report["method"]
    require(method in METHODS, "Expected a checked geometric method")
    volume = ng.PREVIOUS if method == "previous" else ng.TARGET
    mesh_key = {"previous": "previous", "unchanged": "previous", "axial": "axial"}.get(
        method, "smooth"
    )
    src = render.META["volumes"][volume]
    origin = report["origin_rc"]
    require(
        len(origin) == 2
        and all(
            type(x) is int and 0 <= x <= v - SIDE
            for x, v in zip(origin, ng.EXTENT, strict=True)
        )
        and report["volume"] == volume
        and report["valid"] == int(valid.sum())
        and np.array_equal(report["depth_um"], render.DEPTH_UM),
        "Field identity, validity or depth mismatch",
    )
    for d in render.DEPTH[[0, -1]]:
        endpoint = p + d * n
        require(
            (endpoint >= 0).all()
            and (endpoint < np.asarray(src["shape"])[::-1] - 1).all(),
            "Ray stencil outside CT",
        )
    box = render.box_limits([frame])
    require(
        report["chunks_zyx"] == box
        and all(a >= 0 for a in box[0])
        and (np.array(box[1]) * 64 < np.array(src["shape"])).all(),
        "Different scan footprint",
    )
    hashes = report["chunks"]
    coords = list(render.chunks(box))
    require(
        set(hashes) == {",".join(map(str, t)) for t in coords}
        and all(
            isinstance(h, str) and len(h) == 64 and set(h) <= set("0123456789abcdef")
            for h in hashes.values()
        ),
        "Missing or invalid source chunk hashes",
    )
    return {
        "sample": ng.SAMPLE,
        "segment": ng.SEGMENT,
        "volume": volume,
        "method": method,
        "control_grid": mesh_key,
        "source_fine_volume": ng.FINE,
        "source_pins_sha256": ng.SOURCES,
        "registration_sha256": ng.REGISTRATION,
        "volumes_sha256": render.VOLUME_HASH,
        "volume_metadata_sha256": src["sha256"],
        "volume_url": ct.BASE + src["path"] + "0/",
        "shape_zyx": src["shape"],
        "voxel_um": 8.64,
        "origin_rc": list(origin),
        "shape_rc": [SIDE, SIDE],
        "canvas_rc": list(ng.EXTENT),
        "control_rc": "(origin_rc + local_rc + 0.5) / 5",
        "step_rc": [0.2, 0.2],
        "halo_pixels": render.HALO,
        "depth_voxels": render.DEPTH.tolist(),
        "depth_um": render.DEPTH_UM.tolist(),
        "center_plane": 10,
        "plane10_offset_um": OFFSET,
        "ray": "level-zero XYZ + depth_voxels[k] * signed unit direction",
        "valid_pixels": int(valid.sum()),
        "certified_quads": int(ok.sum()),
        "all_zero_valid_rays": int((valid & ~stack.any(axis=0)).sum()),
        "xyz_sha256": digest(p.astype("<f8")),
        "direction_sha256": digest(n.astype("<f8")),
        "stack_sha256": digest(stack),
        "chunks_zyx": [list(k) for k in coords],
        "chunk_sha256_zyx": hashes,
        "input": report.get("input", {"source": "volume"}),
        "mask": "Keep rays with all four incident cells accepted, including the exterior ring. Valid intensities can be zero.",
        "invalid": "Zero CT and direction, XYZ (-1,-1,-1).",
        "components": "Float32 voxel XYZ and signed unit directions in CYX order. Stack is uint8 ZYX.",
        "warning": "Plane 10 is +1.2005 micrometers along the signed ray. Grid vertices store zero. Inspect sheet identity and masking before interpretation.",
    }


def export(out, report, stack, frame):
    """Write a new folder atomically after checking the TIFFs and the dense grid."""
    out = Path(out)
    destination(out)
    frame_checks(stack, frame)
    info = sidecar(report, stack, frame)
    p, n, ok, valid = frame
    xyz = np.where(valid[..., None], p, -1).astype("<f4")
    normal = np.where(valid[..., None], n, 0).astype("<f4")
    images = {
        "stack": (stack, "ZYX"),
        "plane10": (stack[10], "YX"),
        "xyz": (xyz.transpose(2, 0, 1), "CYX"),
        "normal": (normal.transpose(2, 0, 1), "CYX"),
        "valid": (valid.astype("u1"), "YX"),
        "quad_ok": (ok.astype("u1"), "YX"),
    }
    r, c = info["origin_rc"]
    uid = f"{ng.SEGMENT}-on-{info['volume']}-r{r}-c{c}-{info['method']}"
    inside = xyz[valid]
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        info["files"] = {
            k + ".tif": save(stage, k, a, axes) for k, (a, axes) in images.items()
        }
        folder = stage / (uid + ".tifxyz")
        save_grid(
            folder,
            xyz,
            {"type": "seg", "format": "tifxyz", "scale": [1.0, 1.0]},
            {"bbox": [inside.min(0).tolist(), inside.max(0).tolist()]},
        )
        info["dense_grid"] = folder.name
        info["dense_grid_files_sha256"] = {
            name: sha256((folder / name).read_bytes()).hexdigest() for name in FILES
        }
        (stage / "DATA.md").write_bytes((ng.HERE / "DATA.md").read_bytes())
        write_json(stage / "map.json", info)
        destination(out)
        stage.rename(out)
    return info


def name(origin):
    require(
        len(origin) == 2 and all(type(v) is int and v >= 0 for v in origin),
        "Use a registered nonnegative row and column",
    )
    r, c = origin
    return f"r{r}-c{c}"


def region(origin):
    """Closed control rectangle, preserving the comparison's global UV phase."""
    name(origin)
    lo = np.floor((np.asarray(origin) - render.HALO + 0.5) / 5).astype(int)
    hi = np.floor((np.asarray(origin) + SIDE + render.HALO - 0.5) / 5).astype(int) + 1
    require(
        (lo >= 0).all() and (hi < ng.SHAPE).all(),
        "Field halo lies outside original grid",
    )
    return tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi, strict=True))


def controls(path, rows, grids):
    """Save unique historical geometry strips. Recheck both transfers before writing."""
    reg = ng.checked(ROOT.parent / (ng.SAMPLE + ".json"), ng.REGISTRATION)
    entries = {}
    for item in rows:
        key = name(item["origin"])
        box = region(item["origin"])
        require(key not in entries, "Repeated field")
        entries[key] = grids["previous"][box].astype("<f4")
        subset = project(entries[key], reg)
        require(
            all(np.array_equal(value, grids[k][box]) for k, value in subset.items()),
            "Local controls cannot reproduce full-grid mapping",
        )
    require(entries, "Empty control set")
    with path.open("xb") as f:
        np.savez_compressed(f, **entries)


def project(previous, reg):
    shape = reg["target_shape_zyx"]
    return {
        "previous": previous,
        "axial": ng.move(previous, ng._axial(reg), shape),
        "smooth": ng.move(previous, ng.fit(reg), shape),
    }


def from_controls(block, origin, reg):
    """Reinsert the patch into its absolute lattice before centered interpolation."""
    region_rc = region(origin)
    shape = tuple(a.stop - a.start for a in region_rc)
    require(
        block.shape == (*shape, 3)
        and block.dtype == np.float32
        and ng.valid_mask(block).all(),
        "Invalid historical control patch",
    )
    grids = {}
    for key, value in project(block, reg).items():
        # Keep all global addresses. Outside cells must never supply a halo value.
        g = np.full((*ng.SHAPE, 3), -1, dtype="f4")
        g[region_rc] = value
        grids[key] = g
    return render.geometry(grids, origin)


def load_views(origin, base=ROOT):
    raw = (base / "controls.npz").read_bytes()
    require(
        sha256(raw).hexdigest() == CONTROLS_SHA, "Historical control archive changed"
    )
    reg = ng.checked(ROOT.parent / (ng.SAMPLE + ".json"), ng.REGISTRATION)
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        return from_controls(f[name(origin)], origin, reg)


def published_data(item, raw, views):
    """Check the complete nine-view archive before selecting any one stack."""
    require(sha256(raw).hexdigest() == item["sha256"], "Published field file changed")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        require(sorted(f.files) == ["ct", "valid"], "Unexpected NPZ keys")
        a, v = f["ct"], f["valid"]
    count = len(render.ORDER)
    require(
        a.shape == (count, 21, SIDE, SIDE)
        and a.dtype == np.uint8
        and v.shape == (count, SIDE, SIDE)
        and v.dtype == bool
        and digest(a) == item["ct"]
        and digest(v) == item["valid"],
        "Unexpected field array shape, type or hash",
    )
    native, raw_index = (render.ORDER.index(k) for k in ("native", "raw"))
    require(
        np.array_equal(a[native], a[raw_index] * v[native]),
        "Inconsistent native support",
    )
    for i, key in enumerate(render.ORDER):
        if key == "reference":
            require(v[i].all(), "Unexpected reference mask")
            continue
        require(
            np.array_equal(views[key][3], v[i]) and not a[i][:, ~v[i]].any(),
            "Field mask or missing values changed for " + key,
        )
    return a


def published(origin, method, base=ROOT):
    """Address a single released field offline. No source cache is required."""
    require(method in METHODS, "Choose a published geometric renderer")
    key = name(origin)
    study = ng.checked(base / "study.json", STUDY_SHA)
    require(study["order"] == list(render.ORDER), "Unexpected method order")
    rows = [r for r in study["fields"] if r["origin"] == list(origin)]
    require(
        len(rows) == 1 and rows[0]["file"] == "fields/" + key + ".npz",
        "Choose a registered field from --list",
    )
    item = rows[0]
    views = load_views(origin, base)
    raw = (base / item["file"]).read_bytes()
    arrays = published_data(item, raw, views)
    frame = views[method]
    index = render.ORDER.index(method)
    volume = ng.PREVIOUS if method == "previous" else ng.TARGET
    box = render.box_limits([frame])
    inputs = study["inputs"][volume]
    required = [",".join(map(str, c)) for c in render.chunks(box)]
    require(set(required) <= set(inputs), "Field volume ledger is incomplete")
    report = {
        "volume": volume,
        "method": method,
        "origin_rc": list(origin),
        "valid": int(frame[3].sum()),
        "chunks_zyx": box,
        "depth_um": render.DEPTH_UM.tolist(),
        "chunks": {k: inputs[k] for k in required},
        "input": {
            "source": "published",
            "field": item["file"],
            "field_sha256": item["sha256"],
            "index": index,
            "study_sha256": STUDY_SHA,
            "controls_sha256": CONTROLS_SHA,
        },
    }
    return report, arrays[index].copy(), frame


def example(binary=None):
    """Rebuild the designated guarded example and optionally read all native vertices."""
    from ray_villa import images, native, verify_export

    origin = list(EXAMPLE)
    report, stack, frame = published(origin, "guard")
    before = load_views(origin)["native"][3]
    restored = int((~before & frame[3]).sum())
    require(restored == 254 and frame[3].all(), "Different example support")
    with TemporaryDirectory() as tmp:
        dst = Path(tmp) / name(origin)
        info = export(dst, report, stack, frame)
        a = images(dst, info)
        xyz, err = verify_export(a, *frame, render.DEPTH)
        if binary:
            result = native(binary, dst / info["dense_grid"], xyz, frame[3])
            print("Villa", result, "max ray error in voxels", err)
        files = {
            f.relative_to(dst).as_posix(): f.read_bytes()
            for f in dst.rglob("*")
            if f.is_file()
        }
    manifest = {
        "sample": ng.SAMPLE,
        "segment": ng.SEGMENT,
        "volume": ng.TARGET,
        "origin_rc": origin,
        "method": "guard",
        "selection": "Post-hoc field chosen for many native tangent omissions.",
        "restored_pixels": restored,
        "source": "Vesuvius Challenge and contributing surface authors, https://scrollprize.org/data",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
        "changes": "Inverse calibration, smooth December transfer, locally checked directions and centered CT sampling.",
        "usage": "Use valid.tif, normal.tif and map.json with the stack. XYZ is at zero offset. Plane 10 is +1.2005 micrometers.",
        "field_sha256": info["input"]["field_sha256"],
        "files": {k: sha256(raw).hexdigest() for k, raw in files.items()},
    }
    files["manifest.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode()
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        for key, raw in sorted(files.items()):
            member = ZipInfo(key, (2026, 12, 25, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            member.compress_type = ZIP_DEFLATED
            archive.writestr(member, raw, compresslevel=6)
    return buf.getvalue()


def check_example(raw):
    """Pin the archive as well as every member. Never extract untrusted paths."""
    require(sha256(raw).hexdigest() == EXAMPLE_SHA, "Unexpected example archive")
    with ZipFile(BytesIO(raw)) as z:
        members = json.loads(z.read("manifest.json"))["files"]
        require(
            not z.comment
            and z.namelist() == sorted([*members, "manifest.json"])
            and all(
                not item.is_dir() and not item.comment and not item.extra
                for item in z.infolist()
            )
            and all(sha256(z.read(k)).hexdigest() == h for k, h in members.items()),
            "Invalid example manifest or members",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("row", type=int, nargs="?")
    parser.add_argument("column", type=int, nargs="?")
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--method", choices=METHODS, default="guard")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list", action="store_true", help="Show registered row/column addresses"
    )
    mode.add_argument(
        "--controls",
        type=Path,
        help="Rebuild historical control patches from the cached original meshes",
    )
    mode.add_argument(
        "--example",
        type=Path,
        help="Recreate the designated guarded field in a new ZIP",
    )
    mode.add_argument(
        "--verify-example",
        action="store_true",
        help="Verify and rebuild the released example ZIP offline",
    )
    a = parser.parse_args()
    try:
        if a.list or a.controls or a.example or a.verify_example:
            require(
                a.row is None and a.method == "guard",
                "Do not combine utility modes with a field or method",
            )
            if a.list:
                for row in ng.checked(ROOT / "study.json", STUDY_SHA)["fields"]:
                    print(*row["origin"])
            elif a.example or a.verify_example:
                data = example(os.environ.get("PITCH_VILLA_BINARY"))
                check_example(data)
                if a.example:
                    with a.example.open("xb") as f:
                        f.write(data)
                else:
                    require(
                        data == (ROOT / "example.zip").read_bytes(),
                        "Different example bytes",
                    )
                print("Verified example ZIP", EXAMPLE_SHA)
            else:
                rows = json.loads((ROOT / "plan.json").read_bytes())["fields"]
                controls(a.controls, rows, ng.grids())
            return
        require(a.out is not None, "Provide ROW COLUMN NEW_FOLDER or use --list")
        destination(a.out)
        info = export(a.out, *published([a.row, a.column], a.method))
        print(
            f"Wrote {info['valid_pixels']} valid rays to {a.out}. Keep valid.tif and normal.tif."
        )
    except (KeyError, ValueError, OSError, RuntimeError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
