# SPDX-License-Identifier: MIT
"""Inspect a saved PHerc0343P edit on native CT, then choose a December placement."""

import argparse
import base64
import io
import json
import sqlite3
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import field_return as field
import fieldmap_geometry as geo
import fieldmap_return as back
import fieldmap_view as viewer
import fine_projection as fine
import fine_return
import numpy as np
import paired_gap
from field_return import require
from local_source import digest

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "paired.html.in"
ROOT = HERE / "results" / "paired"
ROLES = ("fine", "historical", "december")
PLACEMENTS = ("axial", "profile")
CREDIT = (
    "Vesuvius Challenge contributors, PHerc0343P. CT and surface derivatives, "
    "CC BY-NC 4.0. Transfer and review software by OpenAI Codex agents."
)


def encoded(b):
    return base64.b64encode(b).decode("ascii")


def archive(data):
    """Stable member order, permissions and timestamps. Only named relative files."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, value in sorted(data.items()):
            p = Path(name)
            require(
                name
                and not p.is_absolute()
                and p.as_posix() == name
                and ".." not in p.parts
                and "\\" not in name
                and "\0" not in name,
                "Invalid archive name",
            )
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(
                entry, value, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6
            )
    b = out.getvalue()
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        require(
            z.namelist() == sorted(data)
            and all(z.read(name) == value for name, value in data.items()),
            "ZIP did not round-trip",
        )
    return b


def grid_bundle(frames, shape):
    """Write approved TIFXYZ and checks only. Reopen every exported grid."""
    report = frames["fine"][1]
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "return"
        fine_return._write(dest, frames)
        data = {}
        for role in ROLES:
            slot = report["frames"][role]
            file = dest / role / (slot["name"] + ".tifxyz")
            xyz, meta = field.read_grid(file, list(shape))
            require(
                xyz.tobytes() == frames[role][0].tobytes()
                and digest(xyz.tobytes()) == slot["xyz_sha256"]
                and meta["uuid"] == slot["uuid"]
                and meta["coordinates"]["volume_uuid"] == geo.VOLUME[role]
                and slot["volume"] == geo.VOLUME[role],
                "Unexpected exported grid",
            )
            for p in [
                dest / role / "return.json",
                *(file / x for x in field.COMPONENTS),
            ]:
                data[p.relative_to(dest).as_posix()] = field.blob(p)
    data["READ-ME.txt"] = (
        f"{CREDIT}\nhttps://scrollprize.org/data\nhttps://creativecommons.org/licenses/by-nc/4.0/\n"
        "Changes include resampling and transferring a local surface edit. No ink identification or expert assessment.\n"
        f"Placement on December volume: {report['placement']}. Use level zero of each matching FULL volume.\n"
        "Never import full coordinates into the local crop. Keep the original project. Alternative packages repeat the fine and historical grids.\n"
        + "".join(f"{role}  {geo.VOLUME[role]}\n" for role in ROLES)
    ).encode()
    return archive(data)


def surface_image(block, grid):
    """Use the published interior at zero offset and only complete interpolation stencils."""
    return viewer.raster(block, grid)[2]


def fine_section(block, spec, base):
    """Native fine sections, clipped to available CT without shift or padding."""
    center = np.rint(base[2, 2]).astype(int)[::-1]
    local = center - np.array(spec["origin_xyz"][::-1])
    dims = np.array(spec["shape_zyx"])
    require(
        block.shape == tuple(dims) and block.dtype == np.uint8, "Expected original CT"
    )
    r = np.minimum(107, np.minimum(local[1:], dims[1:] - 1 - local[1:]))
    require((r > 0).all() and 4 <= local[0] < dims[0] - 4, "Incomplete fine center")
    zs = local[0] + np.array([-4, 0, 4])
    lo = local[1:] - r
    hi = local[1:] + r + 1
    cuts = block[zs, lo[0] : hi[0], lo[1] : hi[1]]
    return cuts


def sections(before, arrays):
    """Derive full scan coordinates from independent geometry rather than CT labels."""
    out = {}
    for k in ROLES:
        raw = arrays[k]
        stride = 4 if k == "fine" else 1
        row = before["profile" if k == "december" else k]
        z, y, x = np.rint(row[2, 2]).astype(int)[::-1].tolist()
        require(
            raw.ndim == 3 and raw.shape[0] == 3 and raw.dtype == np.uint8,
            "Use three byte sections",
        )
        _, h, w = raw.shape
        require(
            (3 <= w <= 215 and 3 <= h <= 215 and h % 2 == w % 2 == 1)
            if k == "fine"
            else w == h == 55,
            "Incorrect native extent",
        )
        require(
            x >= w // 2
            and y >= h // 2
            and z >= stride
            and np.all(np.array([x + w // 2, y + h // 2, z + stride]) < geo.DIMS[k]),
            "Out-of-volume section",
        )
        out[k] = {
            "origin": [x - w // 2, y - h // 2],
            "z": [z - stride, z, z + stride],
            "shape": [h, w],
            "bytes": encoded(raw.tobytes()),
            "pitch": 2.215 if k == "fine" else 8.64,
            "volume": geo.VOLUME[k],
        }
    return out


def prepare(root, edit, expected, *, include_rim=False):
    """Check both complete placements and require a common unchanged input."""
    root, edit = fine.check_path(root), fine.check_path(edit)
    fine_return._paths(geo.ROOT, None, root, edit)
    g, spec, _, ref = back.read(root, geo.ROOT, expected)
    local, _, _ = fine_return.local_edit(spec, edit)
    rc = spec["center_rc"]
    region = geo.square(g.shape, rc, 2)
    before = {k: a[region].astype(float) for k, a in g.original.items()}
    after = {}
    records = {}
    packages = {}
    cycles = []
    for method in PLACEMENTS:
        frames = back.compute(
            root, edit, geo.ROOT, expected, method, include_rim=include_rim
        )
        report = frames["fine"][1]
        require(
            report["local_edit"]["edit_xyz_sha256"] == digest(local.tobytes()),
            "Revision changed during transfer",
        )
        for key in ("fine", "historical"):
            patch = frames[key][0][region].astype(float)
            if key in after:
                require(
                    np.array_equal(after[key], patch)
                    and records[PLACEMENTS[0]]["frames"][key]["xyz_sha256"]
                    == report["frames"][key]["xyz_sha256"],
                    "Shared frames diverged",
                )
            after[key] = patch
        after[method] = frames["december"][0][region].astype(float)
        packages[method] = grid_bundle(frames, g.shape)
        records[method] = report
        cycles.extend(
            report["checks"][k]
            for k in (
                "max_december_cycle_fine_voxels",
                "max_historical_cycle_fine_voxels",
            )
        )
    info = records["profile"]["local_edit"]
    name = f"{g.segment}-{rc[0]}-{rc[1]}-{info['edit_xyz_sha256'][:12]}"
    data = {
        "id": name,
        "segment": g.segment,
        "center": rc,
        "moved": info["changed"],
        "rim": info["boundary_moved"],
        "peak": info["max_motion_voxels"] * 2.215,
        "cycle": max(cycles),
        "gap": paired_gap.review(g.segment, rc),
        "base": {k: v.tolist() for k, v in before.items()},
        "edit": {k: v.tolist() for k, v in after.items()},
        "zip": {k: encoded(b) for k, b in packages.items()},
        "sha": {k: digest(b) for k, b in packages.items()},
        "pulse": None,
        "field": expected,
    }
    return spec, ref, local, before, data, records


def cubes(block, grid):
    """Return a 13-voxel-wide cube around each rounded, crop-local fine control."""
    require(
        block.ndim == 3
        and block.dtype == np.uint8
        and grid.shape == (5, 5, 3)
        and np.isfinite(grid).all(),
        "Invalid neighborhood input",
    )
    points = np.rint(grid.astype(float)).reshape(25, 3)[:, ::-1]
    require(
        (points >= 6).all() and (points + 6 < np.array(block.shape)).all(),
        "Incomplete fine neighborhood",
    )
    return np.stack(
        [
            block[z - 6 : z + 7, y - 6 : y + 7, x - 6 : x + 7]
            for z, y, x in points.astype(int)
        ]
    )


def support(sets):
    """Min and max only. Texture does not prove that the grid sits on papyrus."""
    require(
        len(sets) == 2
        and all(a.shape == (25, 13, 13, 13) and a.dtype == np.uint8 for a in sets),
        "Expected 25 fine cubes per revision",
    )
    return [[[int(b.min()), int(b.max())] for b in a] for a in sets]


def finish(prepared, arrays, images, neighborhoods):
    _, _, _, before, data, _ = prepared
    require(
        len(images) == 2
        and all(im.shape == (312, 312) and im.dtype == np.uint8 for im in images),
        "Incorrect raster pair",
    )
    return dict(
        data,
        planes=sections(before, arrays),
        support=support(neighborhoods),
        surface=[encoded(a.tobytes()) for a in images],
    )


def page(cases):
    require(
        cases and len({s["id"] for s in cases}) == len(cases),
        "Expected distinct revisions",
    )
    content = json.dumps(cases, sort_keys=True, separators=(",", ":"), allow_nan=False)
    template = TEMPLATE.read_text(encoding="utf8")
    require(
        template.count("__TRIALS__") == 1 and not any(k in content for k in "<>&"),
        "Unexpected review data",
    )
    return template.replace("__TRIALS__", content).encode()


def verify_sections(coarse, planes):
    for k in ["historical", "december"]:
        record = coarse["planes"][k]
        m = planes[k]
        require(
            list(record["z"]) == m["z"]
            and list(record["origin_zyx"])[1:] == m["origin"][::-1],
            "Coarse CT origin mismatch",
        )


def review(
    root,
    edit,
    expected,
    output,
    *,
    cache=None,
    include_rim=False,
    fetch=False,
    max_mib=None,
):
    root, edit, output = map(Path, (root, edit, output))
    fine_return._paths(geo.ROOT, output, root, edit)
    if cache is not None:
        fine_return._paths(cache, output, root, edit)
    require(
        not fetch or (cache is not None and type(max_mib) is int and 0 < max_mib <= 32),
        "Give an explicit cache and positive MiB limit for fetching",
    )
    require(fetch or max_mib is None, "A budget requires --fetch")
    prepared = prepare(root, edit, expected, include_rim=include_rim)
    spec, ref, local, before, data, records = prepared
    fine.check_path(root / "ct.zarr")
    block = field.volume(root, spec)
    images = [surface_image(block, g) for g in (ref, local)]
    fresh = fine_section(block, spec, before["fine"])
    if cache is None:
        from paired_samples import saved_sections

        arrays, receipt = saved_sections(expected)
        require(np.array_equal(fresh, arrays["fine"]), "Archived fine sections differ")
    else:
        import paired_ct

        arrays, receipt = paired_ct.read(
            spec["segment"],
            spec["center_rc"],
            cache,
            fetch=fetch,
            max_mib=max_mib if fetch else 32,
        )
        arrays["fine"] = fresh
    case = finish(prepared, arrays, images, [cubes(block, g) for g in (ref, local)])
    verify_sections(receipt, case["planes"])
    body = page([case])
    check = {
        "field_sha256": expected,
        "edit_sha256": records["profile"]["local_edit"]["edit_xyz_sha256"],
        "placements": {
            k: {role: slot["xyz_sha256"] for role, slot in r["frames"].items()}
            for k, r in records.items()
        },
        "zip_sha256": data["sha"],
        "page_sha256": digest(body),
        "max_cycle_fine_voxels": data["cycle"],
        "changed": data["moved"],
        "gap": data["gap"],
        "fine_min_max": case["support"],
        "sections": {k: digest(a.tobytes()) for k, a in arrays.items()},
        "credit": CREDIT,
    }
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "paired"
        stage.mkdir()
        (stage / "review.html").write_bytes(body)
        for k, raw in case["zip"].items():
            b = base64.b64decode(raw, validate=True)
            require(digest(b) == check["zip_sha256"][k], "Changed ZIP")
            (stage / f"{k}.zip").write_bytes(b)
        field.store_doc(stage / "checks.json", check)
        field.store_doc(stage / "source.json", receipt)
        require(
            field.read_doc(stage / "checks.json") == check
            and field.read_doc(stage / "source.json") == receipt,
            "Receipt changed",
        )
        fine.publish(stage, output)
    return check


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("field", type=Path, help="Untouched original field")
    cli.add_argument(
        "edit", type=Path, help="Closed edited store or untrimmed 5 × 5 TIFXYZ"
    )
    cli.add_argument(
        "--expected", required=True, help="SHA-256 of the original field.json"
    )
    cli.add_argument(
        "--output", type=Path, required=True, help="New folder outside all inputs"
    )
    cli.add_argument(
        "--cache", type=Path, help="Paired coarse inputs. Omit for a bundled address"
    )
    cli.add_argument(
        "--include-rim",
        action="store_true",
        help="Accept a checked movement of boundary controls",
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Allow missing coarse payloads to be downloaded",
    )
    cli.add_argument("--max-mib", type=int, help="Missing object payload cap in MiB")
    a = cli.parse_args()
    try:
        check = review(
            a.field,
            a.edit,
            a.expected,
            a.output,
            cache=a.cache,
            include_rim=a.include_rim,
            fetch=a.fetch,
            max_mib=a.max_mib,
        )
        print(json.dumps(check, indent=2, allow_nan=False))
        print("Open", a.output / "review.html")
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        IndexError,
        sqlite3.Error,
        zipfile.BadZipFile,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
