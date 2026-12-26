# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "tifffile==2026.12.12", "imagecodecs==2026.11.11"]
# ///
# SPDX-License-Identifier: MIT
"""Unwrap a local TIFXYZ patch into signed CT layers, with explicit support masks.

Use trusted local exports in a common voxel coordinate frame. This is an
independent regular parameter-grid sampler, not VC3D pixel registration.
See DEPTH_CHECK.md for supported inputs, tests, limits and credits.
"""

import argparse
import hashlib
import itertools
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import tifffile as tif

MIB = 2**20
MAX_CONTROLS = 16_777_216
MAX_POSITIONS = 2_097_152
MAX_SAMPLES = 16_777_216
MAX_CT = 256 * MIB
COLORS = np.array(
    [[221, 227, 235], [112, 85, 142], [22, 112, 100], [217, 78, 43]], dtype=np.uint8
)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def regular(path, limit):
    need(
        not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
        "Expected a local regular file within the documented size limit",
    )
    return path


def metadata(path):
    def unique(pairs):
        need(len(dict(pairs)) == len(pairs), "Duplicate metadata key")
        return dict(pairs)

    data = json.loads(regular(path, MIB).read_bytes(), object_pairs_hook=unique)
    need(type(data) is dict, "Expected a JSON object")
    return data


def plane(path, mask=False):
    with tif.TiffFile(regular(path, 128 * MIB)) as src:
        page = src.pages[0]
        need(
            len(src.pages) == 1
            and len(page.shape) == 2
            and page.samplesperpixel == 1
            and page.photometric == 1
            and page.tags.valueof("Orientation", 1) == 1,
            "Expected one top-left grayscale TIFF plane",
        )
        need(
            math.prod(page.shape) <= (4 * MAX_CONTROLS if mask else MAX_CONTROLS),
            "TIFF plane too large",
        )
        need(
            page.dtype.kind in ("bui" if mask else "f")
            and (page.dtype.itemsize <= 2 if mask else page.dtype.itemsize == 4),
            "Expected float32 XYZ or integer mask",
        )
        return page.asarray(maxworkers=1)


def read_grid(folder):
    """Read raw positions in XYZ voxels. Spacing metadata never rescales XYZ."""
    folder = Path(folder)
    need(
        folder.is_dir() and not folder.is_symlink(),
        "Expected an exported TIFXYZ folder",
    )
    meta = metadata(folder / "meta.json")
    need(meta.get("format") == "tifxyz", "Expected format tifxyz")
    coord = meta.get("coordinates", {})
    need(
        isinstance(coord, dict)
        and type(coord.get("scale_factor", 1)) in (float, int)
        and coord.get("scale_factor", 1) == 1,
        "Export at native coordinate scale first",
    )
    planes = [plane(folder / (a + ".tif")) for a in "xyz"]
    h, w = planes[0].shape
    need(
        min(h, w) >= 2 and all(v.shape == (h, w) for v in planes),
        "Mismatched or too small XYZ arrays",
    )
    xyz = np.stack(planes, axis=-1)
    del planes
    ok = (np.isfinite(xyz) & (xyz >= 0)).all(axis=2)
    path = folder / "mask.tif"
    if path.exists() or path.is_symlink():
        mask = plane(path, True)
        mh, mw = mask.shape
        need(
            mh % h == mw % w == 0 and min(mh, mw) > 0,
            "Mask size must be integer multiples of the XYZ grid",
        )
        ok &= (mask != 0).reshape(h, mh // h, w, mw // w).all(axis=(1, 3))
    need(not np.any(xyz[ok] > 1e8), "Unreasonable voxel coordinate")
    xyz[~ok] = np.nan
    return xyz


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.full_like(v, np.nan), where=length > 1e-12)


def tangent(g, axis):
    p = np.swapaxes(g, axis, 0)
    before = np.full_like(p, np.nan)
    after = np.full_like(p, np.nan)
    before[1:] = p[:-1]
    after[:-1] = p[1:]
    # A missing neighbor contributes the center for a one-sided difference.
    v = np.where(np.isfinite(after), after, p) - np.where(
        np.isfinite(before), before, p
    )
    return np.swapaxes(v, axis, 0)


def interpolate(grid, step):
    if step == 1:
        return grid
    # Separate the two axes. At knots, a zero-weight neighbor is irrelevant.
    for axis in (1, 0):
        a = grid.swapaxes(0, axis)
        res = np.empty(((len(a) - 1) * step + 1, *a.shape[1:]), dtype=np.float64)
        res[::step] = a
        for i in range(1, step):
            res[i::step] = ((step - i) * a[:-1] + i * a[1:]) / step
        grid = res.swapaxes(0, axis)
    return grid


def sample_grid(xyz, subdivide=1, window=None):
    """Return position and unit normal at each selected grid location."""
    h, w = xyz.shape[:2]
    y, x, rows, cols = (0, 0, h, w) if window is None else window
    need(
        0 <= y
        and 0 <= x
        and rows >= 2
        and cols >= 2
        and y + rows <= h
        and x + cols <= w,
        "Window must fit the surface and include at least 2 by 2 controls",
    )
    need(1 <= subdivide <= 128, "Subdivide must be 1 to 128")
    size = ((rows - 1) * subdivide + 1) * ((cols - 1) * subdivide + 1)
    need(
        size <= MAX_POSITIONS,
        "Grid too large. Choose a smaller --window or --subdivide",
    )
    # Keep a one-control halo. Cutting out the window first changes edge normals.
    y0, x0 = max(0, y - 1), max(0, x - 1)
    g = xyz[y0 : y + rows + 1, x0 : x + cols + 1].astype(np.float64)
    n = unit(np.cross(tangent(g, 1), tangent(g, 0)))
    n[~np.isfinite(g).all(-1)] = np.nan
    key = np.s_[y - y0 : y - y0 + rows, x - x0 : x - x0 + cols]
    return interpolate(g[key], subdivide), unit(interpolate(n[key], subdivide))


def triple(v, low):
    need(
        isinstance(v, (list, tuple))
        and len(v) == 3
        and all(type(i) is int and low <= i <= 100_000_000 for i in v),
        "Expected three bounded integer voxel coordinates or dimensions",
    )
    return list(v)


def zarr_info(path):
    spec = metadata(path)
    need(spec.get("zarr_format") == 2, "Expected a Zarr v2 .zarray")
    shape = triple(spec.get("shape"), 2)
    chunk = triple(spec.get("chunks"), 1)
    return spec, shape, chunk


def plan_shape(path):
    spec = metadata(path)
    if spec.get("zarr_format") == 2:
        return zarr_info(path)[1]
    need(
        spec.get("zarr_format") == 3 and spec.get("node_type") == "array",
        "Use an array header, not a group",
    )
    names = spec.get("dimension_names")
    need(names in (None, ["z", "y", "x"], ["Z", "Y", "X"]), "Expected level-zero ZYX")
    return triple(spec.get("shape"), 2)


def raw_zarr(folder):
    spec, shape, chunk = zarr_info(folder / ".zarray")
    need(
        spec.get("dtype") in ("|u1", "<u2", ">u2")
        and spec.get("order") == "C"
        and "compressor" in spec
        and spec["compressor"] is None
        and spec.get("filters") in (None, []),
        "For rendering, use raw C-order v2 Zarr or export a local uint8/16 TIFF or NPY crop",
    )
    dtype = np.dtype(spec["dtype"])
    count = [(n + c - 1) // c for n, c in zip(shape, chunk)]
    length = math.prod(chunk) * dtype.itemsize
    need(
        length <= 64 * MIB
        and math.prod(count) <= 32768
        and math.prod(count) * length <= MAX_CT,
        "Export a smaller local Zarr crop",
    )
    sep = spec.get("dimension_separator", ".")
    need(sep in (".", "/"), "Unsupported Zarr separator")
    result = np.empty(shape, dtype=dtype)
    for index in itertools.product(*(range(i) for i in count)):
        path = folder / sep.join(map(str, index))
        if sep == "/":
            need(
                not path.parent.is_symlink() and not path.parent.parent.is_symlink(),
                "Unexpected chunk directory symlink",
            )
        raw = regular(path, length).read_bytes()
        need(
            len(raw) == length, "Expected a complete raw chunk, including edge padding"
        )
        block = np.frombuffer(raw, dtype=dtype).reshape(chunk)
        dst = result[tuple(slice(i * c, (i + 1) * c) for i, c in zip(index, chunk))]
        dst[:] = block[tuple(slice(k) for k in dst.shape)]
    return result


def check_ct(shape, dtype):
    need(
        len(shape) == 3
        and min(shape) >= 2
        and dtype.kind == "u"
        and dtype.itemsize in (1, 2)
        and math.prod(shape) * dtype.itemsize <= MAX_CT,
        "Expected a ZYX uint8 or uint16 crop up to 256 MiB",
    )


def read_ct(path):
    path = Path(path)
    need(not path.is_symlink(), "Use the CT path directly")
    if path.is_dir():
        return raw_zarr(path)
    regular(path, MAX_CT + 16 * MIB)
    if path.suffix.lower() == ".npy":
        ct = np.load(path, mmap_mode="r", allow_pickle=False)
        need(isinstance(ct, np.memmap), "Expected one numeric NPY array")
        check_ct(ct.shape, ct.dtype)
        return ct
    with tif.TiffFile(path) as src:
        page = src.pages[0]
        shape = (len(src.pages), *page.shape)
        check_ct(shape, page.dtype)
        need(
            all(
                p.shape == page.shape
                and p.dtype == page.dtype
                and p.photometric == 1
                and p.samplesperpixel == 1
                and p.tags.valueof("Orientation", 1) == 1
                for p in src.pages
            ),
            "Use a top-left grayscale CT stack in ascending Z order",
        )
        return np.stack([p.asarray(maxworkers=1) for p in src.pages])


def stencil(p, n, depth, origin, shape):
    xyz = p + depth * n
    f = np.floor(xyz)
    inside = ((xyz >= origin) & (xyz <= origin + shape - 1)).all(-1)
    return xyz, f, inside


def sample_ct(ct, points):
    """At an exact last center the outward corner has zero weight. XYZ coordinates meet ZYX storage here."""
    xyz = points[:, ::-1]
    low = np.floor(xyz).astype(np.int64)
    fraction = xyz - low
    values = np.zeros(len(low))
    for corner in itertools.product(range(2), repeat=3):
        weight = np.prod(np.where(corner, fraction, 1 - fraction), axis=1)
        values += (
            weight * ct[tuple(np.minimum(low + corner, np.asarray(ct.shape) - 1).T)]
        )
    return values.astype(np.float32)


def rgb_png(rgb):
    """Encode a plain RGB map. Never embed project metadata."""

    def block(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    h, w = rgb.shape[:2]
    lines = b"".join(b"\x00" + row.tobytes() for row in rgb)
    return (
        b"\x89PNG\r\n\x1a\n"
        + block(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + block(b"IDAT", zlib.compress(lines, 9))
        + block(b"IEND", b"")
    )


def write_stack(path, data):
    tif.imwrite(
        path,
        data,
        photometric="minisblack",
        metadata={"axes": "ZYX"},
        software=False,
        datetime=False,
    )


def run(
    surface,
    output,
    *,
    offsets=(-6, 0, 6),
    subdivide=1,
    window=None,
    ct=None,
    shape_zyx=None,
    origin_xyz=(0, 0, 0),
    zarray=None,
    _example=False,
):
    """Plan a crop or unwrap local CT. Output must be a new directory."""
    surface = Path(surface)
    output = Path(output)
    need(
        not output.is_symlink() and not output.exists() and output.parent.is_dir(),
        "Use a new output directory with an existing parent",
    )
    need(
        sum(i is not None for i in [ct, shape_zyx, zarray]) == 1,
        "Specify one CT source or shape",
    )
    need(
        type(subdivide) is int and 1 <= subdivide <= 128,
        "Subdivide must be an integer from 1 to 128",
    )
    need(
        1 <= len(offsets) <= 129
        and all(math.isfinite(x) and abs(x) <= 10000 for x in offsets),
        "Use 1 to 129 finite offsets within ±10000 voxels",
    )
    offsets = list(map(float, offsets))
    need(len(set(offsets)) == len(offsets), "Duplicate offsets")
    origin = np.array(triple(origin_xyz, -100_000_000))
    volume = None
    if ct is not None:
        volume = read_ct(ct)
        shape_zyx = volume.shape
    if zarray is not None:
        shape_zyx = plan_shape(Path(zarray))
    shape = np.array(triple(shape_zyx, 2)[::-1])
    xyz = read_grid(surface)
    grid_shape = list(xyz.shape[:2])
    if window is None:
        window = [0, 0, *grid_shape]
    need(
        len(window) == 4 and all(type(v) is int for v in window),
        "Window needs four integers",
    )
    p, n = sample_grid(xyz, subdivide, window)
    del xyz
    h, w = p.shape[:2]
    need(
        h * w * len(offsets) <= MAX_SAMPLES,
        "Too many samples. Reduce the window, subdivisions or number of depths",
    )
    present = np.isfinite(p).all(-1)
    valid = present & np.isfinite(n).all(-1)
    checked = int(valid.sum())
    need(checked > 0, "No usable normals in selected grid")
    state = np.empty((len(offsets), h, w), np.uint8)
    stack = None if volume is None else np.full(state.shape, np.nan, np.float32)
    layers = []
    low = np.full(3, np.inf)
    high = -low
    for k, depth in enumerate(offsets):
        where, f, inside = stencil(p, n, depth, origin, shape)
        low = np.minimum(low, f[valid].min(0))
        high = np.maximum(high, np.ceil(where[valid].max(0)) + 1)
        outside = valid & ~inside
        state[k] = np.select([~present, ~valid, outside], [0, 1, 3], default=2)
        count = int(outside.sum())
        rc = [int(i) for i in divmod(int(outside.argmax()), w)] if count else None
        layers.append(
            {"offset": depth, "checked": checked, "outside": count, "first_rc": rc}
        )
        if volume is not None:
            # Limit temporary allocations on wide grids.
            indices = np.flatnonzero(inside.ravel())
            for start in range(0, len(indices), 65536):
                ids = indices[start : start + 65536]
                stack[k].flat[ids] = sample_ct(
                    volume, where.reshape(-1, 3)[ids] - origin
                )
    low = low.astype(np.int64)
    high = high.astype(np.int64)
    overview = state.max(0)
    vertices = {
        "total": h * w,
        "missing": int((~present).sum()),
        "no_normal": int((present & ~valid).sum()),
        "checked": checked,
        "outside_any": int((overview == 3).sum()),
    }
    report = {
        "grid_yx": [h, w],
        "controls_yx": grid_shape,
        "window_rc_hw": list(window),
        "shape_zyx": shape[::-1].tolist(),
        "origin_xyz": origin.tolist(),
        "vertices": vertices,
        "layers": layers,
        "subdivide": subdivide,
        "required_box_xyz": [low.tolist(), high.tolist()],
        "grow_low_xyz": np.maximum(0, origin - low).tolist(),
        "grow_high_xyz": np.maximum(0, high - (origin + shape)).tolist(),
        "padding": 0,
        "units": "voxels",
        "rendered": volume is not None,
        "status_codes": {"missing": 0, "no_normal": 1, "inside": 2, "outside": 3},
    }
    image = rgb_png(COLORS[overview])
    preview = None
    if stack is not None and np.isfinite(stack).any():
        # Prefer the affected layer. Keep the final depth across both demo passes.
        k = max(
            (i for i in range(len(layers)) if np.isfinite(stack[i]).any()),
            key=lambda i: (layers[i]["outside"], i),
        )
        ok = state[k] == 2
        values = stack[k][ok].astype(np.float64)
        a, b = np.percentile(values, [1, 99])
        if b <= a:
            a, b = values.min(), values.max()
        if b <= a:
            a, b = a - 0.5, b + 0.5
        if _example:
            a, b = 67.0, 148.0
            report["example"] = "PHerc0343P"
        palette = COLORS[state[k]]
        palette[ok] = np.rint(np.clip((values - a) / (b - a), 0, 1) * 255).astype(
            np.uint8
        )[:, None]
        preview = rgb_png(palette)
        report["preview"] = {
            "offset": offsets[k],
            "index": k,
            "low": float(a),
            "high": float(b),
        }
    page = html_report(report, image, preview)
    # Never add output to a source directory, even by an alias.
    dest = output.resolve()
    for base in (surface, ct, zarray):
        if base is None:
            continue
        src = Path(base).resolve()
        if (
            src.is_file()
            and zarray is not None
            and base == zarray
            and src.name in (".zarray", "zarr.json")
        ):
            src = src.parent
        need(src not in dest.parents, "Write outside the source folders")
    output.mkdir()
    (output / "grid.png").write_bytes(image)
    if preview is not None:
        (output / "preview.png").write_bytes(preview)
    write_stack(output / "status.tif", state)
    if stack is not None:
        write_stack(output / "depth.tif", stack)
        write_stack(output / "valid.tif", (state == 2).astype(np.uint8))
    (output / "report.html").write_text(page, encoding="utf-8")
    names = ["report.html", "grid.png", "status.tif"]
    if stack is not None:
        names.extend(["depth.tif", "valid.tif"])
    if preview is not None:
        names.append("preview.png")
    report["sha256"] = {
        k: hashlib.sha256((output / k).read_bytes()).hexdigest() for k in names
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def demo(archive, output):
    """Replay a known edit twice, reading only data from the pinned sample ZIP."""
    import tempfile
    import zipfile

    pin = "731d5d52b2db3f5094cab7386b7f7dafadd578d337ce55834337c83761b47ef9"
    full_pin = "dc77083675b5e7f7ec1da88425366d6d17f060e3ebe391c3365b4facd311bf6b"
    archive = regular(Path(archive), 20 * MIB)
    data = archive.read_bytes()
    need(
        hashlib.sha256(data).hexdigest() == pin,
        "Use the unchanged v2.29.0 PHerc0343P-rescue.zip",
    )
    import io

    output = Path(output)
    need(
        not output.exists() and not output.is_symlink() and output.parent.is_dir(),
        "Choose a new output directory",
    )
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(io.BytesIO(data)) as kit:
        base = Path(tmp)
        surface = base / "directed.tifxyz"
        crop = base / "ct.zarr"
        surface.mkdir()
        crop.mkdir()
        for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
            (surface / name).write_bytes(kit.read("directed.tifxyz/" + name))
        for name in [".zarray"] + [
            ".".join(map(str, key))
            for key in itertools.product(range(6), range(2), range(6))
        ]:
            (crop / name).write_bytes(kit.read("project/ct.zarr/" + name))
        small = read_ct(crop)
        sides = [
            np.frombuffer(kit.read(f"context/{label}.u8"), np.uint8).reshape(
                384, -1, 384
            )
            for label in ("lo", "hi")
        ]
        whole = np.concatenate([sides[0], small, sides[1]], axis=1)
        need(
            hashlib.sha256(whole.tobytes()).hexdigest() == full_pin,
            "Unexpected source CT",
        )
        read_grid(surface)
        output.mkdir()
        # Freeze the grid. The second pass changes only the CT extent and origin.
        args = {"offsets": [-23.4, 0, 23.4], "subdivide": 78, "_example": True}
        first = run(surface, output / "tight", ct=crop, **args)
        need(
            first["grow_low_xyz"] == [0, 3, 0] and first["grow_high_xyz"] == [0, 0, 0],
            "Unexpected geometry",
        )
        wide = base / "wide.npy"
        np.save(wide, whole[:, 15:114, :], allow_pickle=False)
        second = run(surface, output / "wider", ct=wide, origin_xyz=[0, -3, 0], **args)
        before, after = [
            tif.imread(output / key / "depth.tif") for key in ("tight", "wider")
        ]
        valid = np.isfinite(before)
        need(
            int((~valid).sum()) == 574
            and np.isfinite(after).all()
            and np.array_equal(after[valid], before[valid]),
            "Unexpected CT agreement",
        )
        summary = {
            "source_archive_sha256": pin,
            "wider_ct_origin_xyz": [0, -3, 0],
            "wider_ct_shape_zyx": [384, 99, 384],
            "unchanged": int(valid.sum()),
            "recovered": int((~valid).sum()),
            "outside_after": second["vertices"]["outside_any"],
        }
        (output / "comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary


def html_report(report: dict, grid_png: bytes, preview_png: bytes | None = None) -> str:
    """Make a self-contained local report using only the numerical summary and map."""
    from base64 import b64encode

    def xyz(a):
        return ", ".join(str(int(v)) for v in a)

    def count(n):
        return f"{int(n):,}"

    def offset(x):
        v = float(x)
        return "0" if not v else f"{v:+.0f}" if v.is_integer() else f"{v:+}"

    v = report["vertices"]
    layers = report["layers"]
    n, outside = int(v["checked"]), int(v["outside_any"])
    skipped = int(v["missing"]) + int(v["no_normal"])
    rows, cols = map(int, report["grid_yx"])
    steps = int(report.get("subdivide", 1))
    mode = (
        "Stored control positions only."
        if steps == 1
        else f"Each interval between stored controls has {steps} bilinear subdivisions."
    )
    mode += " " + ("Positions include the outer endpoints. " if steps > 1 else "")
    if skipped:
        mode += f"{count(skipped)} {'position' if skipped == 1 else 'positions'} could not be checked."
    kind = "control" if steps == 1 else "grid"
    noun = "position" if n == 1 else "positions"
    if outside:
        title = f"{count(outside)} of {count(n)} checked {kind} {noun} {'needs' if outside == 1 else 'need'} more CT"
        if n == 1:
            title = "The checked position needs more CT"
        worst = max(layers, key=lambda item: item["outside"])
        r, c = map(int, worst["first_rc"])
        detail = (
            f"Most affected offset <b>{offset(worst['offset'])} voxels</b>. "
            f"{count(worst['outside'])} outside, starting at row {r}, column {c}."
        )
    else:
        title = (
            f"All {count(n)} checked {kind} positions fit"
            if n > 1
            else f"The checked {kind} position fits"
        )
        detail = "Every tested offset at those positions has the required interpolation neighbors."
    lo = list(map(int, report["origin_xyz"]))
    size = list(map(int, report["shape_zyx"][::-1]))
    low = list(map(int, report["grow_low_xyz"]))
    high = list(map(int, report["grow_high_xyz"]))
    need_lo, need_hi = report["required_box_xyz"]
    start = [lo[i] - low[i] for i in range(3)]
    shape = [size[i] + low[i] + high[i] for i in range(3)]
    growth = [
        f"{'low' if side == 0 else 'high'} {axis} by {d} {'voxel' if d == 1 else 'voxels'}"
        for i, axis in enumerate("XYZ")
        for side, d in enumerate((low[i], high[i]))
        if d
    ]
    if growth:
        action = "Extend " + ", ".join(growth) + "."
        advice = (
            "If those source voxels exist, enlarge the crop and keep the surface fixed in the scan. "
            "If needed, try fewer offsets and recheck."
        )
    else:
        action = "Keep the current crop."
        advice = "Recheck after changing the surface, sampling grid or offsets."
    box_rows = "".join(
        f"<tr><th scope='row'>{axis}</th><td>[{lo[i]}, {lo[i] + size[i]})</td>"
        f"<td>[{int(need_lo[i])}, {int(need_hi[i])})</td><td>{low[i]}</td><td>{high[i]}</td></tr>"
        for i, axis in enumerate("XYZ")
    )
    table = []
    for layer in layers:
        flagged = int(layer["outside"])
        first = xyz(layer["first_rc"]) if flagged else "—"
        style = ' class="flag"' if flagged else ""
        table.append(
            f"<tr{style}><th scope='row'>{offset(layer['offset'])}</th>"
            f"<td>{count(layer['checked'])}</td><td><b>{count(flagged)}</b></td><td>{first}</td></tr>"
        )
    legend = "".join(
        f'<li><i style="background:{color}"></i>{label}<b>{count(num)}</b></li>'
        for color, label, num in (
            ("#D94E2B", "Outside at any offset", outside),
            ("#167064", "Inside at every offset", n - outside),
            ("#DDE3EB", "Missing", v["missing"]),
            ("#70558E", "No normal", v["no_normal"]),
        )
    )
    w, h = (int.from_bytes(grid_png[k : k + 4], "big") for k in (16, 20))
    image = b64encode(grid_png).decode("ascii")
    zoom = (
        '<input id="zoom" type="checkbox"><label for="zoom">Show saved map size</label>'
        if max(w, h) > 260
        else ""
    )
    note = (
        "The map groups positions. Orange takes priority."
        if w < cols or h < rows
        else "Each map pixel represents one grid position."
    )
    files = (
        "<b>Rendered files</b> &nbsp; <code>depth.tif</code> is a float32 stack with NaN at unsupported samples. "
        "<code>valid.tif</code> is the matching mask."
        if report.get("rendered", False)
        else "<b>Geometry only</b> &nbsp; Supply <code>--ct</code> to render from a matching local volume."
    )
    photo = ""
    if report.get("rendered") and preview_png and report.get("preview"):
        preview = report["preview"]
        idx = int(preview["index"])
        label = offset(preview["offset"])
        a, b = (float(preview[k]) for k in ("low", "high"))
        contrast = f"{a:g} to {b:g}" if f"{a:g}" != f"{b:g}" else f"{a} to {b}"
        pixels = b64encode(preview_png).decode("ascii")
        true_size = (
            '<input id="native" type="checkbox"><label for="native">Show one pixel per position</label>'
            if max(rows, cols) > 260
            else ""
        )
        photo = f"""<figure>
<div class="bar"><h2>CT preview</h2><span>{label} voxels</span></div>
{true_size}<div id="photo" tabindex="0"><img src="data:image/png;base64,{pixels}" alt="Rectified CT at offset {label} voxels."></div>
<figcaption>Layer {idx + 1} of {len(layers)}. Gray shows valid samples. Orange marks positions outside the crop on this layer. Other colors follow the map.</figcaption>
<p class="note">The display stretches gray from {contrast}. The TIFF retains the original CT units.</p></figure>"""
    css = """
:root{color-scheme:light;--ink:#132f33;--soft:#415c61;--green:#086356;--line:#cbd8d4;--hot:#a13619}
*{box-sizing:border-box}
body{margin:0;background:#f8f8f3;color:var(--ink);font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1060px;margin:auto;padding:24px}
header,.bar,li{display:flex;align-items:center;justify-content:space-between;gap:8px}
header{padding-bottom:14px;border-bottom:1px solid var(--line);color:var(--green);font-size:14px;font-weight:650}
a{color:var(--green);text-underline-offset:3px}
h1,h2,h3,p,ul,figure{margin:0}
h1{font:500 clamp(32px,4vw,44px)/1.12 Georgia,serif;letter-spacing:-.032em;margin:24px 0 10px}
h2{font-size:20px;line-height:1.24}
h3{font-size:18px;line-height:1.35}
p{margin-top:8px;color:var(--soft)}
.call{padding:15px 19px;background:#e2f0e9;border-left:5px solid var(--green);border-radius:4px 10px 10px 4px;margin:18px 0}
.call p{color:var(--ink);margin-top:4px}
.call.warn{background:#fcebdc;border-color:#d94e2b}
.warn h3,.flag b{color:var(--hot)}
.cols{display:grid;grid-template-columns:minmax(290px,2fr) minmax(0,3fr);gap:18px;align-items:start}
.pair,.pair+.cols{grid-template-columns:repeat(2,minmax(0,1fr))}.pair{margin-bottom:16px}.pair+.cols #offsets{margin:0}
.box,figure{padding:19px;background:#fff;border:1px solid var(--line);border-radius:11px;min-width:0}
.bar span{color:var(--green);font-size:14px;font-weight:600;text-align:right}
#map,#photo{margin:14px 0 9px;max-height:340px;overflow:auto;line-height:0;background:#f1f4f1;border:1px solid #e6ebe7}
img{display:block;margin:auto;width:100%;height:auto;max-height:284px;object-fit:contain;image-rendering:pixelated}
#zoom,#native{margin:12px 7px 0 0;accent-color:var(--green)}
label{font-size:14px;cursor:pointer}
#zoom:checked~#map img,#native:checked~#photo img{width:auto;max-height:none}
ul{padding:0;list-style:none;margin-top:12px}
li{gap:9px;font-size:14px;margin-top:6px}
li b{margin-left:auto}
li i{width:14px;height:14px;flex:none;border-radius:3px}
small,figcaption,footer,.note{display:block;color:var(--soft);font-size:14px}
table{width:100%;border-collapse:collapse;font-size:15px;margin:12px 0;text-align:right}
th,td{padding:8px 4px;border-bottom:1px solid #dae4e1}
th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
thead th{font-size:13px;vertical-align:bottom;font-weight:600;color:var(--soft)}
tbody tr.flag{background:#fff5ea}
dl{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;margin:13px 0 0}
dt{color:var(--soft)}
dd{text-align:right;margin:0;font-weight:650}
#offsets{margin-top:16px;scroll-margin:15px}
#offsets table{margin-bottom:0}
#offsets thead{background:white;position:sticky;top:0}
.files{border-top:1px solid var(--line);padding-top:14px;margin-top:15px;font-size:15px}
code{color:var(--ink);font-size:.95em}
footer{border-top:1px solid var(--line);margin-top:20px;padding-top:13px}
@media(max-width:780px){
main{padding:16px;max-width:610px}.cols,.pair+.cols{grid-template-columns:minmax(0,1fr);gap:13px}
h1{font-size:34px}.box,figure{padding:15px}header{font-size:13px}#map img,#photo img{max-height:280px}
}
@media(max-width:450px){
body{font-size:15px}main{padding:12px}h1{font-size:30px;margin-top:18px}header{font-size:12px}
.call{padding:12px;margin:15px 0}.box,figure{padding:13px}
table{font-size:13px;table-layout:fixed}thead th{font-size:12px}th,td{padding:7px 2px}
.bounds th:first-child{width:12%}.bounds th:nth-child(2),.bounds th:nth-child(3){width:29%}
.bounds th:nth-child(4),.bounds th:last-child{width:15%}
#offsets th:first-child{width:20%}#offsets th:nth-child(2){width:27%}#offsets th:nth-child(3){width:28%}
dl{font-size:14px}h2{font-size:18px}h3{font-size:17px}
}
@media(max-width:345px){#offsets table{font-size:12px}}
"""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>CT depth check · TIFXYZ</title><style>{css}</style></head><body><main>
<header><span>TIFXYZ &nbsp; / &nbsp; CT depth check</span><a href="#offsets">By offset ↓</a></header>
<h1>{title}</h1><p>{detail}</p><p>{mode}</p>
<section class="call{" warn" if growth else ""}"><h3>{action}</h3><p>{advice}</p></section>
<div class="cols{" pair" if photo else ""}">
{photo}<figure><div class="bar"><h2>Sample grid</h2><span>{count(rows)} × {count(cols)}</span></div>
{zoom}<div id="map" tabindex="0"><img src="data:image/png;base64,{image}" alt="Grid by position. {count(outside)} outside at one or more offsets."></div>
<figcaption>Row 0, column 0 is at the top left. {note}</figcaption><ul>{legend}</ul></figure>
{'</div><div class="cols">' if photo else "<div>"}
<section class="box"><h2>Crop bounds in voxels</h2>
<p class="note">Ranges include the first index and exclude the last. Required ranges cover all voxel centers with nonzero interpolation weight.</p>
<table class="bounds"><thead><tr><th>Axis</th><th>Current</th><th>Required</th><th>Add low</th><th>Add high</th></tr></thead><tbody>{box_rows}</tbody></table>
<dl><dt>Proposed origin XYZ</dt><dd>{xyz(start)}</dd><dt>Proposed size ZYX</dt><dd>{xyz(shape[::-1])}</dd></dl>
<p class="files">{files}</p></section>
<section id="offsets" class="box"><div class="bar"><h2>By offset</h2><span>{len(layers)} {"layer" if len(layers) == 1 else "layers"}</span></div>
<p class="note">A position can fall outside at several offsets. Row and column refer to the sample grid.</p>
<table><thead><tr><th>Offset<br>in voxels</th><th>Checked</th><th>Outside</th><th>First outside<br>row, column</th></tr></thead>
<tbody>{"".join(table)}</tbody></table></section>
</div></div>
<footer>{"PHerc0343P 20260304131111, Vesuvius Challenge and contributors. Edited surface and rectified CT samples, CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/). Prepared with OpenAI Codex. " if report.get("example") else ""}This check covers the requested grid and offsets only. It does not certify native renderer pixels, other settings, ink or CT availability. No crop or surface was changed. The HTML can contain CT and geometry. Keep it private unless you have permission to share it.</footer>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "surface",
        nargs="?",
        type=Path,
        help="exported folder containing meta.json and x/y/z.tif",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new directory outside the surface and volume",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--example-zip",
        type=Path,
        help="replay two crops directly from the pinned PHerc0343P rescue ZIP",
    )
    group.add_argument(
        "--shape-zyx",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="plan only, CT dimensions in voxels",
    )
    group.add_argument(
        "--zarray",
        type=Path,
        help="plan only, local level-zero v2 .zarray or v3 zarr.json in ZYX",
    )
    group.add_argument(
        "--ct",
        type=Path,
        help="render from local ZYX NPY, grayscale TIFF stack or raw v2 Zarr crop",
    )
    parser.add_argument(
        "--origin-xyz",
        nargs=3,
        type=int,
        default=[0, 0, 0],
        metavar=("X", "Y", "Z"),
        help="voxel coordinates of CT[0,0,0] in the export frame",
    )
    parser.add_argument(
        "--offsets",
        nargs="+",
        type=float,
        default=[-6, 0, 6],
        help="signed distances in isotropic voxels, in output order (default -6 0 6)",
    )
    parser.add_argument(
        "--subdivide",
        type=int,
        default=1,
        help="equal intervals per control gap, default 1, max 128",
    )
    parser.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("ROW", "COL", "HEIGHT", "WIDTH"),
        help="zero-based control rectangle, includes edge controls",
    )
    args = parser.parse_args()
    example = vars(args).pop("example_zip")
    try:
        if example is not None:
            need(
                args.surface is None
                and args.offsets == [-6, 0, 6]
                and args.subdivide == 1
                and not args.window
                and args.origin_xyz == [0, 0, 0],
                "The example uses a fixed surface, grid and offsets",
            )
            result = demo(example, args.output)
            print(
                f"Recovered {result['recovered']} samples. All {result['unchanged']} other samples stayed identical."
            )
            print(
                "Open tight/report.html and wider/report.html. Compare the same layer at the right edge."
            )
            return
        need(args.surface is not None, "Supply an exported TIFXYZ surface folder")
        report = run(**vars(args))
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
        IndexError,
    ) as e:
        parser.error(str(e))
    v = report["vertices"]
    print(
        f"{v['outside_any']} of {v['checked']} checked positions lack full CT support at one or more offsets."
    )
    print(
        f"{v['missing']} missing positions and {v['no_normal']} undefined normals skipped."
    )
    print("Required XYZ box [start, stop)", *report["required_box_xyz"])
    print("Open report.html for the map. Read report.json for exact bounds and hashes.")


if __name__ == "__main__":
    main()
