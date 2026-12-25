"""Render one supported atlas patch into a depth × row × column float32 TIFF."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ct
import numpy as np
import tifffile
from demo import Sampler, geometry
from expand_measure import extra_catalog
from inspect_surface import LABELS, OPEN, get_grid
from mesh import HERE, RESULTS
from PIL import Image, ImageDraw
from probes import font
from scipy.ndimage import map_coordinates
from selected_support import ROOT, read

CACHE = HERE.parent / "work" / "prize-progress" / "render" / "cache"
FILES = ("stack.tif", "surface.npz", "preview.png")
MAX_CHUNKS = 192


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lattice(xyz, codes, scale, at, size):
    """Use the requested control vertex as the exact centre, even for even-sized rasters."""
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expected positive finite [X, Y] TIFXYZ scale")
    if (
        not 16 <= size <= 256
        or len(at) != 2
        or any(not isinstance(i, (int, np.integer)) for i in at)
    ):
        raise ValueError(
            "Choose a size between 16 and 256 and an integer row and column"
        )
    if codes.shape != tuple(np.array(xyz.shape[:2]) - 1):
        raise ValueError("Wrong cell map for grid")
    # TIFF metadata orders the scale as X,Y. Grid indexing is row,column.
    rc = np.asarray(at)[:, None] + scale[::-1, None] * (
        np.arange(size) + 0.5 - size / 2
    )
    a, b = np.floor(rc[:, 0]).astype(int), np.ceil(rc[:, -1]).astype(int)
    if (a < 0).any() or (b >= xyz.shape[:2]).any() or (a >= b).any():
        raise ValueError("Requested patch crosses the grid edge")
    cells = codes[a[0] : b[0], a[1] : b[1]]
    if not (cells == OPEN).all():
        why = ", ".join(LABELS[k] for k in np.unique(cells) if k != OPEN)
        raise ValueError(
            f"Patch includes blocked cells ({why}). Choose a smaller or different complete patch."
        )
    crop = xyz[a[0] : b[0] + 1, a[1] : b[1] + 1].astype(float)
    if (crop < 0).any() or not np.isfinite(crop).all():
        raise ValueError("Missing or invalid control vertex")
    ij = np.meshgrid(*(rc - a[:, None]), indexing="ij")
    points = np.stack(
        [
            map_coordinates(plane, ij, order=1, prefilter=False)
            for plane in crop.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    normal = geometry(points)
    for axis in (0, 1):
        n = np.moveaxis(normal, axis, 0)
        if (np.einsum("...i,...i->...", n[:-1], n[1:]) <= 0).any():
            raise ValueError("Opposed neighbouring normals in dense patch")
    return points, normal, [a.tolist(), (b + 1).tolist()]


def layer_offsets(depth, spacing):
    if not 3 <= depth <= 41 or depth % 2 != 1 or not 0.25 <= spacing <= 2:
        raise ValueError("Choose odd depth 3–41 and spacing 0.25–2 voxels")
    return (np.arange(depth) - depth // 2) * float(spacing)


def extent(points, normal, offsets, shape_zyx):
    ends = np.stack([points + normal * d for d in (offsets[0], offsets[-1])])
    lo = np.floor(ends.min(axis=(0, 1, 2))[::-1]).astype(int)
    hi = np.floor(ends.max(axis=(0, 1, 2))[::-1]).astype(int) + 1
    if (lo < 0).any() or (hi >= shape_zyx).any():
        raise ValueError("Depth stack exceeds CT bounds")
    n = int(np.prod(hi // 64 - lo // 64 + 1))
    if n > MAX_CHUNKS:
        raise ValueError(f"Envelope would span {n} CT chunks. Reduce size or depth.")
    return {
        "first_voxel_zyx": lo.tolist(),
        "last_voxel_zyx": hi.tolist(),
        "max_chunks": n,
    }


def prepare(sample, segment, rc, size, depth, spacing):
    offsets = layer_offsets(depth, spacing)
    info, xyz, _, codes = get_grid(sample, segment, cells=2, at=rc)
    points, normal, bounds = lattice(xyz, codes, info["scale"], rc, size)
    target = info["target"]
    with extra_catalog():
        volume = ct.catalog()[sample][target]
    registration = RESULTS / f"{sample}.json"
    if not registration.exists():
        registration = RESULTS / "expansion" / f"{sample}.json"
    reg = read(registration)
    if reg["new_id"] != target:
        raise ValueError("Atlas and scan do not agree")
    index = read(ROOT / "masks.json")["samples"][sample]
    item = next(r for r in index["grids"] if r["segment"] == segment)
    manifest = {
        "format_version": 1,
        "sample": sample,
        "segment": segment,
        "target": target,
        "scan_id": volume["scan_id"],
        "volume_url": ct.BASE + volume["path"],
        "level": 0,
        "voxel_pitch_um": volume["pixel_size_um"],
        "selected_model": info["method"],
        "directory": info["directory"],
        "grid_file_sha256": item["sha256"],
        "mask_sha256": item["mask_sha256"],
        "center_rc": list(rc),
        "controls_rc_half_open": bounds,
        "scale_xy": info["scale"],
        "center_voxel_xyz": xyz[tuple(rc)].tolist(),
        "shape_drc": [depth, size, size],
        "array": "float32 depth,row,column, native CT intensity",
        "offset_voxels": offsets.tolist(),
        "zero_layer": depth // 2,
        "uv_rule": "grid_rc = center_rc + ([row,col] + 0.5 - size/2) * [scale_y,scale_x]",
        "normal": "unit(column tangent cross row tangent), finite differences on interpolated XYZ",
        "sampling": "bilinear control surface, trilinear level-0 CT at xyz + offset * normal",
        "envelope": extent(points, normal, offsets, reg["target_shape_zyx"]),
        "license": "CC BY-NC 4.0, Vesuvius Challenge. See DATA.md. https://creativecommons.org/licenses/by-nc/4.0/",
    }
    return manifest, points, normal, offsets


def sample(volume, points, normal, offsets, workers):
    if workers not in (1, 2):
        raise ValueError("Choose one or two workers")
    extent(points, normal, offsets, volume.shape)
    sampler = Sampler(volume, workers)
    stack = np.empty((len(offsets), *points.shape[:2]), np.float32)
    for i, d in enumerate(offsets):
        stack[i] = sampler.get(points + normal * d)
    return stack, dict(sorted(sampler.digests.items()))


def overlap(sample_name, keys):
    used = {tuple(map(int, k.split(","))) for k in keys}
    reports = {}
    for suite in ("validation", "prospective"):
        f = RESULTS / suite / f"{sample_name}-plan.json"
        if not f.exists():
            continue
        sites = read(f)["sites"]
        prior = {
            (z + k, y, x)
            for row in sites
            for z, y, x in [row["block_zyx"]]
            for k in (-1, 0, 1)
        }
        reports[suite] = {
            "plan_sha256": digest(f),
            "shared_chunks_zyx": sorted(used & prior),
        }
    return reports


def preview(stack, meta, dst):
    depth, size, _ = stack.shape
    mid = depth // 2
    lo, hi = np.percentile(stack, [0.5, 99.5])
    gray = np.clip(np.rint((stack - lo) * 255 / max(hi - lo, 1e-6)), 0, 255).astype(
        np.uint8
    )
    im = Image.new("RGB", (954, 620), "#f6f7f4")
    draw = ImageDraw.Draw(im)

    def label(x, y, s, sz=17, bold=False, color="#184039"):
        draw.text((x, y), s, fill=color, font=font(sz, bold), anchor="lt")

    label(26, 24, meta["sample"] + "    /    " + meta["segment"], 27, True)
    label(
        26,
        67,
        f"December CT    •    grid row {meta['center_rc'][0]}, column {meta['center_rc'][1]}    •    {size} × {size} pixels    •    {depth} layers",
    )
    for i, j in enumerate((0, mid, depth - 1)):
        x = 26 + 307 * i
        label(
            x, 112, f"Layer {j}    /    {meta['offset_voxels'][j]:+g} voxels", 18, True
        )
        im.paste(
            Image.fromarray(gray[j]).resize((288, 288), Image.Resampling.NEAREST),
            (x, 146),
        )
        draw.line((x - 6, 290, x - 1, 290), fill="#ad6200", width=3)
    label(
        26,
        462,
        f"Depth section along pixel row {size // 2}    /    layer 0 at top",
        17,
        True,
    )
    # The cross section has an independent aspect ratio so all depth layers remain visible.
    im.paste(
        Image.fromarray(gray[:, size // 2]).resize((902, 70), Image.Resampling.NEAREST),
        (26, 494),
    )
    draw.line((14, 529, 24, 529), fill="#ad6200", width=3)
    label(
        26,
        588,
        "Shared brightness range. Section rescaled to fit. Vesuvius Challenge data    /    CC BY-NC 4.0",
        15,
    )
    im.save(dst)
    return [float(lo), float(hi)]


def render(
    sample_name,
    segment,
    rc,
    destination,
    *,
    size=128,
    depth=21,
    spacing=1.0,
    cache=CACHE,
    workers=2,
    cache_only=False,
):
    destination = Path(destination)
    if not destination.name or destination.exists() or destination.is_symlink():
        raise FileExistsError("Choose an unused output directory")
    meta, points, normal, offsets = prepare(
        sample_name, segment, rc, size, depth, spacing
    )
    cache = Path(cache)
    if cache.resolve().is_relative_to(destination.resolve()):
        raise ValueError("Keep the cache outside the output directory")

    def cached(key, byte_range=None, *, sparse=False):
        path = cache / (key if byte_range is None else key + "." + byte_range)
        return path.read_bytes()

    with (
        patch.object(ct, "CACHE", cache),
        patch.object(ct, "fetch", cached if cache_only else ct.fetch),
        extra_catalog(),
    ):
        vol = ct.Volume(sample_name, meta["target"], 0)
        stack, keys = sample(vol, points, normal, offsets, workers)
    meta["chunk_sha256_zyx"] = keys
    meta["study_overlap"] = overlap(sample_name, keys)
    meta["nonzero_fraction"] = float(np.count_nonzero(stack) / stack.size)
    meta["stack_float32_le_sha256"] = sha256(
        stack.astype("<f4", copy=False).tobytes()
    ).hexdigest()
    if not np.any(stack):
        raise ValueError("CT stack has no signal")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "patch"
        stage.mkdir()
        tifffile.imwrite(
            stage / "stack.tif",
            stack,
            photometric="minisblack",
            compression="deflate",
            metadata={"axes": "ZYX"},
            byteorder="<",
        )
        np.savez_compressed(
            stage / "surface.npz", xyz=points, normal=normal, offset_voxels=offsets
        )
        meta["preview_window"] = preview(stack, meta, stage / "preview.png")
        meta["files_sha256"] = {f: digest(stage / f) for f in FILES}
        (stage / "manifest.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )
        verify(stage)
        # Reserve the directory exclusively. Never replace a file, link or existing empty folder.
        destination.mkdir()
        for name in (*FILES, "manifest.json"):
            with (
                (stage / name).open("rb") as src,
                (destination / name).open("xb") as out,
            ):
                copyfileobj(src, out)
    return meta


def verify(folder, *, atlas=False):
    folder = Path(folder)
    meta = read(folder / "manifest.json")
    if meta["format_version"] != 1 or any(
        digest(folder / f) != meta["files_sha256"][f] for f in FILES
    ):
        raise ValueError("Patch file integrity check failed")
    stack = tifffile.imread(folder / "stack.tif")
    if (
        list(stack.shape) != meta["shape_drc"]
        or stack.dtype != np.float32
        or sha256(stack.astype("<f4", copy=False).tobytes()).hexdigest()
        != meta["stack_float32_le_sha256"]
    ):
        raise ValueError("Stack shape, dtype or voxel digest differs")
    with np.load(folder / "surface.npz", allow_pickle=False) as a:
        if (
            a["xyz"].shape != (*stack.shape[1:], 3)
            or a["normal"].shape != a["xyz"].shape
            or not np.isfinite(a["xyz"]).all()
        ):
            raise ValueError("Invalid XYZ surface")
        np.testing.assert_allclose(geometry(a["xyz"]), a["normal"], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(a["offset_voxels"], meta["offset_voxels"])
        if (
            len(a["offset_voxels"]) != len(stack)
            or a["offset_voxels"][meta["zero_layer"]] != 0
        ):
            raise ValueError("Invalid depth origin")
        if atlas:
            step = float(meta["offset_voxels"][meta["zero_layer"] + 1])
            expected, points, normal, offsets = prepare(
                meta["sample"],
                meta["segment"],
                meta["center_rc"],
                stack.shape[1],
                len(stack),
                step,
            )
            if any(meta[k] != value for k, value in expected.items()):
                raise ValueError("Render metadata differs from the atlas")
            if (
                overlap(meta["sample"], meta["chunk_sha256_zyx"])
                != meta["study_overlap"]
            ):
                raise ValueError(
                    "Recorded study overlap differs from local study plans"
                )
            np.testing.assert_allclose(a["xyz"], points, rtol=0, atol=1e-8)
            np.testing.assert_allclose(a["normal"], normal, rtol=0, atol=1e-8)
            np.testing.assert_array_equal(a["offset_voxels"], offsets)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    chk = sub.add_parser("verify", help="Check a finished patch offline")
    chk.add_argument("folder", type=Path)
    chk.add_argument(
        "--atlas",
        action="store_true",
        help="Also recompute XYZ and normals from local grids and masks",
    )
    for command in ["plan", "render"]:
        q = sub.add_parser(command)
        q.add_argument("sample")
        q.add_argument("segment")
        q.add_argument("row", type=int)
        q.add_argument("column", type=int)
        q.add_argument("--size", type=int, default=128)
        q.add_argument("--depth", type=int, default=21)
        q.add_argument("--spacing", type=float, default=1.0)
        if command == "render":
            q.add_argument("output", type=Path)
            q.add_argument("--workers", type=int, choices=[1, 2], default=2)
            q.add_argument("--cache", type=Path, default=CACHE)
            q.add_argument("--cache-only", action="store_true")
    a = p.parse_args()
    try:
        if a.command == "verify":
            meta = verify(a.folder, atlas=a.atlas)
        else:
            rc = (a.row, a.column)
            if a.command == "plan":
                meta = prepare(a.sample, a.segment, rc, a.size, a.depth, a.spacing)[0]
            else:
                meta = render(
                    a.sample,
                    a.segment,
                    rc,
                    a.output,
                    size=a.size,
                    depth=a.depth,
                    spacing=a.spacing,
                    workers=a.workers,
                    cache=a.cache,
                    cache_only=a.cache_only,
                )
    except (ValueError, OSError, AssertionError, KeyError, IndexError) as exc:
        p.error(str(exc))
    if a.command == "plan":
        print(json.dumps(meta, indent=2))
    else:
        print(
            meta["sample"],
            meta["segment"],
            meta["shape_drc"],
            len(meta["chunk_sha256_zyx"]),
            "chunks",
            meta["stack_float32_le_sha256"],
        )


if __name__ == "__main__":
    main()
