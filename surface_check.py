"""Sample actual on-disk TIFXYZ output for a registered, tangential CT comparison."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from ct import Volume
from mesh import CACHE, PAIRS, RESULTS, load_grid, valid_mask
from probes import font, interpolate, ncc

RADIUS = 3
SIZE = 121


def surface_geometry(grid):
    """Bilinear interpolation of 6x6 quads, with three samples along each local normal."""
    uv = np.linspace(0, 2 * RADIUS, SIZE)
    rr, cc = np.meshgrid(uv, uv, indexing="ij")
    points = np.stack(
        [
            map_coordinates(plane, [rr, cc], order=1, prefilter=False)
            for plane in np.moveaxis(grid.astype(float), -1, 0)
        ],
        axis=-1,
    )
    dy, dx = np.gradient(points, axis=(0, 1))
    normals = np.cross(dx, dy)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    if np.any(length < 1e-5):
        raise ValueError("Collapsed surface cell")
    normals /= length
    return points[None, ...] + np.arange(-1.0, 2.0)[:, None, None, None] * normals


def region(sample, probe_report):
    before, after = [Volume(sample, ident) for ident in PAIRS[sample]]
    # Scan the predetermined sequence until a complete, non-folded neighbourhood fits.
    for index, site in enumerate(probe_report["probes"]):
        s = site["segment"]
        old, _ = load_grid(CACHE / sample / s)
        new, _ = load_grid(
            RESULTS / "meshes" / sample / f"{s}-on-{probe_report['new_id']}.tifxyz"
        )
        r, c = site["row_col"]
        section = np.s_[r - RADIUS : r + RADIUS + 1, c - RADIUS : c + RADIUS + 1]
        grids = [old[section], new[section]]
        if any(
            g.shape != (2 * RADIUS + 1, 2 * RADIUS + 1, 3) or not valid_mask(g).all()
            for g in grids
        ):
            continue
        if any(np.max(np.ptp(g, axis=(0, 1))) > 170 for g in grids):
            continue
        # Omit twisted or disconnected local cells using only source shape, never CT contrast.
        axes = [np.linalg.norm(np.diff(grids[0], axis=i), axis=-1) for i in (0, 1)]
        if min(a.min() for a in axes) < 8 or max(a.max() for a in axes) > 29:
            continue
        try:
            xyz0, xyz1 = map(surface_geometry, grids)
        except ValueError:
            continue
        pts = [xyz0, xyz0, xyz1]
        scans = [before, after, after]
        if any(
            (coords < 1).any() or (coords >= np.asarray(vol.shape)[::-1] - 1).any()
            for coords, vol in zip(pts, scans)
        ):
            continue
        # Isolate any region for which a source coordinate could accidentally be mismatched.
        if not np.allclose(
            xyz1[1, SIZE // 2, SIZE // 2], site["new_xyz"], rtol=0.0, atol=0.002
        ):
            raise ValueError("Output mesh and probe report use different transforms")
        with ThreadPoolExecutor(3) as pool:
            shots = list(pool.map(interpolate, scans, pts))
        images = [v.mean(axis=0) for v in shots]
        report = {
            "sample": sample,
            "segment": s,
            "row_col": [r, c],
            "probe_index_zero_based": index,
            "old_id": probe_report["old_id"],
            "new_id": probe_report["new_id"],
            "old_xyz": site["old_xyz"],
            "new_xyz": site["new_xyz"],
            "span_voxels_along_middle_row_and_column": [
                float(
                    np.linalg.norm(np.diff(xyz0[1, SIZE // 2], axis=0), axis=-1).sum()
                ),
                float(
                    np.linalg.norm(
                        np.diff(xyz0[1, :, SIZE // 2], axis=0), axis=-1
                    ).sum()
                ),
            ],
            "identity_ncc": ncc(images[0], images[1]),
            "registered_ncc": ncc(images[0], images[2]),
        }
        return report, images
    raise ValueError(
        "No complete well-conditioned surface patch among probes for " + sample
    )


def render(examples):
    pad, size, line = 44, 296, 376
    top = 184
    im = Image.new("RGB", (1330, top + line * len(examples) + 95), "#f5f4ef")
    draw = ImageDraw.Draw(im)

    def label(x, y, s, sz, bold=False, tint="#193334"):
        draw.text((x, y), s, font=font(sz, bold), fill=tint)

    label(pad, 29, "CT sampled along the papyrus surface", 35, True)
    label(
        pad,
        83,
        "Each row covers the same 36 source quads. The right column uses coordinates read back from the transferred TIFXYZ files.",
        18,
    )
    cols = [311, 646, 981]
    for x, title in zip(
        [pad] + cols,
        [
            "Sample and segment",
            "Reference CT",
            "New CT on old grid",
            "New CT on mapped grid",
        ],
    ):
        label(x, 133, title, 19, True)
    for i, (rep, images) in enumerate(examples):
        y = top + line * i
        draw.line((pad, y - 16, 1278, y - 16), fill="#c5ccc7")
        label(pad, y + 9, rep["sample"], 27, True)
        label(pad, y + 53, rep["segment"], 18)
        r, c = rep["row_col"]
        label(pad, y + 102, "Central grid vertex", 16, True)
        label(pad, y + 131, f"Row {r}, column {c}", 17)
        w, h = rep["span_voxels_along_middle_row_and_column"]
        label(pad, y + 182, "Surface span, voxels", 16, True)
        label(pad, y + 210, f"{w:.1f} by {h:.1f}", 18)
        for j, (x, a) in enumerate(zip(cols, images)):
            # Contrast-normalize separately, consistent with zero-mean NCC.
            lo, hi = np.percentile(a, [1, 99])
            pic = Image.fromarray(
                np.clip((a - lo) * 255 / max(1.0, hi - lo), 0, 255).astype("uint8")
            )
            im.paste(pic.resize((size, size), Image.Resampling.BILINEAR), (x, y))
            val = [None, rep["identity_ncc"], rep["registered_ncc"]][j]
            caption = (
                "Original geometry"
                if j == 0
                else ("Constant intensity" if val is None else f"NCC  {val:.3f}")
            )
            label(x, y + 309, caption, 17, j == 2, "#0b6b5a" if j == 2 else "#193334")
    y = top + line * len(examples)
    label(
        pad,
        y,
        "Independent 1st to 99th percentile display ranges. Each surface pixel averages three samples spaced one voxel apart along the normal.",
        16,
    )
    label(
        pad,
        y + 30,
        "This check measures CT texture agreement. Vesuvius Challenge data and derived images under CC BY-NC 4.0.",
        16,
    )
    im.save(RESULTS / "mesh-surfaces.png")


def main():
    examples = []
    for sample in PAIRS:
        report = json.loads((RESULTS / f"mesh-probes-{sample}.json").read_text())
        examples.append(region(sample, report))
        print(examples[-1][0], flush=True)
    records = [r for r, _ in examples]
    (RESULTS / "mesh-surfaces.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )
    render(examples)


if __name__ == "__main__":
    main()
