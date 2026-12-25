"""Transfer a source TIFXYZ grid to the December reconstruction without downloading CT."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from mesh import PAIRS, RESULTS, load_grid, read_registration, save_grid, valid_mask
from selection import choose, predictors

EXTRA = RESULTS / "expansion"


def pairs():
    extra = json.loads((EXTRA / "sources.json").read_text())
    return {**PAIRS, **{s: (v["old_id"], v["new_id"]) for s, v in extra.items()}}


def mapping(sample, *, force_affine=False):
    """Return registration record, model name and a vectorized source-to-target function."""
    if sample in PAIRS:
        reg = read_registration(sample)
        model = "affine" if force_affine else choose(reg)["method"]
        f = predictors(reg)[model]
    else:
        from expand_models import apply_transform

        reg = json.loads((EXTRA / (sample + ".json")).read_text())
        model = "affine" if force_affine else reg["selected_model"]
        suffix = "affine" if force_affine else "selected"
        path = EXTRA / "transforms" / (sample + "-" + suffix + ".json")
        doc = json.loads(path.read_text())
        if not str(doc["fixed_volume"]).startswith(reg["new_id"]):
            raise ValueError("Wrong destination in transform file")

        def f(points):
            pts = np.asarray(points, dtype=float)
            xyz = pts.reshape(-1, 3)
            out = np.empty_like(xyz)
            for i in range(0, len(xyz), 8192):
                out[i : i + 8192] = apply_transform(doc, xyz[i : i + 8192])
            return out.reshape(pts.shape)

    if (reg["old_id"], reg["new_id"]) != pairs()[sample] or reg["sample"] != sample:
        raise ValueError("Unexpected scan metadata")
    return reg, model, f


def move(grid, reg, f):
    if grid.ndim != 3 or grid.shape[-1] != 3 or grid.dtype != np.float32:
        raise ValueError("Expected H×W×3 float32 TIFXYZ")
    known = valid_mask(grid)
    inside = known & (grid < np.array(reg["source_shape_zyx"])[::-1]).all(-1)
    if not inside.any():
        raise ValueError("No usable source coordinates")
    out = np.full_like(grid, -1)
    out[inside] = f(grid[inside]).astype(np.float32)
    keep = valid_mask(out) & (out < np.array(reg["target_shape_zyx"])[::-1]).all(-1)
    if not keep.any():
        raise ValueError("No usable target coordinates")
    out[~keep] = -1
    info = {
        "source_valid": int(known.sum()),
        "outside_source": int((known & ~inside).sum()),
        "outside_target": int((inside & ~keep).sum()),
        "retained": int(keep.sum()),
        "bbox": [out[keep].min(0).tolist(), out[keep].max(0).tolist()],
    }
    return out, info


def transfer(sample, source_volume, source, destination, force_affine=False):
    reg, model, f = mapping(sample, force_affine=force_affine)
    if source_volume != reg["old_id"]:
        raise ValueError(
            f"Expected original volume {reg['old_id']}. A transferred grid must not be moved twice."
        )
    source, destination = Path(source), Path(destination)
    if (
        destination.exists()
        or destination.is_symlink()
        or destination.suffix != ".tifxyz"
        or not destination.stem.strip(".")
    ):
        raise ValueError("Choose an unused destination ending in .tifxyz")
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be outside the source folder")
    grid, meta = load_grid(source)
    if (
        "papyrus_transfer" in meta
        or reg["new_id"] in str(meta.get("uuid", ""))
        or reg["new_id"] in source.name
    ):
        raise ValueError("Source appears to be on the destination volume already")
    for name in ("mask.tif", "mask.tiff"):
        path = source / name
        if path.exists():
            mask = tifffile.imread(path)
            if (
                mask.shape != grid.shape[:2]
                or mask.dtype.kind not in "bui"
                or not np.isin(mask, [0, 1, 255]).all()
            ):
                raise ValueError("Expected a binary mask matching the UV grid")
            grid[mask == 0] = -1
    if (
        np.shape(meta.get("scale")) != (2,)
        or not np.all(np.isfinite(np.asarray(meta["scale"], float)))
        or not np.all(np.asarray(meta["scale"], float) > 0)
    ):
        raise ValueError("Unrecognized or nonpositive UV scale")
    out, info = move(grid, reg, f)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / destination.name
        # Source masks, textures and statistics are separate from geometry.
        keep = {k: meta[k] for k in ("format", "type", "scale") if k in meta}
        keep["papyrus_transfer"] = dict(
            sample=sample,
            source_volume=reg["old_id"],
            target_volume=reg["new_id"],
            method=model,
        )
        save_grid(stage, out, keep, info)
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    return dict(
        sample=sample,
        source_volume=reg["old_id"],
        target_volume=reg["new_id"],
        method=model,
        **info,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="List source → destination volumes and selected models")
    run = sub.add_parser(
        "apply", help="Write a new grid from an original TIFXYZ directory"
    )
    run.add_argument("sample", choices=list(pairs()))
    run.add_argument("source_volume")
    run.add_argument("source", type=Path)
    run.add_argument("destination", type=Path)
    run.add_argument(
        "--affine", action="store_true", help="Use only the affine component"
    )
    args = ap.parse_args()
    if args.action == "list":
        for name, (old, dest) in pairs().items():
            print(f"{name:11s}  {old}  →  {dest}  {mapping(name)[1]}")
    else:
        print(
            json.dumps(
                transfer(
                    args.sample,
                    args.source_volume,
                    args.source,
                    args.destination,
                    args.affine,
                ),
                indent=2,
            )
        )
