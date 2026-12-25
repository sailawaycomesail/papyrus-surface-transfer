"""Drive the official CPU vc_render_tifxyz executable on a local CT volume."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import tifffile


def command(
    binary, volume, surface, origin, shape, mode, layers, step, flip, directory
):
    if (
        mode not in ("bicubic", "linear")
        or not 1 <= layers <= 4096
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Check physical spacing, stack depth and interpolation")
    r, c = origin
    h, w = shape
    if any(type(x) is not int for x in [r, c, h, w]) or min(r, c) < 0 or min(h, w) < 1:
        raise ValueError("Use a positive raster inside the surface")
    args = [
        str(binary),
        "--volume",
        str(volume),
        "--segmentation",
        str(surface),
        "--group-idx",
        "0",
        "--scale",
        "1",
        "--cache-gb",
        "1",
        "--crop-y",
        str(r),
        "--crop-x",
        str(c),
        "--crop-height",
        str(h),
        "--crop-width",
        str(w),
        "--surface-interpolation",
        mode,
        "--num-slices",
        str(layers),
        "--slice-step",
        str(step),
        "--pyramid",
        "0",
        "--tif-output",
        str(directory),
    ]
    if flip:
        args.append("--flip-normals")
    return args


def numbered(directory, count, shape=None):
    """Read exactly one image per numbered file. Never fill a missing TIFF."""
    if type(count) is not int or not 2 <= count <= 4096:
        raise ValueError("Unexpected stack depth")
    pad = max(2, len(str(count - 1)))
    files = [directory / f"{k:0{pad}d}.tif" for k in range(count)]
    found = {f for f in directory.iterdir() if f.suffix.lower() in {".tif", ".tiff"}}
    if found != set(files):
        raise ValueError("Expected exactly the numbered TIFFs starting at zero")
    out = None
    for index, path in enumerate(files):
        with tifffile.TiffFile(path) as t:
            if len(t.pages) != 1 or len(t.pages[0].shape) != 2:
                raise ValueError("Expected one grayscale plane per TIFF")
            a = t.pages[0].asarray()
        if out is None:
            if shape is not None and tuple(shape) != a.shape:
                raise ValueError("The renderer clipped or resized the crop")
            if a.dtype.kind != "u" or a.dtype.itemsize not in (1, 2):
                raise ValueError("Expected uint8 or uint16 TIFF")
            out = np.empty((count, *a.shape), a.dtype)
        if a.shape != out.shape[1:] or a.dtype != out.dtype:
            raise ValueError("Inconsistent slice shapes or types")
        out[index] = a
    return out


def render(binary, volume, surface, origin, shape, mode, layers, step, flip, directory):
    if not (Path(volume).is_dir() and Path(surface).is_dir()):
        raise ValueError("Use local volume and surface directories")
    args = command(
        binary, volume, surface, origin, shape, mode, layers, step, flip, directory
    )
    directory.mkdir(parents=True)
    with (directory / "renderer.log").open("xb") as log:
        subprocess.run(
            args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300
        )
    return numbered(directory, layers, shape)
