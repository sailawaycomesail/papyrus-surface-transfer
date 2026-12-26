# SPDX-License-Identifier: MIT
"""Make a separate, provenance-marked CT inspection crop from two registered arrays."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(values):
    return sha256(np.ascontiguousarray(values)).hexdigest()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def convert(source, low, width):
    """Clipped integer transfer without unsigned wraparound or float rounding."""
    require(source.dtype == np.uint16, "Expected native uint16 source")
    require(
        type(low) is int
        and type(width) is int
        and 0 <= low < 65535
        and 1 <= width <= 65535 - low,
        "Invalid 16-bit transfer endpoints",
    )
    return ((np.clip(source.astype(np.int32) - low, 0, width) * 255) // width).astype(
        np.uint8
    )


def compare(observed, other):
    delta = np.abs(observed.astype("i2") - other)
    return {
        "different": int(np.count_nonzero(delta)),
        "absolute_sum": int(delta.sum()),
        "maximum": int(delta.max()),
    }


def replacements(observed, alternate, first, last):
    """Check every voxel of the two visible flanks and every plane in [first,last)."""
    require(
        observed.dtype == alternate.dtype == np.uint8
        and observed.ndim == 3
        and observed.shape == alternate.shape,
        "Need matched ZYX byte arrays",
    )
    require(
        observed.shape[1:] == (128, 128) and 1 <= len(observed) <= 1024,
        "Use 128-square planes and at most 1024 slices",
    )
    require(
        type(first) is int
        and type(last) is int
        and 16 <= first < last <= len(observed) - 16,
        "Use local half-open bounds and at least 16 visible slices on each side",
    )
    require(
        not observed[first:last].any(),
        "Observed band contains signal. Refusing to replace it.",
    )
    profile = np.count_nonzero(alternate, axis=(1, 2))
    require(int(profile.min()) > 0, "Alternate source has one or more empty planes")
    flanks = []
    for begin, end in [(0, first), (last, len(observed))]:
        src = observed[begin:end]
        stats = compare(src, alternate[begin:end])
        require(
            stats["different"] == 0,
            "Different flanking bytes. Check the registration, masking and intensity law.",
        )
        # Compare to both signs of a one-plane offset on identical *interior* supports.
        left = compare(src[1:-1], alternate[begin : end - 2])
        right = compare(src[1:-1], alternate[begin + 2 : end])
        require(
            min(left["different"], right["different"]) > 0,
            "Ambiguous slice order on a flank",
        )
        flanks.append(
            {
                "planes": end - begin,
                "voxels": src.size,
                "aligned": stats,
                "previous": left,
                "next": right,
                "shift_test_voxels": src[1:-1].size,
            }
        )
    new = observed.copy()
    new[first:last] = alternate[first:last]
    used = np.zeros_like(new)
    used[first:last] = 1
    return (
        new,
        used,
        {
            "flanks": flanks,
            "positions_from_source": int(used.sum()),
            "nonzero_from_source": int(profile[first:last].sum()),
            "minimum_nonzero_per_replaced_plane": int(profile[first:last].min()),
        },
    )


def build(
    observed,
    raw,
    *,
    start,
    stop,
    origin,
    pitch,
    name,
    credit,
    simulated=False,
    low=None,
    width=None,
):
    require(
        len(origin) == 3 and all(type(i) is int and 0 <= i <= 2**31 for i in origin),
        "Need nonnegative ZYX origin",
    )
    require(
        type(pitch) in (float, int) and 0 < pitch < 1e6, "Invalid pitch in micrometers"
    )
    require(type(start) is int and type(stop) is int, "Expected integer band endpoints")
    require(
        isinstance(name, str)
        and name.strip()
        and isinstance(credit, str)
        and credit.strip(),
        "Include name and credit",
    )
    require(type(simulated) is bool, "Missing simulation flag")
    if raw.dtype == np.uint8:
        require(
            low is None and width is None,
            "Byte source should already have matching intensities",
        )
        alternate = raw
        law = None
    else:
        alternate = convert(raw, low, width)
        law = {"low": low, "width": width}
    a, b = start - origin[0], stop - origin[0]
    result, used, summary = replacements(observed, alternate, a, b)
    arrays = {"published": observed, "restored": result, "support": used}
    summary.update(
        format="ct-band-1",
        origin_zyx=list(origin),
        span=[start, stop],
        pitch_um=pitch,
        name=name,
        credit=credit,
        simulated=simulated,
        shape_zyx=list(observed.shape),
        mapping=law,
        sha256={key: sha(value) for key, value in {**arrays, "source": raw}.items()},
    )
    return arrays, summary


def write_zarr(path, values, info):
    """A dense level-zero local crop. Parent coordinates live in the sidecar and root attributes."""
    from band_project import metadata

    path.mkdir()
    write_json(path / "meta.json", metadata(info, path.stem))
    out = path / "0"
    out.mkdir()
    write_json(path / ".zgroup", {"zarr_format": 2})
    pitch = info["pitch_um"]
    write_json(
        path / ".zattrs",
        {
            "ct_band": {
                "origin_zyx": info["origin_zyx"],
                "span": info["span"],
                "simulated": info["simulated"],
            },
            "multiscales": [
                {
                    "version": "0.4",
                    "axes": [
                        {"name": key, "type": "space", "unit": "micrometer"}
                        for key in "zyx"
                    ],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [pitch] * 3}
                            ],
                        }
                    ],
                }
            ],
        },
    )
    write_json(
        out / ".zarray",
        {
            "chunks": [32, 128, 128],
            "compressor": None,
            "dimension_separator": ".",
            "dtype": "|u1",
            "fill_value": 0,
            "filters": None,
            "order": "C",
            "shape": list(values.shape),
            "zarr_format": 2,
        },
    )
    write_json(out / ".zattrs", {"_ARRAY_DIMENSIONS": list("zyx")})
    for i in range(0, len(values), 32):
        part = values[i : i + 32]
        block = np.zeros((32, 128, 128), "u1")
        block[: len(part)] = part
        (out / f"{i // 32}.0.0").write_bytes(block.tobytes())


def save(folder, arrays, report, zarr=False):
    folder = Path(folder)
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "crop"
        stage.mkdir()
        for key in ("published", "restored", "support"):
            a = arrays[key]
            require(sha(a) == report["sha256"][key], "Report disagrees with " + key)
            dest = stage / (key + ".tif")
            tifffile.imwrite(
                dest,
                a,
                photometric="minisblack",
                compression="zlib",
                metadata=None,
                software=False,
                maxworkers=1,
            )
            require(
                np.array_equal(tifffile.imread(dest, maxworkers=1), a),
                "TIFF readback failed",
            )
        if zarr:
            write_zarr(stage / "published.zarr", arrays["published"], report)
            write_zarr(stage / "restored.zarr", arrays["restored"], report)
            write_zarr(stage / "support.zarr", arrays["support"], report)
        write_json(stage / "report.json", report)
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        stage.rename(folder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "published", type=Path, help="ZYX uint8 .npy with a known full-width outage"
    )
    p.add_argument(
        "source",
        type=Path,
        help="Registered source .npy, matching uint8 or calibrated uint16",
    )
    p.add_argument("out", type=Path)
    p.add_argument(
        "--origin", type=int, nargs=3, required=True, metavar=("Z", "Y", "X")
    )
    p.add_argument(
        "--span",
        type=int,
        nargs=2,
        required=True,
        metavar=("FIRST_Z", "EXCLUSIVE_STOP_Z"),
    )
    p.add_argument("--pitch-um", type=float, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--credit", required=True)
    p.add_argument("--simulated", action="store_true")
    p.add_argument("--low", type=int)
    p.add_argument("--width", type=int)
    p.add_argument("--zarr", action="store_true")
    args = p.parse_args()
    a, b = (
        np.load(path, mmap_mode="r", allow_pickle=False)
        for path in (args.published, args.source)
    )
    require(
        a.ndim == 3
        and a.shape == b.shape
        and a.shape[1:] == (128, 128)
        and len(a) <= 1024,
        "Invalid volume shapes",
    )
    arrays, report = build(
        a,
        b,
        start=args.span[0],
        stop=args.span[1],
        origin=args.origin,
        pitch=args.pitch_um,
        name=args.name,
        credit=args.credit,
        simulated=args.simulated,
        low=args.low,
        width=args.width,
    )
    save(args.out, arrays, report, args.zarr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
