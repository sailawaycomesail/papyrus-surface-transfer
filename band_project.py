# SPDX-License-Identifier: MIT
"""Prepare portable published, restored and support Zarr volumes for VC3D."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

ROLES = ("published", "restored", "support")


def metadata(info, role):
    """Return a VC3D volume document with a crop-specific, path-independent ID."""
    if role not in ROLES:
        raise ValueError("Unknown band view")
    z, y, x = info["origin_zyx"]
    slices, height, width = info["shape_zyx"]
    identity = [
        info[k]
        for k in (
            "name",
            "origin_zyx",
            "shape_zyx",
            "pitch_um",
            "span",
            "simulated",
            "sha256",
        )
    ]
    suffix = sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()[:20]
    label = "simulated" if info["simulated"] else "inspection"
    return {
        "type": "vol",
        "format": "zarr",
        "name": f"{role} | {info['name']} | {label} | Z{z} Y{y} X{x}",
        "uuid": f"band-{role}-{suffix}",
        "slices": slices,
        "height": height,
        "width": width,
        "voxelsize": info["pitch_um"],
        "min": 0,
        "max": 1 if role == "support" else 255,
    }


def _report(folder):
    info = json.loads((folder / "report.json").read_bytes())
    shape = info["shape_zyx"]
    if (
        info["format"] != "ct-band-1"
        or len(shape) != 3
        or not all(type(x) is int for x in shape)
        or shape[1:] != [128, 128]
        or not 33 <= shape[0] <= 1024
    ):
        raise ValueError("Expected a ct-band-1 report for 128-square slices")
    return info


def _check(arrays, info):
    from band_guard import build, require, sha

    for key in ROLES:
        a = arrays[key]
        require(
            a.dtype == np.uint8
            and list(a.shape) == info["shape_zyx"]
            and sha(a) == info["sha256"][key],
            "Unexpected shape, dtype or hash for " + key,
        )
    # Replay inspection checks in byte space. The original donor can be uint16
    # and is unavailable here, so retain its provenance without re-fitting it.
    start, stop = info["span"]
    expected, replay = build(
        arrays["published"],
        arrays["restored"],
        start=start,
        stop=stop,
        origin=info["origin_zyx"],
        pitch=info["pitch_um"],
        name=info["name"],
        credit=info["credit"],
        simulated=info["simulated"],
    )
    require(
        np.array_equal(arrays["support"], expected["support"]), "Wrong support span"
    )
    for key, value in replay.items():
        if key not in ("sha256", "mapping"):
            require(info[key] == value, "Inconsistent report field " + key)


def _read_level(folder, info, role):
    """Read the explicit, uncompressed ct-band-1 Zarr v2 layout, including padding."""
    from band_guard import require

    def read(key):
        return json.loads((folder / key).read_bytes())

    meta = read("meta.json")
    require(
        all(meta.get(k) == v for k, v in metadata(info, role).items()),
        "Wrong VC3D identity, bounds or pitch for " + role,
    )
    attrs = read(".zattrs")
    scales = attrs["multiscales"]
    require(
        read(".zgroup")["zarr_format"] == 2
        and len(scales) == 1
        and scales[0]["version"] == "0.4"
        and scales[0]["axes"]
        == [{"name": k, "type": "space", "unit": "micrometer"} for k in "zyx"]
        and scales[0]["datasets"]
        == [
            {
                "path": "0",
                "coordinateTransformations": [
                    {"type": "scale", "scale": [info["pitch_um"]] * 3}
                ],
            }
        ]
        and all(
            attrs["ct_band"][k] == info[k] for k in ("origin_zyx", "span", "simulated")
        )
        and read("0/.zattrs")["_ARRAY_DIMENSIONS"] == list("zyx"),
        "Wrong Zarr frame for " + role,
    )
    spec = read("0/.zarray")
    require(
        spec["zarr_format"] == 2
        and spec["dtype"] == "|u1"
        and spec["order"] == "C"
        and spec["fill_value"] == 0
        and spec["dimension_separator"] == "."
        and spec["compressor"] is None
        and spec["filters"] is None
        and spec["shape"] == info["shape_zyx"]
        and spec["chunks"] == [32, 128, 128],
        "Unexpected Zarr format for " + role,
    )
    values = np.empty(info["shape_zyx"], dtype="u1")
    for i in range(0, len(values), 32):
        path = folder / "0" / f"{i // 32}.0.0"
        require(path.stat().st_size == 32 * 128 * 128, "Truncated or oversized chunk")
        block = np.frombuffer(path.read_bytes(), "u1").reshape(32, 128, 128)
        n = min(32, len(values) - i)
        require(not block[n:].any(), "Nonzero Zarr padding")
        values[i : i + n] = block[:n]
    return values


def verify(folder):
    """Check all native view bytes and metadata against the saved report."""
    folder = Path(folder)
    info = _report(folder)
    _check({k: _read_level(folder / (k + ".zarr"), info, k) for k in ROLES}, info)
    return info


def prepare(saved, out):
    """Recreate three attachable local volumes from a saved TIFF-only crop."""
    from band_guard import write_json, write_zarr

    saved, out = Path(saved), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if out.resolve().is_relative_to(saved.resolve()):
        raise ValueError("Use an output directory outside the input crop")
    info = _report(saved)
    arrays = {k: tifffile.imread(saved / (k + ".tif"), maxworkers=1) for k in ROLES}
    _check(arrays, info)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "views"
        stage.mkdir()
        write_json(stage / "report.json", info)
        for k in ROLES:
            write_zarr(stage / (k + ".zarr"), arrays[k], info)
        verify(stage)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "crop", type=Path, help="Saved TIFF crop or, with --verify, Zarr views"
    )
    parser.add_argument(
        "out", type=Path, nargs="?", help="Fresh directory for the three views"
    )
    parser.add_argument(
        "--verify", action="store_true", help="Read back the three local Zarr roots"
    )
    args = parser.parse_args(argv)
    if (args.out is None) != args.verify:
        parser.error("Specify a new output directory or --verify")
    try:
        info = verify(args.crop) if args.verify else prepare(args.crop, args.out)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    first, stop = (v - info["origin_zyx"][0] for v in info["span"])
    print(
        f"Verified three Zarr volumes at {info['pitch_um']} µm. Replaced local Z [{first}, {stop})."
    )


if __name__ == "__main__":
    main()
