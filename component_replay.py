# SPDX-License-Identifier: MIT
"""Controlled metadata split on the existing PHerc0343P development strip.

The input has one continuous grid. The seam is simulated, not a finding about
the physical surface. No additional CT or annotations are needed.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile as tif
from scipy.ndimage import map_coordinates

import depth_check as d
import zarr_example

ARCHIVE = Path(__file__).resolve().parent / "results/zarr/PHerc0343P-chunks.zip"
OFFSETS = [-6, 0, 6]
SPLIT = [[0, 75], [75, 126]]
FULL_SHA = "37517eddc1c0750738ecd9f648f6d89df64396ff03991321c168544d2e22e542"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def weights(size):
    """Direct nodal weights at 20 equal subintervals per control gap."""
    x = np.arange((size - 1) * 20 + 1) / 20
    return np.maximum(1 - abs(x[:, None] - np.arange(size)), 0)


def scipy_side(ct, xyz, start, width, first, last):
    """Independent finite differences and tensor product on just one piece."""
    normals = np.empty((6, width, 3))
    for j, i in np.ndindex(6, width):
        r, c = j + 81, i + start
        across = xyz[r, min(c + 1, last - 1)] - xyz[r, max(c - 1, first)]
        down = xyz[r + 1, c] - xyz[r - 1, c]
        normal = np.cross(across, down)
        normals[j, i] = normal / np.linalg.norm(normal)

    def expand(grid):
        return np.stack(
            [
                weights(6) @ plane @ weights(width).T
                for plane in grid.transpose(2, 0, 1)
            ],
            axis=-1,
        )

    pos = expand(xyz[81:87, start : start + width])
    normal = expand(normals)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    query = pos + np.asarray(OFFSETS)[:, None, None, None] * normal
    # Local crop concatenates the two original keys along Y, beginning at 18/14/22.
    local = (query[..., ::-1] - np.array([18, 14, 22]) * 128).transpose(3, 0, 1, 2)
    return map_coordinates(
        ct,
        local,
        order=1,
        prefilter=False,
        mode="constant",
        cval=np.nan,
        output=np.float64,
    ).astype(np.float32)


def replay(archive):
    zarr_example.verify(archive)
    with tempfile.TemporaryDirectory() as tmp, ZipFile(archive) as src:
        root = Path(tmp)
        for key, info in zarr_example.PROVENANCE["source_files"].items():
            data = src.read(key)
            check(
                hashlib.sha256(data).hexdigest() == info["sha256"], "Changed ZIP member"
            )
            dest = root / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        source = root / "source.tifxyz"
        store = root / "scan.zarr"
        xyz = np.stack([tif.imread(source / f"{k}.tif") for k in "xyz"], -1).astype(
            float
        )
        ct = np.concatenate(
            [
                np.frombuffer((store / f"18/{y}/22").read_bytes(), np.uint8).reshape(
                    128, 128, 128
                )
                for y in (14, 15)
            ],
            axis=1,
        )

        def strip(folder, name, c=72, w=6):
            out = root / name
            d.run(
                folder,
                out,
                store=store,
                window=[81, c, 6, w],
                subdivide=20,
                offsets=OFFSETS,
            )
            return (
                tif.imread(out / "depth.tif"),
                tif.imread(out / "status.tif"),
                tif.imread(out / "valid.tif"),
            )

        plain = strip(source, "plain")[0]
        check(
            hashlib.sha256(plain.astype("<f4").tobytes()).hexdigest() == FULL_SHA,
            "Original strip differs",
        )
        meta = source / "meta.json"
        header = json.loads(meta.read_bytes())
        check("components" not in header, "The original should be undivided")
        meta.write_text(json.dumps(dict(header, components=SPLIT)))
        cut, state, valid = strip(source, "cut")
        expected = np.full_like(cut, np.nan)
        direct = np.full_like(cut, np.nan)
        for (lo, hi), start, col in zip(SPLIT, [72, 75], [0, 60], strict=True):
            # Physically split the stored XYZ into separate single-piece exports.
            # Their outer columns cannot contribute to one another's tangents.
            isolated = root / f"piece-{lo}.tifxyz"
            isolated.mkdir()
            (isolated / "meta.json").write_text(
                '{"format":"tifxyz","scale":[0.05,0.05]}'
            )
            for k, a in enumerate("xyz"):
                tif.imwrite(isolated / f"{a}.tif", xyz[:, lo:hi, k].astype(np.float32))
            rendered = strip(isolated, f"single-{lo}", start - lo, 3)[0]
            halo = strip(source, f"halo-{lo}", start, 3)[0]
            check(
                np.array_equal(halo, rendered),
                "An external halo changed a one-piece window",
            )
            expected[:, :, col : col + 41] = rendered
            direct[:, :, col : col + 41] = scipy_side(ct, xyz, start, 3, lo, hi)
        gap = np.zeros(cut.shape, bool)
        gap[:, :, 41:60] = True
        check(np.array_equal(np.isnan(cut), gap), "Unexpected seam footprint")
        check(
            np.array_equal(state, np.where(gap, 0, 2)) and np.array_equal(valid, ~gap),
            "Wrong mask codes",
        )
        check(
            np.array_equal(cut, expected, equal_nan=True),
            "Different from separate renders",
        )
        oracle_error = float(abs(cut[~gap] - direct[~gap]).max())
        check(oracle_error <= 2**-16, "Independent trilinear replay disagrees")
        delta = np.where(gap, 0, abs(plain - cut))
        peak = tuple(map(int, np.unravel_index(delta.argmax(), delta.shape)))
        return {
            "scope": "PHerc0343P development CT with a synthetic column split only",
            "original_float32_sha256": FULL_SHA,
            "split_columns_half_open": SPLIT,
            "window_rc_hw": [81, 72, 6, 6],
            "offsets_voxels": OFFSETS,
            "subdivide": 20,
            "gap_columns_half_open": [41, 60],
            "gap_samples": int(gap.sum()),
            "retained_samples": int((~gap).sum()),
            "retained_changes_by_layer": np.count_nonzero(delta, axis=(1, 2)).tolist(),
            "retained_changes_above_1": int((delta > 1).sum()),
            "maximum_abs_change": float(delta[peak]),
            "peak_layer_row_col": list(peak),
            "peak_intensities_original_split": [float(plain[peak]), float(cut[peak])],
            "same_as_separate_renders": True,
            "same_as_separate_windows": True,
            "max_abs_error_to_scipy": oracle_error,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ARCHIVE)
    args = cli.parse_args()
    print(json.dumps(replay(args.archive), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
