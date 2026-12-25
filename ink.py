"""Load supervised PHerc0139 ink examples on the historical 9.362 µm canvas.

A tile is identified by (segment, (tile_row, tile_col)). The 128 × 128
pixel crop starts at 128 times those indices. Stacks use depth, row, column.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import google_crc32c
import numpy as np
import requests
import tifffile
from baselines import evaluate
from ct import BASE, Volume
from mesh import load_grid, project, read_registration, valid_mask
from numcodecs import blosc
from probes import interpolate, ncc
from refine import fit
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "ink"
CACHE = Path(os.environ.get("INK_CACHE", HERE.parent / "work" / "ink-cache"))
MANIFEST = json.loads((OUT / "inputs.json").read_text())
SAMPLE = MANIFEST["sample"]
SIZE = 128
PLANES = np.arange(4, 25)
METHODS = ("native", "identity", "axial", "affine", "smooth")


def digest(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def local(path, expected):
    """Read a hash-pinned public object, using a separate atomic disk cache."""
    if not path.startswith("PHerc0139/segments/") or ".." in Path(path).parts:
        raise ValueError("Expected a public segment object")
    dest = CACHE / path
    if dest.is_file() and sha256(dest.read_bytes()).hexdigest() == expected:
        return dest
    response = requests.get(BASE + path, timeout=(10, 45))
    response.raise_for_status()
    if sha256(response.content).hexdigest() != expected:
        raise ValueError("Changed object " + path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as fp:
        fp.write(response.content)
    os.replace(fp.name, dest)
    return dest


def read_labels(folder):
    """Read one Zarr v3 uint8 canvas in a single sharded, indexed Blosc object."""
    attrs = json.loads((folder / "zarr.json").read_text())["attributes"]
    m = json.loads((folder / "0/zarr.json").read_text())
    shape = m["shape"]
    if (
        attrs["source_shape"] != [28, *shape]
        or attrs["source_plane"] != 14
        or attrs["canvas_size"] != shape
    ):
        raise ValueError("Source render and label canvas disagree")
    (codec,) = m["codecs"]
    cfg = codec["configuration"]
    shard = np.asarray(m["chunk_grid"]["configuration"]["chunk_shape"])
    if not (
        m["zarr_format"] == 3
        and m["dimension_names"] == ["y", "x"]
        and m["data_type"] == "uint8"
        and m["fill_value"] == 0
        and codec["name"] == "sharding_indexed"
        and cfg["index_location"] == "end"
        and cfg["chunk_shape"] == [512, 512]
        and [c["name"] for c in cfg["codecs"]] == ["bytes", "blosc"]
        and [c["name"] for c in cfg["index_codecs"]] == ["bytes", "crc32c"]
        and cfg["index_codecs"][0]["configuration"]["endian"] == "little"
        and (shard >= shape).all()
        and not (shard % 512).any()
    ):
        raise ValueError("Unexpected annotation format")
    data = (folder / "0/c/0/0").read_bytes()
    g = shard // 512
    length = int(np.prod(g)) * 16
    index = data[-length - 4 : -4]
    if google_crc32c.value(index) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("Invalid label index checksum")
    table = np.frombuffer(index, "<u8").reshape(*g, 2)
    out = np.zeros(shard, np.uint8)
    for i, j in np.ndindex(*g):
        start, n = map(int, table[i, j])
        if start == 2**64 - 1:
            continue
        if start + n > len(data) - length - 4:
            raise ValueError("Invalid annotation chunk")
        block = blosc.decompress(data[start : start + n])
        out[i * 512 : (i + 1) * 512, j * 512 : (j + 1) * 512] = np.frombuffer(
            block, "u1"
        ).reshape(512, 512)
    arr = out[: shape[0], : shape[1]]
    if np.any((arr != 0) & (arr != 255)):
        raise ValueError("Expected binary 0/255 labels")
    return arr != 0


def check_canvas(grid_shape, scale, volume_shape, ink_shape, sup_shape):
    expected = tuple(np.asarray(grid_shape) * 20)
    if not (
        np.allclose(scale, [0.05, 0.05], atol=1e-7, rtol=0)
        and expected == ink_shape == sup_shape
        and tuple(volume_shape) == (28, *expected)
    ):
        raise ValueError(
            "Native 20-pixel TIFXYZ lattice and source canvases must agree exactly"
        )


def controls(grid, ij):
    """Control points for a complete tile including the last interpolation cell."""
    origin = np.asarray(ij) * SIZE
    if (
        origin.shape != (2,)
        or np.any(origin < 0)
        or not np.issubdtype(origin.dtype, np.integer)
    ):
        raise ValueError("Expected nonnegative integer tile indices")
    a = origin // 20
    b = (origin + SIZE - 1) // 20 + 2
    q = grid[a[0] : b[0], a[1] : b[1]]
    if q.shape[:2] != tuple(b - a) or not valid_mask(q).all():
        raise ValueError("Missing control points")
    if np.ptp(q, axis=(0, 1)).max() > 210 or any(
        np.linalg.norm(np.diff(q, axis=i), axis=-1).max() > 27 for i in (0, 1)
    ):
        raise ValueError("Excessive surface discontinuity")
    return q.astype(float), origin - a * 20


def sampling_points(q, offset, pixel_center=0.5):
    """Surface samples at the centers of UV pixels in a 20-pixel lattice."""
    yy, xx = (
        np.mgrid[:SIZE, :SIZE] + np.asarray(offset)[:, None, None] + pixel_center
    ) / 20
    center = np.stack(
        [
            map_coordinates(a, [yy, xx], order=1, prefilter=False)
            for a in q.transpose(2, 0, 1)
        ],
        axis=-1,
    )
    dy, dx = np.gradient(center, axis=(0, 1))
    normal = np.cross(dy, dx)
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length < 1e-5):
        raise ValueError("Collapsed surface")
    return center[None] + (PLANES - 13.5)[:, None, None, None] * (normal / length)[None]


def map_controls(q, reg, axial, smooth):
    scaled = q.copy()
    scaled[..., :2] += axial["xy_shift"]
    scaled[..., 2] = scaled[..., 2] * axial["z_scale"] + axial["z_shift"]
    return {
        "identity": q,
        "axial": scaled,
        "affine": project(q, reg["matrix"]),
        "smooth": smooth(q),
    }


def bounds(mapped):
    xyz = np.concatenate([q.reshape(-1, 3) for q in mapped.values()])
    # A convex combination of grid corners, then at most 10.5 voxels
    # along the local unit normal, plus support for trilinear sampling.
    return np.floor(xyz.min(0) - 12).astype(int), np.ceil(xyz.max(0) + 12).astype(int)


def separate(a, b, gap=12):
    return bool(
        np.any(
            (np.asarray(a["lo"]) > np.asarray(b["hi"]) + gap)
            | (np.asarray(b["lo"]) > np.asarray(a["hi"]) + gap)
        )
    )


class Segment:
    """A verified native canvas and historical TIFXYZ, independent of the t2 lattice."""

    def __init__(self, segment):
        self.segment = segment
        src = MANIFEST["segments"][segment]
        self.src = src
        if (
            src["registration"] != "native"
            or src["annotated_on"] != MANIFEST["volume"]
            or "-t2." in src["grid_path"]
        ):
            raise ValueError("Wrong label or geometry version")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(local, src["sha256"], src["sha256"].values()))
        self.grid, meta = load_grid(CACHE / src["grid_path"])
        self.ink, self.supervision = [
            read_labels(CACHE / src["label_path"] / (name + ".zarr"))
            for name in ("inklabels", "supervision")
        ]
        layer = json.loads((CACHE / src["layers_path"] / "0/.zarray").read_text())
        if not (
            layer["chunks"] == [28, 128, 128]
            and layer["dtype"] == "|u1"
            and layer["compressor"] is None
            and layer["order"] == "C"
            and layer["dimension_separator"] == "/"
        ):
            raise ValueError("Unsupported native layer format")
        check_canvas(
            self.grid.shape[:2],
            meta["scale"],
            layer["shape"],
            self.ink.shape,
            self.supervision.shape,
        )
        if (
            np.count_nonzero(self.ink) != src["labelled_px"]
            or np.count_nonzero(self.supervision) != src["supervised_px"]
        ):
            raise ValueError("Label counts differ from catalog")
        self.reg = read_registration(SAMPLE)
        if (self.reg["old_id"], self.reg["new_id"]) != (
            MANIFEST["volume"],
            MANIFEST["target"],
        ):
            raise ValueError("Reconstruction pair differs from annotation manifest")
        self.axial = evaluate(self.reg)[0]
        self.smooth = fit(self.reg)

    def audit(self):
        t2 = local(self.src["superseded_by"] + "x.tif", self.src["newer_grid_x_sha256"])
        with tifffile.TiffFile(t2) as f:
            shape = list(f.pages[0].shape)
        if shape != self.src["newer_grid_shape"] or shape == list(self.grid.shape[:2]):
            raise ValueError("Unexpected replacement grid")
        return {
            "segment": self.segment,
            "grid_shape": list(self.grid.shape[:2]),
            "t2_shape": shape,
            "canvas_shape": list(self.ink.shape),
            "n_ink": int(self.ink.sum()),
            "n_supervised": int(self.supervision.sum()),
            "n_ink_outside_supervision": int(
                np.count_nonzero(self.ink & ~self.supervision)
            ),
        }

    def mapped(self, ij):
        q, offset = controls(self.grid, ij)
        return map_controls(q, self.reg, self.axial, self.smooth), offset

    def candidates(self):
        h, w = np.array(self.supervision.shape) // SIZE
        counts = (
            self.supervision[: h * SIZE, : w * SIZE]
            .reshape(h, SIZE, w, SIZE)
            .sum(axis=(1, 3))
        )
        for ij in np.argwhere(counts >= SIZE * SIZE // 2):
            try:
                mapped, _ = self.mapped(ij)
            except ValueError:
                continue
            lo, hi = bounds(mapped)
            yield {
                "segment": self.segment,
                "tile": ij.tolist(),
                "n_supervised": int(counts[tuple(ij)]),
                "lo": lo.tolist(),
                "hi": hi.tolist(),
            }

    def load(self, ij, methods=METHODS, verify_native=False):
        """Return CT stacks plus raw labels, supervision, and provenance for a tile."""
        ij = tuple(ij)
        mapped, offset = self.mapped(ij)
        lo, hi = bounds(mapped)
        y, x = np.array(ij) * SIZE
        sl = np.s_[y : y + SIZE, x : x + SIZE]
        tile = {
            "ink": self.ink[sl].copy(),
            "supervision": self.supervision[sl].copy(),
            "segment": self.segment,
            "tile": ij,
            "lo": lo,
            "hi": hi,
        }
        for method in methods:
            if method == "native":
                spec = next(
                    (
                        s
                        for s in MANIFEST["tiles"]
                        if s["segment"] == self.segment and tuple(s["tile"]) == ij
                    ),
                    None,
                )
                if spec is None:
                    raise ValueError(
                        'Native reference is pinned for the benchmark tiles only. Use methods=("affine",) elsewhere.'
                    )
                key = self.src["layers_path"] + "0/0/" + "/".join(map(str, ij))
                raw = local(key, spec["layer_sha256"]).read_bytes()
                tile[method] = (
                    np.frombuffer(raw, "u1").reshape(28, SIZE, SIZE)[PLANES].copy()
                )
            else:
                xyz = sampling_points(mapped[method], offset)
                if np.any(xyz < lo) or np.any(xyz > hi):
                    raise ValueError("Sampling outside exclusion box")
                tile[method] = render(self.reg["new_id"], xyz)
        if verify_native:
            xyz = sampling_points(mapped["identity"], offset)
            tile["rerender"] = render(self.reg["old_id"], xyz)
            tile["corner"] = render(
                self.reg["old_id"],
                sampling_points(mapped["identity"], offset, pixel_center=0.0),
            )
        return tile


@lru_cache(maxsize=2)
def volume(ident):
    return Volume(SAMPLE, ident)


def render(ident, xyz):
    values = interpolate(volume(ident), xyz)
    if not np.isfinite(values).all():
        raise ValueError("Invalid sample position")
    return np.rint(values).clip(0, 255).astype("u1")


def select(candidates, count=8):
    """One segment per turn. Pick by supervision, UV distance, then row-major order."""
    chosen = []
    for _ in range(count):
        for segment, options in candidates.items():
            previous = [c["tile"] for c in chosen if c["segment"] == segment]

            def rank(c, previous=previous):
                distance = min(
                    (np.linalg.norm(np.array(c["tile"]) - t) for t in previous),
                    default=0,
                )
                return (distance, c["n_supervised"])

            admissible = (c for c in options if all(separate(c, e) for e in chosen))
            chosen.append(max(admissible, key=rank))
    return chosen


def verify_origin(native, rerender):
    """A fixed renderer check. No fitted corrections enter the predictions."""
    target = native[:, 4:-4, 4:-4].astype(float)
    target -= target.mean()
    # Test all integer translations in a 9 by 9 window using a common support.
    scores = []
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            patch = rerender[:, 4 + dy : SIZE - 4 + dy, 4 + dx : SIZE - 4 + dx]
            scores.append((ncc(target, patch), dy, dx))
    peak, dy, dx = max(scores)
    return {
        "xy_check_ncc": peak,
        "best_dy_dx": [dy, dx],
        "full_stack_ncc": ncc(native, rerender),
        "reversed_depth_ncc": ncc(native, rerender[::-1]),
    }


def filename(segment, ij):
    return f"{segment}-{ij[0]}-{ij[1]}.npz"


def prepare():
    report = []
    options = {}
    folder = CACHE / "tiles"
    folder.mkdir(exist_ok=True, parents=True)
    for ident in MANIFEST["segments"]:
        segment = Segment(ident)
        audit = segment.audit()
        options[ident] = list(segment.candidates())
        audit["n_candidates"] = len(options[ident])
        audit["tiles"] = []
        for i, spec in enumerate(s for s in MANIFEST["tiles"] if s["segment"] == ident):
            tile = segment.load(spec["tile"], verify_native=i == 0)
            if not (
                np.array_equal(tile["lo"], spec["lo"])
                and np.array_equal(tile["hi"], spec["hi"])
                and int(tile["supervision"].sum()) == spec["n_supervised"]
            ):
                raise ValueError("Patch differs from selected bounds or coverage")
            if i == 0:
                audit["source_render_check"] = verify_origin(
                    tile["native"], tile.pop("rerender")
                )
                audit["source_render_check"]["corner_ncc"] = ncc(
                    tile["native"], tile.pop("corner")
                )
            arrays = {k: tile[k] for k in (*METHODS, "ink", "supervision")}
            np.savez(folder / filename(ident, spec["tile"]), **arrays)
            audit["tiles"].append(
                {
                    "tile": spec["tile"],
                    "array_sha256": {k: digest(v) for k, v in arrays.items()},
                    "supervised": int(tile["supervision"].sum()),
                    "positive": int((tile["supervision"] & tile["ink"]).sum()),
                    "ncc_to_native": {
                        k: ncc(tile["native"], tile[k]) for k in METHODS[1:]
                    },
                }
            )
        print(ident, audit["source_render_check"], flush=True)
        report.append(audit)
        del segment
    expected = [
        {k: v for k, v in s.items() if k != "layer_sha256"} for s in MANIFEST["tiles"]
    ]
    if select(options) != expected:
        raise ValueError("Selection differs from pinned sites")
    (OUT / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--example",
        type=Path,
        help="Write one complete training example as NPZ instead of rebuilding all 40 tiles",
    )
    args = p.parse_args()
    if args.example:
        site = MANIFEST["tiles"][0]
        result = Segment(site["segment"]).load(site["tile"])
        np.savez_compressed(args.example, **result)
    else:
        prepare()
