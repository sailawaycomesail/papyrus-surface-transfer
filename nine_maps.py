"""Rebuild or verify the PHerc0009B detector TIFF mosaics offline."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
import tifffile

from continuous_blend import encode

ROOT = Path(__file__).resolve().parent / "results" / "nine"
CANVAS = (6340, 5130)
SIDE = 128
ORDER = (
    "reference",
    "previous",
    "unchanged",
    "axial",
    "native",
    "wide",
    "smooth",
    "guard",
    "raw",
)
METHODS = ("reference", "guard", "unchanged", "axial")
PINS = {
    "study.json": "9928ef0e237f0765bed124bf92e17a17f63f28308ec1d48ef21d37d9e43d92b2",
    "scores.json": "868ab83d9c7242555da2915fd339f481ce63e7f27f9a1977854d67ff7de328c9",
    "scores.npz": "a83db13691e27fd8a363bb88ec388f212a48f10785f653e0f7ce8767ac71098b",
    "overlap.json": "d3751401eaf8ed5df0b0e8c5a83c67e21942538da9617e101f269ed0a3ac5f84",
    "overlap.npz": "0786a5448ffd1fa8dc34a35afecdeb198c9992cdee0887abf91098a8f1c9ef3a",
    "regions.json": "f5fec8cabea431a446d106dd4a61ad45eeea442e910ddc6b6d3adc8c7654535b",
}
DATA_SHA = "46033288992793df0a914ac6ad17c8f0f942de45466ec03d9c9f23aa03653a88"
ARCHIVE_SHA = "74e937737ca9794d6a51eac0797ed42a5e84eca4da78bc258630b9249b2057de"
GUIDE = """PHerc0009B   |   Segment 20250919125754   |   Model response maps

Open area-1/overlap-guard.tif and valid-guard.tif together. Use the full
0 to 255 grayscale range for all score images. Higher means a stronger
detector response. These uncalibrated scores do not establish ink or text.
These UV crops use the global offsets below for placement on the canvas.

isolated-*   One prediction per 128 x 128 field, the fixed study setting.
overlap-*    Exploratory stride-64 blend of complete 128 x 128 windows.
             The normalized separable Hann weights have a floor of 0.001.
valid-*      255 = supported, 0 = omit, shared by both settings per method.
contexts     Available overlap windows, 1 to 4, or 0 for absent fields.
             Use zero contexts wherever the chosen method is invalid.

reference    Pooled published level-2 surface volume on 20250820154339.
             Its support marks supplied field coverage only.
guard        Smooth registration and locally checked directions.
unchanged    Previous coordinates used directly in December CT.
axial        Constant X,Y shift and linear Z correction.
The last three use December reconstruction 20261223152530. Their masks
exclude centers failing the geometric check. When comparing methods use
the intersection of their masks. Zero score bytes also occur by design
outside support. Model inputs can include neighboring masked rays.

Scores are multiplied by 255 in float32 and truncated to uint8. The three
area folders use full rectangles around the study regions, including
pixels outside validation. No annotation masks are applied here.
Rows go down and columns go right. Add the zero-based area origin to a
local row and column for the global 6340 x 5130 level-2 address. For the
December guard grid use (global index + 0.5) / 5 along each control axis.
Villa's default raster may use a different phase. No image was resampled.

"""
MODEL = "https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Changed source " + path.name)
    return raw


def load(root):
    """Decode only model outputs, context counts and the per-field ray masks."""

    def source(name):
        return pinned(root / name, PINS[name])

    study, fixed, overlap, regions = (
        json.loads(source(k + ".json"))
        for k in ("study", "scores", "overlap", "regions")
    )
    require(
        all(x["order"] == list(ORDER) for x in (study, fixed, overlap, regions))
        and fixed["study"] == PINS["study.json"]
        and fixed["empty"] == []
        and overlap["stride"] == 64,
        "Different study alignment",
    )
    origins = []
    gates = []
    for item in study["fields"]:
        r, c = item["origin"]
        require(
            item["file"] == f"fields/r{r}-c{c}.npz"
            and 0 <= r <= CANVAS[0] - SIDE
            and 0 <= c <= CANVAS[1] - SIDE
            and r % SIDE == c % SIDE == 0,
            "Bad field address",
        )
        raw = pinned(root / item["file"], item["sha256"])
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            valid = z["valid"]
        require(
            valid.dtype == bool
            and valid.shape == (len(ORDER), SIDE, SIDE)
            and sha256(valid.tobytes()).hexdigest() == item["valid"]
            and valid[0].all(),
            "Different ray mask",
        )
        origins.append((r, c))
        gates.append(valid)
    require(len(set(origins)) == len(origins) == 78, "Missing or duplicated field")
    valid = np.stack(gates)
    maps = {}
    for mode, name, info in (
        ("isolated", "scores", fixed),
        ("overlap", "overlap", overlap),
    ):
        with np.load(BytesIO(source(name + ".npz")), allow_pickle=False) as z:
            a = z["scores"]
            if mode == "overlap":
                counts = z["count"]
        require(
            a.shape == valid.shape
            and a.dtype == "<f4"
            and sha256(np.ascontiguousarray(a)).hexdigest() == info["scores"]
            and np.isfinite(a).all()
            and 0 <= a.min() <= a.max() <= 1,
            "Invalid score tensor",
        )
        maps[mode] = encode(a)
    require(
        counts.shape == valid[:, 0].shape
        and counts.dtype == np.uint8
        and sha256(np.ascontiguousarray(counts)).hexdigest() == overlap["count"]
        and 1 <= counts.min() <= counts.max() <= 4
        and not a[~valid].any(),
        "Unexpected overlap masks or counts",
    )
    # Recount using the recorded whole-window footprints, independent of the blend.
    boxes = [w["origin"] for w in overlap["windows"]]
    tally = np.zeros(CANVAS, "u1")
    for r, c in boxes:
        tally[r : r + SIDE, c : c + SIDE] += 1
    require(
        all(
            np.array_equal(tally[r : r + SIDE, c : c + SIDE], n)
            for (r, c), n in zip(origins, counts, strict=True)
        )
        and int(tally.sum()) == int(counts.sum()),
        "Context footprint mismatch",
    )
    return (
        regions["bounds_rc"],
        fixed["checkpoint"],
        len(boxes),
        origins,
        valid,
        counts,
        maps,
    )


def mosaic(bounds, origins, valid, counts, maps):
    """Copy half-open intersections without interpolation or any annotation mask."""
    (a, b), (c, d) = bounds
    require(0 <= a < b <= CANVAS[0] and 0 <= c < d <= CANVAS[1], "Bad area bounds")
    shape = (b - a, d - c)
    result = {"contexts": np.zeros(shape, "u1")}
    for method in METHODS:
        for prefix in ("valid", *maps):
            result[f"{prefix}-{method}"] = np.zeros(shape, "u1")
    coverage = result["contexts"]
    used = []
    for k, (r, s) in enumerate(origins):
        u, v = max(a, r), max(c, s)
        y, x = min(b, r + SIDE), min(d, s + SIDE)
        if y <= u or x <= v:
            continue
        dst = np.s_[u - a : y - a, v - c : x - c]
        src = np.s_[u - r : y - r, v - s : x - s]
        require(
            not coverage[dst].any() and counts[k][src].all(),
            "Duplicate or uncovered field",
        )
        coverage[dst] = counts[k][src]
        used.append([r, s])
        for method in METHODS:
            i = ORDER.index(method)
            gate = valid[k, i][src]
            result["valid-" + method][dst] = gate.astype("u1") * 255
            for mode, data in maps.items():
                result[f"{mode}-{method}"][dst] = np.where(gate, data[k, i][src], 0)
    require(
        used and np.array_equal(coverage > 0, result["valid-reference"] > 0),
        "Bad field coverage",
    )
    meta = {
        "bounds_rc": bounds,
        "origin_rc": [a, c],
        "shape_rc": list(shape),
        "first_control_rc": [(a + 0.5) / 5, (c + 0.5) / 5],
        "field_origins_rc": used,
        "count_histogram_0_to_4": np.bincount(coverage.ravel(), minlength=5).tolist(),
        "valid_pixels": {
            k: int(np.count_nonzero(result["valid-" + k])) for k in METHODS
        },
    }
    return result, meta


def tiff(name, a, meta):
    """Keep coordinates attached even when a single TIFF leaves its folder."""
    desc = {
        "sample": "PHerc0009B",
        "segment": "20250919125754",
        "map": name,
        "axes": "YX",
        "origin_rc": meta["origin_rc"],
        "shape_rc": meta["shape_rc"],
        "canvas_rc": CANVAS,
        "control_rc": "(origin_rc + local_rc + 0.5) / 5",
    }
    f = BytesIO()
    tifffile.imwrite(
        f,
        a,
        photometric="minisblack",
        metadata=None,
        software=False,
        byteorder="<",
        description=json.dumps(desc, sort_keys=True),
    )
    raw = f.getvalue()
    decoded = tifffile.imread(BytesIO(raw))
    require(decoded.dtype == np.uint8 and np.array_equal(a, decoded), "TIFF changed")
    return raw


def build(root=ROOT):
    bounds, checkpoint, windows, *data = load(root)
    files = {"DATA.md": pinned(root.parents[1] / "DATA.md", DATA_SHA)}
    info = {
        "sample": "PHerc0009B",
        "segment": "20250919125754",
        "source": "Vesuvius Challenge and segmentation contributors, https://scrollprize.org/data",
        "license": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
        "changes": "Rectangular UV mosaics of fixed and overlapping detector scores with separate ray masks. See README.txt.",
        "model": MODEL,
        "checkpoint_sha256": checkpoint,
        "inputs_sha256": PINS,
        "inputs_relative_to": "results/nine/",
        "overlap_windows": windows,
        "reference_volume": "20250820154339",
        "previous_volume": "20250521125136",
        "december_volume": "20261223152530",
        "canvas_rc": CANVAS,
        "nominal_pitch_um": 9.604,
        "bounds": "Zero-based half-open row and column intervals",
        "global_rc": "origin_rc + local_rc",
        "control_rc": "(global_rc + 0.5) / 5",
        "fine_pixel_index_rc": "4 * global_rc + 1.5",
        "score": "uint8(float32(score) * float32(255)) at valid centers, else 0",
        "valid": "255 where supported, else 0. One mask per method for both modes.",
        "contexts": "Number of complete overlap windows before method-specific masking. Isolated has one per valid center.",
        "areas": {},
    }
    guide = GUIDE
    for index, area in enumerate(bounds, 1):
        folder = f"area-{index}"
        rasters, meta = mosaic(area, *data)
        info["areas"][folder] = meta
        guide += f"{folder}    origin {meta['origin_rc']}    shape {meta['shape_rc']}    row, column\n"
        for name, value in rasters.items():
            files[f"{folder}/{name}.tif"] = tiff(name, value, meta)
    guide += "\nModel by ScrollPrize, ink_9um hybrid seed 42, step 75000\n" + MODEL
    guide += (
        "\nDerived from Vesuvius Challenge data under CC BY-NC 4.0. Keep DATA.md.\n"
    )
    files["README.txt"] = guide.encode()
    info["files"] = {k: sha256(raw).hexdigest() for k, raw in files.items()}
    files["manifest.json"] = (
        json.dumps(info, indent=2, sort_keys=True) + "\n"
    ).encode()
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        for key, raw in sorted(files.items()):
            member = ZipInfo(key, (2026, 12, 25, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            member.compress_type = ZIP_DEFLATED
            z.writestr(member, raw, compresslevel=6)
    return buf.getvalue()


def check(raw):
    require(sha256(raw).hexdigest() == ARCHIVE_SHA, "Different maps ZIP")
    with ZipFile(BytesIO(raw)) as z:
        files = json.loads(z.read("manifest.json"))["files"]
        require(
            not z.comment
            and z.namelist() == sorted([*files, "manifest.json"])
            and all(
                not x.is_dir() and not x.extra and not x.comment for x in z.infolist()
            )
            and all(sha256(z.read(k)).hexdigest() == h for k, h in files.items()),
            "Invalid ZIP manifest or members",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild and compare the released ZIP (default)",
    )
    g.add_argument("--out", type=Path, help="Write an identical ZIP to a new file")
    a = p.parse_args()
    try:
        raw = build()
        check(raw)
        if a.out is None:
            require((ROOT / "maps.zip").read_bytes() == raw, "Released ZIP differs")
        else:
            with a.out.open("xb") as f:
                f.write(raw)
        print("Verified three PHerc0009B mosaics", ARCHIVE_SHA)
    except (KeyError, ValueError, OSError, BadZipFile) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
