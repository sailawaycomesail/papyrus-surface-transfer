"""Rebuild or verify the offline PHerc0841 depth comparison, using only local inputs."""

import argparse
import json
import math
import zlib
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "bridge"
SITES = {
    "A": ("20260220213127", (640, 3328)),
    "B": ("20260220214732", (640, 2048)),
    "C": ("20260221022814", (256, 2432)),
}
MODES = ("bicubic", "linear")
STACKS = ("reference", "unflipped", "flipped", "target", "centered")
SPECS = {k: ((21, 128, 128), "|u1") for k in STACKS}
SPECS.update(xyz=((128, 128, 3), "<f8"), normal=((128, 128, 3), "<f4"))
PINS = {
    "A-bicubic": "ae2b635d64e3ef3ff1bf251d55230bbddde5a606ea6ed128a7a9bb4feb75c4ab",
    "A-linear": "ef36b35d4d5bbafe820735ba6db01fe43e2132d368413a428ac9239f4847f34a",
    "B-bicubic": "02daf3cfc2869a4b30ca25d64bc4e14e93d80d2c8b788ffe52200f1e8e7c75e2",
    "B-linear": "19b82f33e6d0d8208e2d5209aff19742f0d13280c5fd159c600f65c54e22ee4c",
    "C-bicubic": "68de5638e0d34ec0bc07839dd8e5756c0a97a62e88677f417621e2cd3aece0f1",
    "C-linear": "4dec4fbca34097831f864bca81f210d7220a5b9ee5ea5bcd46b2457a8388d2c8",
}


def digest(data):
    return sha256(data).hexdigest()


def planes():
    """Depth recipes in micrometres and zero-based layer indices."""
    return [
        {
            "j": j,
            "fine_inclusive": [13 + 4 * j, 16 + 4 * j],
            "native": 1 + 4 * j,
            "study_um": (8 * j - 79) * 2403 / 2000,
            "centered_um": (j - 10) * 9612 / 1000,
        }
        for j in range(21)
    ]


def load(file, pin):
    raw = file.read_bytes()
    if digest(raw) != pin:
        raise ValueError(f"Input hash mismatch for {file.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(SPECS):
            raise ValueError(f"Unexpected arrays in {file.name}")
        data = {k: archive[k] for k in SPECS}
    for k, (shape, dtype) in SPECS.items():
        a = data[k]
        if a.shape != shape or a.dtype.str != dtype:
            raise ValueError(f"Expected {k} {shape} {dtype} in {file.name}")
    p, n = data["xyz"], data["normal"].astype(np.float64)
    if not np.all(abs(np.linalg.norm(n, axis=2) - 1) < 1e-5):
        raise ValueError(f"Missing or invalid unit normal in {file.name}")
    for sign in (-1, 1):
        end = p + sign * n * (40.5 * 2.403 / 9.366)
        if not ((end >= 0) & (end < [7702, 7702, 19399])).all():
            raise ValueError(f"Nonfinite or out-of-volume donor ray in {file.name}")
    return data


def pearson(a, b):
    """Pearson r from integer sufficient statistics for aligned byte arrays."""
    x, y = a.ravel().astype(np.int64), b.ravel().astype(np.int64)
    n, sx, sy = x.size, int(x.sum()), int(y.sum())
    var = (n * int(x @ x) - sx * sx) * (n * int(y @ y) - sy * sy)
    if not var:
        return None
    return round((n * int(x @ y) - sx * sy) / math.sqrt(var), 10)


def summarize(data):
    result = {}
    for key in STACKS:
        a = data[key]
        error = np.abs(a.astype(np.int16) - data["target"])
        result[key] = {
            "r_reference": pearson(a, data["reference"]),
            "mae_target": round(float(error.mean()), 10),
            "changed_target": int(np.count_nonzero(error)),
            "max_target": int(error.max()),
        }
    return result


def encode(data, base):
    """Modulo-256 byte residuals. The second mode uses the entire decoded first mode."""
    parts = []
    for k in SPECS:
        a = np.frombuffer(data[k].tobytes(), np.uint8)
        if base is not None:
            a = a - np.frombuffer(base[k].tobytes(), np.uint8)
        elif k in ("target", "centered"):
            a = a - data["flipped"].ravel()
        parts.append(a.tobytes())
    return b64encode(zlib.compress(b"".join(parts), level=9)).decode("ascii")


def build(folder, pins):
    """Build from exactly six pinned local archives. No network or CT source needed."""
    fields = {}
    packets = []
    offset = 0
    for site, (segment, origin) in SITES.items():
        base = None
        for mode in MODES:
            key = f"{site}-{mode}"
            data = load(folder / f"{key}.npz", pins[key])
            if base is not None and not np.array_equal(
                data["reference"], base["reference"]
            ):
                raise ValueError(f"Different reference across modes for {site}")
            encoded = encode(data, base)
            fields[key] = {
                "segment": segment,
                "base": f"{site}-bicubic" if base is not None else None,
                "origin_rc": origin,
                "archive_sha256": pins[key],
                "array_sha256": {k: digest(v.tobytes()) for k, v in data.items()},
                "summary": summarize(data),
                "base64_slice": [offset, offset + len(encoded)],
            }
            base = data
            packets.append(encoded)
            offset += len(encoded)
    model = {
        "sample": "PHerc0841",
        "donor": "20250821151531",
        "fine": "20260319124803",
        "donor_voxel_um": 9.366,
        "fine_voxel_um": 2.403,
        "fields": fields,
        "planes": planes(),
        "specs": SPECS,
        "order": list(SPECS),
        "axes": "CT plane,row,column. Geometry row,column,XYZ in global donor voxels. Flipped normal increases study depth.",
        "encoding": "Base64(zlib) slices, C-order arrays. For null base, add flipped bytes to target and centered. Otherwise add the entire decoded base record. All addition is bytewise modulo 256.",
        "credit": "Vesuvius Challenge and contributors. CC BY-NC 4.0. Regridded and pooled CT derivatives. See DATA.md.",
    }
    page = (HERE / "bridge.html.in").read_text("utf-8")
    for marker, value in (
        (
            "@@MODEL@@",
            json.dumps(
                model, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        ),
        ("@@PAYLOAD@@", "".join(packets)),
        ("@@APP@@", (HERE / "bridge_app.js").read_text("utf-8")),
    ):
        if page.count(marker) != 1:
            raise ValueError(f"Template must include {marker} once")
        page = page.replace(marker, value)
    html = page.encode("utf-8")
    receipt = {**model, "html_bytes": len(html), "html_sha256": digest(html)}
    return {
        "view.html": html,
        "view.json": (
            json.dumps(receipt, sort_keys=True, allow_nan=False, indent=2) + "\n"
        ).encode(),
    }


def write_or_verify(files, output=None):
    if output is None:
        for name, blob in files.items():
            if (ROOT / name).read_bytes() != blob:
                raise ValueError(f"{name} differs from local rebuild")
    else:
        output.mkdir()
        for name, blob in files.items():
            with (output / name).open("xb") as f:
                f.write(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild both published files in memory and compare exact bytes.",
    )
    group.add_argument(
        "--output",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Write view.html and view.json to a new directory.",
    )
    args = parser.parse_args()
    try:
        files = build(ROOT / "view-data", PINS)
        write_or_verify(files, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    for name, blob in files.items():
        print("verified" if args.verify else "wrote", name, len(blob), digest(blob))


if __name__ == "__main__":
    main()
