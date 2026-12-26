# SPDX-License-Identifier: MIT
"""Build or verify a local TIFF inference kit. No checkpoint or network required."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "w029"
FILES = (
    "ink_sweep.py",
    "ink_orient.py",
    "sweep_views.py",
    "ink_reference.py",
    "continuous_cpu.py",
    "continuous_blend.py",
    "pair.py",
    "layout.json",
    "test_ink_sweep.py",
    "SWEEP.md",
    "DATA.md",
    "LICENSE",
)
ORIGINS = [[r, c] for r in (3200, 3328, 3456) for c in (6912, 7040, 7168)]
CT = "896ddc96831532b5c030f2dfb9609f96b42c74973f2503e6f993650761e63d18"
SCORES = "59582367fd2c1a5552591d52aa579ec841f32f2cea1acb35022034763066fecf"
EXAMPLE = "7766924ef3de607066365cf24db02f636cc8da6573baced92bfdd7191ea333d5"
# SHA-256 of the little-endian float32 row-major map at [3328,7040] after
# checking each 42-field array against scores.json. No threshold or classes.
CENTER = {
    "cycle": "1e61e3422b7495d31958ef7e96b16f68302ed27ea74476a815312373d3f4c607",
    "diagonal": "0a0356b076a719e8e30d9bcc65375c566fa64966b4602e3e51169af4fbf93441",
    "full": "ab482180e687a4d25e7d52a465ebf7dd5d5b72722bdbe39c03c0d723e24b5b72",
    "mirror": "abac2bb6672f855b179ee937c43431b2e91a41c5ec1eca78fd113bf53b76d350",
    "pair": "4671be6960b02cadcc78fc722b0300226d242c5fa5bc54c72c02b8431b9c4ec1",
    "reverse": "b44d72fc7e16d79ea8a3cb52b5add7f20d0177be4730c16be87e58c45df231eb",
    "rotations": "04b264b67524d321740cebd516c3d5d03516225a56a653d760df84108acfd0a4",
    "single": "e6b95941aacb81d49f46d3cc833191da6a54fe940e5bbca358dd6cb68a20abca",
    "weave": "7b874d86eb63082ba708dd906b3606c1e432467357f3d876d6f13c42aaaba2e1",
}


def digest(data):
    return sha256(data).hexdigest()


def checked(data, expected):
    if digest(data) != expected:
        raise ValueError("Unexpected SHA-256, expected " + expected)
    return data


def mosaic(path, record):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {"ct", "origins", "valid"}:
            raise ValueError("Expected the CT-only archive produced by w029_ct.py")
        ct, origins, valid = f["ct"], f["origins"], f["valid"]
    if (
        ct.shape != (42, 21, 128, 128)
        or ct.dtype != np.uint8
        or origins.dtype != np.dtype("<i8")
        or origins.tolist() != record["origins"]
        or valid.dtype != bool
        or not np.array_equal(ct[:, 2:19].any(axis=1), valid)
        or int(valid.sum()) != record["signal"]
    ):
        raise ValueError("Unexpected CT stack, support or field order")
    checked(ct, record["ct"])
    checked(valid, record["valid"])
    indices = [record["origins"].index(o) for o in ORIGINS]
    blocks = ct[indices].reshape(3, 3, 21, 128, 128)
    return blocks.transpose(2, 0, 3, 1, 4).reshape(21, 384, 384)


def materials(ct, archived=None):
    record = json.loads(checked((ROOT / "ct.json").read_bytes(), CT))
    scores = json.loads(checked((ROOT / "scores.json").read_bytes(), SCORES))
    if scores["source"] != CT or scores["maps"].keys() != CENTER.keys():
        raise ValueError("Inconsistent score reference")
    if ct is not None:
        a = mosaic(ct, record)
    else:
        if archived is None:
            raise ValueError("Supply --ct to assemble the example")
        with (
            ZipFile(archived) as z,
            tifffile.TiffFile(BytesIO(z.read("example.tif")), is_ome=False) as tf,
        ):
            if len(tf.pages) != 21:
                raise ValueError("Wrong example page count")
            a = np.stack([page.asarray() for page in tf.pages])
    if a.shape != (21, 384, 384) or a.dtype != np.uint8:
        raise ValueError("Invalid example")
    checked(np.ascontiguousarray(a), EXAMPLE)
    out = BytesIO()
    tifffile.imwrite(
        out, a, photometric="minisblack", byteorder="<", metadata=None, software=False
    )
    files = {name: (HERE / name).read_bytes() for name in FILES}
    files["example.tif"] = out.getvalue()
    info = {
        "sample": "PHerc1667",
        "segment": "20251212185248-w029_20251212185248662_flatboi",
        "volume": "20251217075048",
        "xy_level": 2,
        "step_um": 9.596,
        "origins_rc": ORIGINS,
        "shape_zyx": list(a.shape),
        "array_sha256": EXAMPLE,
        "ct_json_sha256": CT,
        "scores_json_sha256": SCORES,
        "center_origin_rc": ORIGINS[4],
        "center_roi": [128, 128, 128, 128],
        "center_score_sha256": CENTER,
        "reference": "CPU, batch 1. SHA-256 of decoded C-order little-endian float32.",
        "credit": "Vesuvius Challenge data, CC BY-NC 4.0. See DATA.md and SWEEP.md.",
    }
    files["example.json"] = (json.dumps(info, sort_keys=True, indent=2) + "\n").encode()
    files["SHA256SUMS"] = "".join(
        f"{digest(blob)}  {name}\n" for name, blob in sorted(files.items())
    ).encode("ascii")
    return files


def build(files):
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ct", type=Path, help="CT-only npz from w029_ct.py, required to build"
    )
    p.add_argument("--out", type=Path, default=ROOT / "sweep.zip")
    p.add_argument(
        "--verify", action="store_true", help="check the archive without writing"
    )
    args = p.parse_args()
    if not args.verify and args.ct is None:
        p.error("Supply --ct to build, or --verify to check the published kit")
    files = materials(args.ct, args.out if args.verify else None)
    if args.verify:
        blob = args.out.read_bytes()
        with ZipFile(BytesIO(blob)) as z:
            if z.namelist() != sorted(files) or any(
                z.read(k) != v for k, v in files.items()
            ):
                p.error("Unexpected archive members or contents")
    else:
        blob = build(files)
        with args.out.open("xb") as f:
            f.write(blob)
    print(f"{len(files)} files  {len(blob)} bytes  sha256 {digest(blob)}")


if __name__ == "__main__":
    main()
