"""Rebuild the PHerc0009B correspondence field with Villa 54e1f07.

From the project root, see CANVAS_VILLA.md for the pinned Linux CPU setup.
Code and tests by OpenAI Codex agents. Geometry by Vesuvius Challenge
contributors, CC BY-NC 4.0. See DATA.md and LICENSE.
"""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
STEM = (
    "PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/"
    "mesh/20250919125754-on-20250820154339-2.401um"
)
# Source and target in that order. Sizes bound each read independently.
MESHES = [(STEM + ".tifxyz", 412, 5_204_006), (STEM + "-t2.tifxyz", 313, 401_552)]
MANIFEST = "b708cb253b5ddf0869f6917951dc8b95abb6485285ee9d81d09207e845bbe75d"
ARRAYS = "7daac94823b42f138432c6cb53b6c8340ad04b54ddd2b08c9f1cc4b25c3a4dce"
PIN = "54e1f07ad8097953035351f4b1db834ee1d59c99"


def check(test, message):
    if not test:
        raise ValueError(message)


def verified_meshes(cache, fetch=False):
    """Check eight specific geometry objects. Never request imagery or annotations."""
    raw = Path("results/nine/sources.json").read_bytes()
    check(sha256(raw).hexdigest() == MANIFEST, "Unexpected sources.json")
    expected = json.loads(raw)
    for folder, metadata_size, grid_size in MESHES:
        for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
            key = folder + "/" + name
            size = metadata_size if name == "meta.json" else grid_size
            path = cache / key
            missing = not path.exists()
            if missing and not fetch:
                raise FileNotFoundError(f"Missing {path}. See --fetch for a new cache.")
            if missing:
                with urlopen(BASE + key, timeout=90) as response:
                    data = response.read(size + 1)
            else:
                check(
                    path.is_file() and path.stat().st_size == size,
                    f"Wrong size for {key}",
                )
                data = path.read_bytes()
            check(
                len(data) == size and sha256(data).hexdigest() == expected[key],
                f"Unexpected bytes for {key}",
            )
            if missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(data)
    return tuple(cache / item[0] for item in MESHES)


def verify_python():
    """Reject a different Python implementation. Use the pinned native build as well."""
    from vc_reader import resident, tifxyz
    from vesuvius.tifxyz_label_transfer import core, io as transfer_io, native

    expected = {
        core: "fbdacc264ae0e6d49b7aca3e937ca1055eba146db914add9d4fc9f01be5b7137",
        transfer_io: "d7a4ed1d50c1b8fc46df2acf1f24e6ca14dd59502dd5a58c3b823b64fd647c34",
        native: "22fa8e1ed24dfc82b18bbddc6d1933ba5583485a422ffbad5e4e53c7fba321a3",
        resident: "4535cd65b176c05860d9399a91d648b2b7b017cc7295f4e49a4a0d43ba01c53b",
        tifxyz: "d795493136b27066365f65806c5277285361599a876d877e7069ac85b4c84a25",
    }
    for module, digest in expected.items():
        check(
            sha256(Path(module.__file__).read_bytes()).hexdigest() == digest,
            f"Use the stock Python source for {module.__name__} at {PIN}",
        )


def array_digest(data):
    """Hash the decoded field independently of ZIP metadata and compression."""
    h = sha256()
    for key in sorted(data):
        a = np.asarray(data[key])
        h.update(f"{key} {a.dtype.str} {a.shape}\n".encode("ascii"))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def build(old, replacement):
    from vesuvius.tifxyz_label_transfer.core import (
        SurfaceMapper,
        automatic_max_distance,
    )
    from vesuvius.tifxyz_label_transfer.io import load_surface

    # These releases have XYZ and metadata only. Ignore any unrelated local masks.
    with (
        load_surface(old, use_mask=False) as src,
        load_surface(replacement, use_mask=False) as dst,
    ):
        radius = automatic_max_distance(dst)
        mapper = SurfaceMapper(
            src, nearest_vertices=8, vertex_index="kdtree", index_max_distance=radius
        )
        rows, cols, distance, valid = mapper.build_target_uv_map(
            dst, max_distance=radius, query_batch_size=8192, workers=2
        )
        return {
            "rows": rows,
            "cols": cols,
            "valid": valid,
            "distance": distance,
            "source_stored": src.shape,
            "target_stored": dst.shape,
            "source_full": src.full_resolution_shape,
            "target_full": dst.full_resolution_shape,
            "max_distance": radius,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, required=True, help="root containing PHerc0009B/"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="fetch missing geometry only, up to 16,817,399 payload bytes",
    )
    p.add_argument("--output", type=Path, required=True, help="new .npz path")
    args = p.parse_args()
    check(
        not args.output.exists() and args.output.suffix == ".npz", "Use a new .npz file"
    )
    verify_python()
    data = build(*verified_meshes(args.cache, args.fetch))
    digest = array_digest(data)
    check(digest == ARRAYS, f"Decoded field differs from the reference ({digest})")
    stream = io.BytesIO()
    np.savez_compressed(stream, **data)
    blob = stream.getvalue()
    with args.output.open("xb") as f:
        f.write(blob)
    print(
        json.dumps(
            {
                "villa": PIN,
                "arrays_sha256": digest,
                "npz_sha256": sha256(blob).hexdigest(),
                "accepted": int(data["valid"].sum()),
                "radius": data["max_distance"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
