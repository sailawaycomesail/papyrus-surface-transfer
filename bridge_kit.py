"""Build the offline Villa alignment kits from the local CT crops and CLI TIFFs."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import tifffile

from bridge_cli import numbered
from bridge_volume import CASES, COMMIT, MODES, SELECT, digest, load, read, require

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "bridge"
SHARED = (
    "bridge.py",
    "bridge_cli.py",
    "bridge_depth.py",
    "bridge_volume.py",
    "test_bridge_depth.py",
    "BRIDGE_START.md",
    "LICENSE",
    "DATA.md",
)


def materials(folder, renders, site):
    m, _, _ = load(folder)
    require(site == m["site"], "Wrong crop")
    data = {k: (HERE / k).read_bytes() for k in SHARED}

    def add(key, blob):
        data[site + "/" + key] = blob

    for k in (
        "crop.json",
        "reference.tif",
        "surface.tifxyz/meta.json",
        "surface.tifxyz/x.tif",
        "surface.tifxyz/y.tif",
        "surface.tifxyz/z.tif",
        "crop.zarr/.zgroup",
        "crop.zarr/.zattrs",
        "crop.zarr/0/.zattrs",
        "crop.zarr/0/.zarray",
    ):
        add(k, (folder / k).read_bytes())
    for idx in np.ndindex(*[(v + 63) // 64 for v in m["donor_shape_zyx"]]):
        k = "crop.zarr/0/" + ".".join(map(str, idx))
        add(k, (folder / k).read_bytes())
    report = read(ROOT / "cli.json")["comparisons"]
    tests = {}
    for mode in MODES:
        key = f"{site}-{mode}-unflipped"
        dense = numbered(renders / key, 82, (128, 128))
        require(digest(dense) == report[key]["sha256"], "Different renderer result")
        matched = dense[81 - SELECT]
        with np.load(
            ROOT / "view-data" / f"{site}-{mode}.npz", allow_pickle=False
        ) as f:
            require(
                np.array_equal(matched, f["flipped"]),
                "Reversing selected indices did not match",
            )
        tests[mode] = {"source": digest(dense), "aligned": digest(matched)}
        if mode == "bicubic":
            stream = BytesIO()
            tifffile.imwrite(stream, dense, metadata=None, photometric="minisblack")
            add("source.tif", stream.getvalue())
    record = {
        "site": site,
        "villa": COMMIT,
        "scores": tests,
        "files": {
            k: sha256(data[site + "/" + k]).hexdigest()
            for k in ("reference.tif", "crop.json", "source.tif")
        },
    }
    add("example.json", (json.dumps(record, sort_keys=True, indent=2) + "\n").encode())
    data["SHA256SUMS"] = "".join(
        sha256(blob).hexdigest() + "  " + k + "\n" for k, blob in sorted(data.items())
    ).encode()
    return data


def bundle(data):
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for k, blob in sorted(data.items()):
            info = ZipInfo(k)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, blob, compress_type=ZIP_DEFLATED, compresslevel=6)
    return stream.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("renders", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out:
        a.out.mkdir(parents=True)
    for site in CASES:
        data = materials(a.cases / site, a.renders, site)
        name = f"kit-{site}.zip"
        if a.out:
            (a.out / name).write_bytes(bundle(data))
        else:
            with ZipFile(ROOT / name) as z:
                require(
                    len(z.namelist()) == len(data)
                    and set(z.namelist()) == set(data)
                    and all(z.read(k) == b for k, b in data.items()),
                    "Kit contents differ",
                )
        print(
            name,
            len(data),
            "files",
            sum(len(v) for v in data.values()),
            "unpacked bytes",
        )


if __name__ == "__main__":
    main()
