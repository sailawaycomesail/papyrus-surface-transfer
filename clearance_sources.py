# SPDX-License-Identifier: MIT
"""Pinned PHerc1667 geometry and supervision presence, never class values or CT."""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import numpy as np
import requests
import tifffile
from numcodecs import blosc

from nine_labels import boolean, dimensions, parts, require

ROOT = Path(__file__).resolve().parent / "results/clearance/audit"
CASES = ("w023", "w028", "w031")
SURFACES = ("w013", "w018", "w023", "w028", "w029", "w031")
KINDS = ("validation", "supervision")
PITCH = 2.399
PINS = {
    "summary.json": "8e1852e3ba40fc9e7ad03ea654fd9101379bf1429ddb25e1a0dad143da5f52f6",
    "controls.npz": "0c47a4b294a9e45c1de0bde53879e04593c190d1097da21fedfe62f42baace49",
    "training.json": "0e4ba490a5b3c6bf5782227d72cd36988c87bd94cd6caa595241435cd5f00f6e",
    "sources.json": "1f84da27d1f65d26353e9cf985ec7807123f8d68c3f94155e2ec3a0d2bfdeaa3",
    "september.npz": "fb0863a94432e795008c72159b12d4e7f79bcf1b7b6a418cc56d352a613d9c88",
    "masks.npz": "38378f68e4e23de88dd60811f320b2877c4e68e85fb942182b1bc61778bc2879",
    "fields.json": "855b74ae2723917f1d97fb727b5ad630c43d72307ddee20649c44cda1001af92",
    "witnesses.json": "ab669aa384c9b8fdf3676220a8b02e4c83a1bbc1cbf3ee61e2160689a0f73f91",
}


def checked(data, expected, what):
    require(sha256(data).hexdigest() == expected, "SHA-256 mismatch for " + what)
    return data


def released(name):
    return checked((ROOT / name).read_bytes(), PINS[name], name)


def validate_ledger(train):
    """One common all-zero object plus sparse exceptions covers the entire lattice."""
    h, w = train["shape"]
    require(
        train["all"] == math.ceil(h / 128) * math.ceil(w / 128), "Incomplete listing"
    )
    prior = (-1, -1)
    for r, c, xet in train["potential"]:
        require(
            0 <= r < h and 0 <= c < w and not (r % 128 or c % 128) and (r, c) > prior,
            "Invalid historical tile",
        )
        require(
            len(bytes.fromhex(xet)) == 32 and xet != train["zero_xet"],
            "Unexpected Xet ID",
        )
        prior = r, c


@lru_cache(maxsize=1)
def sources():
    manifest = json.loads(released("sources.json"))
    rows = manifest["surfaces"]
    require(
        manifest["sample"] == "PHerc1667"
        and manifest["volume"] == "20251217075048"
        and manifest["voxel_um"] == PITCH
        and tuple(sorted(rows)) == SURFACES,
        "Wrong frame",
    )
    for q, row in rows.items():
        train = row["training"]
        validate_ledger(train)
        s = row["surface"]
        require(
            q in row["segment"]
            and row["segment"] in row["grid"]["url"]
            and row["segment"] in s["url"]
            and row["grid"]["url"].endswith("-on-20251217075048-2.399um.tifxyz/")
            and s["url"].endswith("volume-20251217075048.zarr/"),
            "Frame mismatch",
        )
        require(
            s["shape"] == [109, *train["shape"]]
            and s["axes"] == ["z", "y", "x"]
            and s["slice_step"] == 1
            and s["transform"]
            == [
                {"scale": [2.399, 9.596, 9.596], "type": "scale"},
                {"translation": [0.0, 0.0, 0.0], "type": "translation"},
            ]
            and np.allclose(row["grid"]["scale"], [0.05, 0.05], rtol=0, atol=1e-9),
            "Unexpected geometry",
        )
    return rows


def _unpack(header, raw, shape):
    require(list(dimensions(header)[0]) == shape, "Mismatched September canvas")
    out = {}
    for (y, x), block in parts(header, raw):
        tile = boolean(block)
        for r in range(0, len(tile), 128):
            for c in range(0, tile.shape[1], 128):
                part = tile[r : r + 128, c : c + 128]
                if part.any():
                    out[y + r, x + c] = part
    return out


def september(case):
    """Recover row-major nonempty tiles directly from the two published v3 shards."""
    row = sources()[case]
    groups = {}
    with np.load(BytesIO(released("september.npz")), allow_pickle=False) as z:
        for name in KINDS:
            pins = row["september"]["hashes"][name]
            header, raw = (
                checked(
                    z[f"{case}_{name}_{key}"].tobytes(), pins[path], name + " " + path
                )
                for key, path in [("header", "2/zarr.json"), ("raw", "2/c/0/0")]
            )
            groups[name] = _unpack(header, raw, row["training"]["shape"])
    return groups


def _get(url, sha, session, *, xet=None):
    response = session.get(url, timeout=(10, 90))
    response.raise_for_status()
    if xet is not None:
        values = [
            r.headers["X-Xet-Hash"]
            for r in [*response.history, response]
            if "X-Xet-Hash" in r.headers
        ]
        require(not values or set(values) == {xet}, "Changed storage identity")
    return checked(response.content, sha, url)


def _cache(path, url, sha, fetch, *, xet=None):
    if not path.exists():
        require(
            fetch,
            "Missing cached object " + path.name + " (supply --fetch to retrieve it)",
        )
        with requests.Session() as session:
            data = _get(url, sha, session, xet=xet)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            tmp.write_bytes(data)
            path.hardlink_to(tmp)
        finally:
            tmp.unlink(missing_ok=True)
    return checked(path.read_bytes(), sha, path.name)


def grid(cache, case, fetch=False):
    """Load only pinned x/y/z planes on the original shared non-t2 scan."""
    row = sources()[case]
    meta = row["grid"]
    shape = tuple(n // 5 for n in row["training"]["shape"])
    data = np.empty((*shape, 3), np.float32)
    for j, a in enumerate("xyz"):
        key = a + ".tif"
        raw = _cache(
            Path(cache) / (case + "-" + key),
            meta["url"] + key,
            meta["hashes"][key],
            fetch,
        )
        plane = tifffile.imread(BytesIO(raw), maxworkers=1)
        require(
            plane.dtype == np.float32
            and plane.shape == shape
            and np.isfinite(plane).all()
            and np.all((plane == -1) | (plane > 0)),
            "Bad geometry",
        )
        data[..., j] = plane
    require(
        np.all((data == -1) == (data[..., 0, None] == -1)), "Partial geometry sentinel"
    )
    return data


def presence(cache, case, r, c, *, fetch=False):
    """Read only a pinned historical presence block, restricted to the 29 pilot blocks."""
    train = sources()[case]["training"]
    pins = {(y, x): h for y, x, h in train["presence"]}
    require((r, c) in pins, "Outside historical witness subset")
    xet = next(k for y, x, k in train["potential"] if (y, x) == (r, c))
    url = train["resolve"] + f"0/0.{r // 128}.{c // 128}"
    path = Path(cache) / "presence" / f"{case}-{r}-{c}.blosc"
    buf = _cache(path, url, pins[r, c], fetch, xet=xet)
    v = np.frombuffer(blosc.decompress(buf), dtype=np.uint8).reshape(21, 128, 128)
    require(
        v[10].any() and not v[:10].any() and not v[11:].any(),
        "Changed supervision convention",
    )
    return v[10] > 0


def check_directory(session, train):
    """Repaginate the public ledger and compare semantic identities, ignoring page order."""
    url = train["directory"]
    directory = urlsplit(url)
    h, w = train["shape"]
    current = {(r, c): v for r, c, v in train["potential"]}
    seen = set()
    while url:
        part = urlsplit(url)
        require(
            (part.scheme, part.netloc, part.path)
            == (directory.scheme, directory.netloc, directory.path),
            "Unexpected next page",
        )
        response = session.get(url, timeout=(10, 45))
        response.raise_for_status()
        before = len(seen)
        for e in response.json():
            leaf = e["path"].split("/")[-1]
            if leaf.startswith("."):
                continue
            z, y, x = map(int, leaf.split("."))
            k = y * 128, x * 128
            require(
                z == 0
                and 0 <= k[0] < h
                and 0 <= k[1] < w
                and k not in seen
                and e["uploadedAt"][:10] in train["dates"]
                and e["xetHash"] == current.get(k, train["zero_xet"]),
                "Different historical listing",
            )
            seen.add(k)
        url = response.links.get("next", {}).get("url")
        require(len(seen) > before or not url, "Empty historical directory page")
    require(len(seen) == train["all"], "Incomplete live ledger")


def refresh():
    """Optional live provenance check. Do not store raw metadata or account fields."""
    with requests.Session() as s:
        for q, row in sources().items():
            g = row["grid"]
            meta = json.loads(_get(g["url"] + "meta.json", g["hashes"]["meta.json"], s))
            require(meta["scale"] == g["scale"], "Changed surface scale")
            surface = row["surface"]
            for k in (".zattrs", "2/.zarray"):
                _get(surface["url"] + k, surface[k], s)
            train = row["training"]
            hf = {
                k: json.loads(_get(train["resolve"] + k, v, s))
                for k, v in train["headers"].items()
            }
            attrs = hf[".zattrs"]
            spec = hf["0/.zarray"]
            require(
                row["segment"] in attrs["source_surface_volume"]
                and "20251217075048" in attrs["source_surface_volume"]
                and attrs["annotation_center_channel"] == 10
                and attrs["output_resolution_um_zyx"] == [9.596] * 3
                and spec["shape"] == [21, *train["shape"]]
                and spec["chunks"] == [21, 128, 128]
                and spec["dtype"] == "|u1"
                and spec["fill_value"] == 0,
                "Changed aligned frame",
            )
            check_directory(s, train)
            if q in CASES:
                group = row["september"]
                for name, pins in group["hashes"].items():
                    for key, h in pins.items():
                        data = _get(group["url"] + name + ".zarr/" + key, h, s)
                        if key == "zarr.json":
                            attrs = json.loads(data)["attributes"]
                            rep = attrs["ink_republish"]
                            require(
                                rep["atlas_sample"] == "PHerc1667"
                                and rep["atlas_segment"] == row["segment"]
                                and rep["asset"] == name
                                and attrs["ome"]["multiscales"][0]["datasets"][2][
                                    "coordinateTransformations"
                                ][0]["scale"]
                                == [9.596] * 2,
                                "Changed September frame",
                            )
            print(
                q,
                "matched headers and",
                train["all"],
                "supervision entries",
                flush=True,
            )
        zero = json.loads(released("sources.json"))["zero_check"]
        train = sources()[zero["case"]]["training"]
        raw = _get(
            train["resolve"] + zero["key"], zero["sha256"], s, xet=train["zero_xet"]
        )
        require(
            blosc.decompress(raw) == bytes(21 * 128 * 128),
            "Nonzero historical sentinel",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        required=True,
        help="recheck historical directories, the all-zero witness, public headers and September shards online",
    )
    parser.parse_args()
    refresh()
