# SPDX-License-Identifier: MIT
"""Read pinned PHerc1667 2023 CT chunks. Networking is opt-in. See BAND_REPLAY.md."""

from __future__ import annotations
import argparse
from hashlib import sha256
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from band_guard import require, build, save

ROOT = Path(__file__).resolve().parent / "results/bands"
PINS = ROOT / "sources.json"
PIN = "cf709175ac9c94196da0cf3cb8e34ff1332de593e47790ec3088247970400fd4"
BASES = {
    "mask7": "https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0/",
    "mask3": "https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231107190228-3.240um-88keV-masked.zarr/0/",
    "source7": "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr/0/",
    "source3": "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231107190228.zarr/0/",
}
BANDS = {
    "A": ("7", 4222, 4606),
    "B": ("3", 1788, 2300),
    "C": ("3", 2428, 2812),
    "D": ("3", 11132, 11260),
    "E": ("3", 19324, 19580),
}
SCANS = {"7": (13, 3, 2, 12240, 47200, 7.910), "3": (31, 7, 4, 12460, 48800, 3.240)}
CREDIT = "EduceLab-Scrolls, EduceLab / University of Kentucky. Parsons et al. (2023), https://doi.org/10.48550/arXiv.2304.02084 . Personal inspection only. Do not redistribute. See https://dl.ash2txt.org/LICENSE.txt"


@lru_cache(maxsize=1)
def inventory():
    data = PINS.read_bytes()
    require(sha256(data).hexdigest() == PIN, "Different input ledger")
    return json.loads(data)["sha256"]


def locations(letter, mode):
    k = BANDS[letter][0]
    mid, step, shift = SCANS[k][:3]
    if mode == "center":
        return [(mid, mid)]
    if mode == "known":
        return [(mid + i * shift, mid + j * shift) for i in (-1, 1) for j in (-1, 0, 1)]
    require(mode == "perimeter", "Choose center, perimeter or known")
    return [
        (mid + i * step, mid + j * step)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        if i or j
    ]


def request(url, expected, size):
    import requests

    with requests.Session() as s:
        s.trust_env = False
        for attempt in range(4):
            try:
                with s.get(
                    url, stream=True, timeout=(12, 65), allow_redirects=False
                ) as r:
                    if expected is None and r.status_code == 404:
                        return b"404\n"
                    if r.status_code in (408, 429, 500, 502, 503, 504):
                        r.raise_for_status()
                    require(
                        r.status_code == 200 and expected is not None,
                        f"Unexpected response {r.status_code} for {url}",
                    )
                    data = bytearray()
                    for block in r.iter_content(65536):
                        data.extend(block)
                        require(len(data) <= size, "Oversized response")
                    require(
                        sha256(data).hexdigest() == expected, "Source content changed"
                    )
                    return bytes(data)
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError("Fetch failed")


class Archive:
    """A private cache of exact responses, including explicitly verified 404s."""

    def __init__(self, folder, fetch=False):
        self.folder = Path(folder)
        self.fetch = fetch
        self.checked = set()

    def read(self, base, key):
        item = base + "-" + key.replace("/", "-")
        expected = inventory()[item]
        size = (
            4096
            if key == ".zarray"
            else 128**3 * (2 if base.startswith("source") else 1)
        )
        target = self.folder / (item + (".absent" if expected is None else ""))
        if target.is_symlink():
            raise ValueError("Unexpected symlink")
        if target.is_file():
            require(target.stat().st_size <= size, "Unexpected file size")
            raw = target.read_bytes()
        elif self.fetch:
            self.folder.mkdir(exist_ok=True, parents=True)
            raw = request(BASES[base] + key, expected, size)
            with NamedTemporaryFile(dir=self.folder) as f:
                f.write(raw)
                f.flush()
                target.hardlink_to(f.name)
            time.sleep(0.15)
        else:
            raise FileNotFoundError(
                f"Missing private input {target}. See BAND_REPLAY.md."
            )
        if expected is None:
            require(base.startswith("mask") and raw == b"404\n", "Unexpected absence")
            return None
        require(
            sha256(raw).hexdigest() == expected, "Different source bytes for " + item
        )
        return raw

    def plane_block(self, base, z, y, x):
        if base not in self.checked:
            header = json.loads(self.read(base, ".zarray"))
            require(
                header["chunks"] == [128] * 3
                and header["dtype"] == ("|u1" if base.startswith("mask") else "<u2")
                and header["zarr_format"] == 2
                and header["order"] == "C"
                and header["fill_value"] == 0
                and header["dimension_separator"] == "/"
                and header["filters"] is None
                and header["compressor"] is None,
                "Unexpected Zarr format",
            )
            self.checked.add(base)
        raw = self.read(base, f"{z}/{y}/{x}")
        if raw is None:
            return np.zeros((128,) * 3, "u1"), True
        arr = np.frombuffer(raw, "u1" if base.startswith("mask") else "<u2").reshape(
            (128,) * 3
        )
        return arr.astype(
            np.uint8 if base.startswith("mask") else np.uint16, copy=False
        ), False

    def window(self, letter, y, x, mode):
        require(
            (y, x) in locations(letter, mode),
            "Outside the pinned set of Zarr chunk coordinates",
        )
        k, a, b = BANDS[letter]
        if mode == "known":
            first = a // 128 * 128 + 4
            last = first + 112
            a, b = first + 24, first + 88
        else:
            first, last = a - 64, b + 64
        mask = []
        src = []
        absent = []
        for z in range(first // 128, (last - 1) // 128 + 1):
            m, missing = self.plane_block("mask" + k, z, y, x)
            s, _ = self.plane_block("source" + k, z, y, x)
            if missing:
                absent.append(z)
            bounds = slice(max(0, first - 128 * z), min(128, last - 128 * z))
            mask.append(m[bounds])
            src.append(s[bounds])
        return np.concatenate(mask), np.concatenate(src), first, a, b, absent


def prepare(letter, y, x, first, a, b, observed, raw, missing, *, simulated=False):
    k = BANDS[letter][0]
    low, width, pitch = SCANS[k][3:]
    arrays, report = build(
        observed,
        raw,
        start=a,
        stop=b,
        origin=[first, 128 * y, 128 * x],
        pitch=pitch,
        name=f"PHerc1667 · {pitch:.3f} µm · {letter}",
        credit=CREDIT,
        simulated=simulated,
        low=low,
        width=width,
    )
    report.update(
        masked_http_404_z_chunks=missing,
        band_id=letter,
        masked_zarr=BASES["mask" + k],
        source_zarr=BASES["source" + k],
    )
    return arrays, report


def extract(archive, letter, y, x):
    mode = "center" if (y, x) in locations(letter, "center") else "perimeter"
    observed, raw, first, a, b, missing = archive.window(letter, y, x, mode)
    return prepare(letter, y, x, first, a, b, observed, raw, missing)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("band", choices=list(BANDS))
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--tile",
        nargs=2,
        type=int,
        metavar=("CHUNK_Y", "CHUNK_X"),
        help="Default is center. See the study for the eight peripheral tiles.",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Only if authorized to access the EduceLab-Scrolls data. Downloads missing pinned inputs.",
    )
    p.add_argument("--zarr", action="store_true")
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    y, x = args.tile or locations(args.band, "center")[0]
    arrays, info = extract(Archive(args.cache, args.fetch), args.band, y, x)
    save(args.out, arrays, info, args.zarr)
    print(json.dumps(info, indent=2, ensure_ascii=False))
