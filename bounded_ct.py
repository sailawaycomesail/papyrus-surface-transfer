# SPDX-License-Identifier: MIT
"""Read an authenticated 64³ region of PHerc0343P in native coordinates. Offline by default."""

import argparse
import json
from dataclasses import dataclass, field
from http.client import HTTPException
from numbers import Integral, Real
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import range_recovery as rr

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/bounded/cubes.json"
PIN = "adbe47dd050d3a0e127fe3f930923eaed7e09c39cdadf9ccb10bb4049ed296fa"
TRAINING = "d2628eb8a67d64ff1484418275a1cb0d83b478ceb17a2c5e0aa183a95470a883"
VERTICES = "26daac8bd3cdf7177aba1c5f831b368240d547159c25ed7e2834c4cf5780a4e0"
CREDIT = "Vesuvius Challenge and contributors. CC BY-NC 4.0. Cropped and verified with OpenAI Codex."
EXAMPLE = "26/16/26"
SIDE = 64
N = SIDE**3


def _pinned(path, digest):
    rr.require(path.is_file(), f"Missing {path.name}. Check the release files.")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    rr.require(rr.sha(raw) == digest, f"Changed {path.name}. Use the matching release.")
    return json.loads(raw)


def _encode(doc):
    return (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def cases():
    """All 23 measured locations, including the ten unavailable ones."""
    return _pinned(MANIFEST, PIN)["cases"]


def _usable(key):
    rows = cases()
    rr.require(isinstance(key, str) and key in rows, "Unknown key. See --list.")
    row = rows[key]
    rr.require(row["available"], "No authenticated 64-cube at this key.")
    return row


def _crop(raw, q, origin):
    """Extract exactly one aligned octant. Never export the surrounding block."""
    rr.require(len(raw) == rr.N, "Wrong candidate size.")
    start = [a - 128 * i for a, i in zip(origin, q, strict=True)]
    rr.require(len(start) == 3 and all(i in (0, SIDE) for i in start), "Wrong octant.")
    z, y, x = start
    out = bytearray()
    for k in range(z, z + SIDE):
        for j in range(y, y + SIDE):
            a = (k * 128 + j) * 128 + x
            out.extend(raw[a : a + SIDE])
    return bytes(out)


def _candidate(slab, raw, trial, row):
    block = rr.extract(slab, raw, trial["q"])
    rr.check(block, rr.N, trial["candidate_sha256"])
    return _crop(block, trial["q"], row["origin_zyx"])


def rebuild(cache, *, fetch=False):
    """Recompute all outcomes from the prior public records and 12 ranges."""
    train_path = rr.ROOT / "results/local/training.json"
    rr.require(train_path.is_file(), "Use the full repository to replay all ranges.")
    train = _pinned(train_path, TRAINING)["PHerc0343P"]["rows"]
    vertices = _pinned(rr.ROOT / "results/range/vertices.json", VERTICES)["vertices"]
    rows = {}
    for v in vertices:
        k = v["key"]
        record = train[v["train_index"]]
        r = record["row"]
        origin = [SIDE * i for i in r["ijk"]]
        rr.require(
            record["split"] == r["split"] == "train"
            and r["segment"] == v["segment"]
            and r["rc"] == v["rc"]
            and k == rr.key(a // 128 for a in origin)
            and k not in rows
            and all(
                a <= p <= a + SIDE - 1
                for p, a in zip(v["xyz"][::-1], origin, strict=True)
            ),
            "Training location mismatch.",
        )
        rows[k] = {
            "train_index": v["train_index"],
            "segment": v["segment"],
            "rc": v["rc"],
            "xyz": v["xyz"],
            "exact_value": v["exact_value"],
            "origin_zyx": origin,
            "sha256": record["src_sha256"],
            "whole": v["verified_replacement"],
            "sources": [],
        }
    refs = {v["key"]: v["source_sha256"] for v in vertices}
    for slab in rr.plan():
        raw = rr.read_range(slab, cache, fetch)
        for c in slab["cases"]:
            k = rr.key(c["q"])
            row = rows[k]
            digest = rr.sha(_candidate(slab, raw, c, row))
            exact = digest == row["sha256"]
            whole = c["candidate_sha256"] == refs[k]
            rr.require(
                refs[k] == c["reference_sha256"]
                and whole == c["exact"]
                and (exact or not whole),
                "Whole-block control changed.",
            )
            row["sources"].append(
                {
                    "range": rr.file_name(slab),
                    "edge": 128 * slab["m"],
                    "candidate_sha256": digest,
                    "exact": exact,
                    "whole": whole,
                }
            )
    for row in rows.values():
        sources = row["sources"]
        rr.require(
            sources and row["whole"] == any(s["whole"] for s in sources),
            "Source mismatch.",
        )
        row["available"] = any(s["exact"] for s in sources)
    return {
        "credit": CREDIT,
        "level_zero": rr.BASE,
        "format": "64 x 64 x 64 uint8 C-order ZYX",
        "scope": "One previously sampled training cube per native key. exact compares the crop to its prior SHA-256. whole compares all 128 cubed bytes. No native object is written.",
        "inputs": {
            "results/local/training.json": TRAINING,
            "results/range/vertices.json": VERTICES,
            "results/range/recovery.json": rr.PIN,
        },
        "cases": rows,
    }


@dataclass(frozen=True, slots=True)
class Cube:
    """Validated, immutable uint8 C-order ZYX bytes with an absolute scan origin."""

    key: str
    data: bytes = field(repr=False)
    origin_zyx: tuple[int, int, int] = field(init=False)
    sha256: str = field(init=False)

    def __post_init__(self):
        row = _usable(self.key)
        rr.require(type(self.data) is bytes, "Use immutable bytes.")
        rr.check(self.data, N, row["sha256"])
        object.__setattr__(self, "origin_zyx", tuple(row["origin_zyx"]))
        object.__setattr__(self, "sha256", row["sha256"])

    def local_zyx(self, zyx):
        """Translate an absolute point, requiring every interpolation tap in bounds."""
        try:
            point = tuple(zyx)
        except TypeError:
            raise rr.Refused("Supply three native ZYX coordinates.") from None
        rr.require(len(point) == 3, "Supply three native ZYX coordinates.")
        local = []
        for p, start in zip(point, self.origin_zyx, strict=True):
            rr.require(
                isinstance(p, Real)
                and not isinstance(p, bool)
                and start <= p <= start + SIDE - 1,
                "Invalid point or outside the authenticated cube.",
            )
            # Some scalar types round a Python bound in comparisons, e.g. a
            # float16 may compare equal to 3455 while holding 3456. Recheck
            # the actual index after conversion so 64 can never wrap a row.
            q = (int(p) if isinstance(p, Integral) else float(p)) - start
            rr.require(0 <= q <= SIDE - 1, "Outside the authenticated cube.")
            local.append(q)
        return tuple(local)

    def value(self, zyx):
        """Return the uint8 intensity of an original integer voxel in the cube."""
        z, y, x = self.local_zyx(zyx)
        rr.require(
            all(isinstance(p, int) for p in (z, y, x)), "Expected integer indices."
        )
        return self.data[(z * SIDE + y) * SIDE + x]

    def sample(self, zyx):
        """Trilinear intensity at an original ZYX point. No fill or extrapolation."""
        z, y, x = self.local_zyx(zyx)
        k, j, i = int(z), int(y), int(x)
        dz, dy, dx = z - k, y - j, x - i

        def line(plane, row):
            a = (plane * SIDE + row) * SIDE + i
            v = self.data[a]
            return v + dx * (self.data[a + 1] - v) if dx else v

        def plane(index):
            v = line(index, j)
            return v + dy * (line(index, j + 1) - v) if dy else v

        v = plane(k)
        return float(v + dz * (plane(k + 1) - v) if dz else v)


def recover(cache, key=EXAMPLE, *, fetch=False):
    """Prefer a cached exact source, then the smallest. Never retry a damaged file."""
    row = _usable(key)
    names = {s["range"] for s in row["sources"] if s["exact"]}
    choices = [
        (slab, c)
        for slab in rr.plan()
        if rr.file_name(slab) in names
        for c in slab["cases"]
        if rr.key(c["q"]) == key
    ]
    rr.require(len(choices) == len(names) > 0, "Missing pinned source.")
    slab, trial = min(
        choices,
        key=lambda p: (
            not rr.safe(Path(cache) / rr.file_name(p[0])).exists(),
            p[0]["size"],
        ),
    )
    data = rr.read_range(slab, cache, fetch)
    return Cube(key, _candidate(slab, data, trial, row))


def _metadata(key, row):
    return _encode(
        {
            "level_zero": rr.BASE,
            "native_key": key,
            "training_index": row["train_index"],
            "origin_zyx": row["origin_zyx"],
            "last_zyx_inclusive": [v + SIDE - 1 for v in row["origin_zyx"]],
            "shape_zyx": [SIDE] * 3,
            "dtype": "uint8",
            "order": "C",
            "file": "cube.u8",
            "sha256": row["sha256"],
            "credit": CREDIT,
            "scope": "Only the listed 64-cube. Never install this file as a native block.",
        }
    )


def _target(folder):
    target = rr.safe(folder)
    rr.require(
        not any(
            p.name.endswith(".zarr") or (p / ".zarray").is_file()
            for p in target.parents
        ),
        "Keep the standalone cube outside Zarr stores.",
    )
    rr.require(
        not target.exists() and target.parent.is_dir(),
        "Choose a new folder in an existing directory.",
    )
    return target


def save(cube, folder):
    """Write a standalone raw cube and metadata to a new directory."""
    target = _target(folder)
    rr.require(isinstance(cube, Cube), "Use a verified Cube.")
    row = _usable(cube.key)
    rr.check(cube.data, N, row["sha256"])
    target.mkdir()
    rr.deposit(target / "cube.u8", cube.data)
    rr.deposit(target / "cube.json", _metadata(cube.key, row))


def load(folder):
    """Require both the exact released metadata and its independently pinned bytes."""
    path = rr.safe(Path(folder) / "cube.json")
    rr.require(
        path.is_file() and path.stat().st_size < 4096, "Missing or invalid cube.json."
    )
    with path.open("rb") as f:
        raw = f.read(4096).replace(b"\r\n", b"\n")
    for key, row in cases().items():
        if row["available"] and raw == _metadata(key, row):
            return Cube(key, rr.local(path.parent / "cube.u8", N, row["sha256"]))
    raise rr.Refused("Unrecognized cube metadata. Check the release and extent.")


def fixture(key=EXAMPLE):
    """Open a pinned example, from the unpacked starter or its archive in the repo."""
    row = _usable(key)
    name = "bounded/" + key.replace("/", "-")
    folder = rr.safe(ROOT / name)
    if folder.exists():
        cube = load(folder)
        rr.require(cube.key == key, "Wrong cube in starter folder.")
        return cube
    path = rr.safe(ROOT / "results/bounded/cube-kit.zip")
    rr.require(path.is_file(), "Missing starter cube and cube-kit.zip.")
    try:
        with ZipFile(path) as archive:

            def read(filename, size):
                entries = [
                    i for i in archive.infolist() if i.filename == name + "/" + filename
                ]
                rr.require(len(entries) == 1, "Missing or duplicate starter member.")
                info = entries[0]
                rr.require(info.file_size == size, "Wrong starter member size.")
                with archive.open(info) as f:
                    return f.read(size + 1)

            expected = _metadata(key, row)
            rr.require(
                read("cube.json", len(expected)) == expected,
                "Changed starter metadata.",
            )
            return Cube(key, read("cube.u8", N))
    except (BadZipFile, RuntimeError, EOFError) as exc:
        raise rr.Refused("Damaged or unsupported starter archive.") from exc


def _verify(cube):
    row = _usable(cube.key)
    value = cube.sample(row["xyz"][::-1])
    rr.require(value == row["exact_value"], "Native vertex intensity mismatch.")
    return value


def check_all(folder):
    """Check the 13 offline starter cubes, including folder identity and vertex value."""
    values = {}
    for k, row in cases().items():
        if row["available"]:
            cube = load(Path(folder) / k.replace("/", "-"))
            rr.require(cube.key == k, "Wrong cube in starter folder.")
            values[k] = _verify(cube)
    return values


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List authenticated cubes")
    mode.add_argument("--key", help=f"Containing 128-cube key (default {EXAMPLE})")
    mode.add_argument("--check", type=Path, help="Check a saved cube offline")
    mode.add_argument(
        "--check-all", type=Path, help="Check all 13 starter folders offline"
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="Replay 29 range comparisons in the full repository",
    )
    p.add_argument(
        "--cache", type=Path, help="Separate directory for pinned byte ranges"
    )
    p.add_argument(
        "--fetch", action="store_true", help="Download missing pinned ranges"
    )
    p.add_argument(
        "--out", type=Path, help="Save one raw cube and metadata in a new folder"
    )
    a = p.parse_args(argv)
    offline = a.list or a.check or a.check_all
    if offline and (a.cache or a.fetch or a.out):
        p.error("--list, --check and --check-all use no cache, download or output")
    if not offline and not a.cache:
        p.error("Specify --cache for range recovery or use --check for a saved cube")
    if a.out and a.all:
        p.error("--out applies to single-cube recovery only")
    try:
        if a.list:
            print("Containing key | native ZYX origin | smallest range | scope")
            for k, row in cases().items():
                if row["available"]:
                    edge = min(s["edge"] for s in row["sources"] if s["exact"])
                    scope = "whole also verified" if row["whole"] else "crop only"
                    print(
                        f"{k} | {row['origin_zyx']} | {128 * edge**2 // 2**20} MiB | {scope}"
                    )
            print(
                "Only a 64-cube can be exported. See range_recovery.py for whole blocks."
            )
            return
        if a.check_all:
            values = check_all(a.check_all)
            print(
                f"Verified {len(values)} saved cubes and their native vertex intensities."
            )
            return
        if a.all:
            expected = cases()
            doc = rebuild(a.cache, fetch=a.fetch)
            rr.require(
                rr.sha(_encode(doc)) == PIN and doc["cases"] == expected,
                "Changed replay.",
            )
            rows = list(doc["cases"].values())
            trials = [s for r in rows for s in r["sources"]]
            print(
                f"{sum(s['exact'] for s in trials)} of {len(trials)} source crops exact."
            )
            print(
                f"{sum(r['available'] for r in rows)} of {len(rows)} locations available."
            )
            print(
                f"{sum(r['whole'] for r in rows)} locations also have a whole-block match."
            )
            return
        if a.check:
            cube = load(a.check)
        else:
            if a.out:
                target = _target(a.out)
                rr.require(
                    not rr.safe(a.cache).is_relative_to(target),
                    "Keep the cache outside the output.",
                )
            cube = recover(a.cache, EXAMPLE if a.key is None else a.key, fetch=a.fetch)
        value = _verify(cube)
        if a.out:
            save(cube, a.out)
        print(f"Verified 64-cube in {cube.key}, native ZYX origin {cube.origin_zyx}.")
        print(f"SHA-256 {cube.sha256}")
        print(f"Native vertex intensity {value:.8f}. No native block written.")
    except rr.Refused as exc:
        p.exit(1, f"Stopped. {exc}\n")
    except (OSError, EOFError, HTTPException) as exc:
        p.exit(
            1, f"Stopped. Check paths, access and connection. {type(exc).__name__}\n"
        )


if __name__ == "__main__":
    main()
