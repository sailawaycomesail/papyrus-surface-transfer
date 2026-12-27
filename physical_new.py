# SPDX-License-Identifier: MIT
"""Check three disjoint PHerc0814 controls, or rebuild their 64³ CT crops.

Use the full release and its core requirements. --verify uses only released
files. To rebuild, give a new directory and set SCROLL_CACHE. Only --fetch
allows requests for missing pinned ranges. No depth fitting is performed.
Vesuvius Challenge and contributors, CC BY-NC 4.0. Prepared with OpenAI Codex.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile

import numpy as np

import ct
import physical_prepare as prepare
import pitch_patch as pp
from range_recovery import deposit, require, safe

ROOT = Path(__file__).resolve().parent / "results" / "physical"
PLAN = "3b30b9b3ced1eda1e109e44e130ad152f48e4f622cf71fa2b92f2e0aa3c8ec64"
SOURCES = "229b4dfc4fb9e20d7e6e9c3fd4fe0e6c9dd5a3d32010019d071ba0a050607c7b"
PUBLIC_PROTOCOL = "92690090da3c3dc26e9e5b0a31b9c4d43fb8cacac7b8a7866f31f26302c142e3"
HISTORY = "2d76337198b0dbd0efd268a8a2046c3eed6a23ecf3cf49b3731f54b3c510cb32"


def checked(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"Changed {path.name}.")
    return data


def registration():
    """Check the fixed roster and exposure snapshot. Never select substitutes."""
    plan = pp.pinned(ROOT / "new-plan.json", PLAN)
    source = pp.pinned(ROOT / "new-sources.json", SOURCES)
    inv = pp.pinned(ROOT / "new-inventory.json", plan["inventory_sha256"])
    note = checked(ROOT / "new-protocol.md", PUBLIC_PROTOCOL)
    require(
        plan["protocol_sha256"].encode() in note, "Original protocol digest missing."
    )
    with np.load(
        BytesIO(checked(ROOT / "new-history.npz", HISTORY)), allow_pickle=False
    ) as a:
        flags, blocked = a["flags"], a["block"]
    require(
        pp.digest(flags) == inv["flags"] and pp.digest(blocked) == inv["block"],
        "Unexpected exposure snapshot.",
    )
    # The snapshot stores only standard byte-range cache flags.
    # Include supplemental reader addresses separately, as during selection.
    occupied = set(map(tuple, plan["vc3d_keys"]))
    volume = ct.BASE + ct.catalog()[pp.SAMPLE][pp.VOLUME]["path"] + "0/"
    require(
        plan["source"] == source["source"] == volume
        and plan["plan_sha256"] == pp.PLAN_SHA
        and source["plan_sha256"] == PLAN
        and set(plan["sites"])
        == set(source["sites"])
        == {k + "-fresh" for k in pp.segments()},
        "Wrong registration or volume.",
    )
    sites = {}
    for site, row in plan["sites"].items():
        pins = source["sites"][site]
        if "failed" in row:
            require(row["failed"] == pins["failed"], "Unrecorded selection failure.")
            continue
        meta, _, _, xyz, normals = pp.geometry(row["segment"], row["origin_rc"])
        require(
            meta["site"] is None
            and meta["grid_xyz_sha256"] == row["grid_xyz_sha256"]
            and meta["chunks_zyx"] == row["aligned_chunks_zyx"]
            and not row["prior_layer_intersection"],
            "Unexpected prior site, surface or area.",
        )
        origin = (np.floor(xyz[64, 64, ::-1]) - 31).astype("<i8")
        cube = prepare.footprint(origin)
        require(
            origin.tolist() == row["origin_zyx"]
            and cube == set(map(tuple, row["cube_chunks_zyx"]))
            and {",".join(map(str, k)) for k in cube}
            == set(pins["decoded_chunks_zyx"]),
            "Wrong centered box or chunk roster.",
        )
        union = cube | set(map(tuple, meta["chunks_zyx"]))
        require(
            all(not flags[k] and not blocked[k] and k not in occupied for k in union),
            "Overlapping stencil or source chunk.",
        )
        occupied.update(union)
        # Use full-patch differences, including at the boundary of the window.
        grid = xyz[32:97, 32:97].astype("<f8")
        unit = normals[32:97, 32:97].astype("<f8")
        require(
            pp.digest(grid) == row["xyz_sha256"]
            and pp.digest(unit) == row["normals_sha256"],
            "Different signed geometry.",
        )
        sites[site] = {"origin_zyx": origin, "xyz": grid, "normals": unit}
    require(len(sites) == 3, "Expected three registered controls.")
    return sites, source


def rebuild(geometry, pins, sources, fetch):
    """Restrict transport to the frozen metadata, shard indices and exact ranges."""
    read = ct.fetch if fetch else pp.cached
    allowed = set(pins["source_keys"])
    used = set()

    def transport(key, byte_range=None, *, sparse=False):
        name = key if byte_range is None else key + "." + byte_range
        require(name in allowed, "Unexpected CT request.")
        ref = sources[name]
        data = read(key, byte_range, sparse=sparse)
        require(
            len(data) == ref["bytes"] and sha256(data).hexdigest() == ref["sha256"],
            "Changed CT source. Check the scan version or use an empty cache.",
        )
        used.add(name)
        return data

    with patch.object(ct, "fetch", transport):
        volume = prepare.PinnedVolume(pins["decoded_chunks_zyx"])
        cube = volume.box(geometry["origin_zyx"], (64,) * 3)
    require(
        used == allowed and volume.seen == pins["decoded_chunks_zyx"],
        "Incomplete CT coverage.",
    )
    return prepare.pack({"ct": cube, **geometry})


def run(out=None, *, fetch=False):
    if out is None:
        require(not fetch, "Verification has no network mode.")
    else:
        out = safe(out)
        pp.destination(out)
    sites, source = registration()
    files = {}
    for site, geometry in sites.items():
        pins = source["sites"][site]
        name = site + ".npz"
        require(pins["file"] == name, "Unexpected filename.")
        if out is None:
            blob = checked(ROOT / "challenge" / name, pins["sha256"])
        else:
            blob = rebuild(geometry, pins, source["sources"], fetch)
            require(
                sha256(blob).hexdigest() == pins["sha256"], "Different rebuilt file."
            )
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            require(
                data.files == ["ct", "origin_zyx", "xyz", "normals"]
                and data["ct"].shape == (64,) * 3
                and data["ct"].dtype == np.uint8
                and all(np.array_equal(data[k], a) for k, a in geometry.items())
                and {k: pp.digest(data[k]) for k in data.files} == pins["arrays"],
                f"Changed control data for {site}.",
            )
        files[name] = blob
    if out is not None:
        out.mkdir()
        for name, blob in files.items():
            deposit(out / name, blob)
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "out",
        type=Path,
        nargs="?",
        help="Rebuild in a new folder with an existing parent.",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check released files offline."
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Permit missing pinned CT reads into SCROLL_CACHE.",
    )
    args = parser.parse_args()
    if args.verify == (args.out is not None):
        parser.error("Choose either --verify or a new output directory.")
    try:
        files = run(args.out, fetch=args.fetch)
    except FileNotFoundError as err:
        parser.error(f"{err}. Check the release and SCROLL_CACHE.")
    except (OSError, ValueError, BadZipFile, KeyError) as err:
        parser.error(str(err))
    action = "Verified" if args.verify else "Rebuilt"
    print(
        f"{action} {len(files)} PHerc0814 controls. Four grids had no eligible field in this search."
    )


if __name__ == "__main__":
    main()
