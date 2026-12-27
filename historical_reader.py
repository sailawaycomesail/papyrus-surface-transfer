# SPDX-License-Identifier: MIT
"""Select the published render of a 20260918 label in Villa, or replay a local metadata example."""

import argparse
import json
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener

from canvas_fetch import BASE, headers
from canvas_guard import Refused, check, index, lookup, read, sha

MANIFEST = Path(__file__).with_name("historical_headers.json")
PINS = "b2b6e9f1b0f614db929c143af096e21d32a562b3678ffe6b6526bf4d0bc2ca67"
BUCKET = "s3://vesuvius-challenge-open-data/"
LABEL_SET = "20260918"


def require(ok, message):
    if not ok:
        raise Refused(message)


def cases():
    data = read(MANIFEST, "historical_headers.json").replace(b"\r\n", b"\n")
    require(sha(data) == PINS, "Restore the matching historical_headers.json.")
    return json.loads(data)["cases"]


def inventory(row):
    """Yield the five original lookup headers, then the extra stock reader headers."""
    case = cases()[row["segment"]]
    keys = [(key, pin) for key, pin, _ in headers([row])]
    prefix = row["labels"]["key"].rsplit("/", 1)[0]
    keys.extend((prefix + "/" + suffix, pin) for suffix, pin in case["extras"].items())
    require(len(keys) == len(case["sizes"]), "Header roster changed.")
    for (key, pin), size in zip(keys, case["sizes"]):
        yield key, pin, size


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kw):
        return None


def prepare(cache, segment_id, fetch=False):
    """Read or explicitly fetch only pinned descriptors. Never replace local data."""
    row = lookup(index(), segment_id)
    cache = Path(cache)
    require(not cache.is_symlink(), "Use a cache directory without symbolic links.")
    opener = build_opener(NoRedirect()) if fetch else None
    count = size = fresh = 0
    for key, digest, limit in inventory(row):
        file = cache
        for token in key.split("/"):
            require(
                token not in ("", ".", "..") and "\\" not in token and ":" not in token,
                "Invalid pinned key.",
            )
            file = file / token
            require(not file.is_symlink(), "Unexpected link in a store.")
        missing = not file.exists()
        if missing:
            require(
                opener is not None,
                "Missing descriptor. Check the mirror or use --fetch in a dedicated trial folder.",
            )
            url = BASE + key
            with opener.open(url, timeout=40) as response:
                require(
                    response.status == 200 and response.geturl() == url,
                    "Unexpected download response.",
                )
                data = response.read(limit + 1)
        else:
            data = read(file, "local descriptor")
        require(
            len(data) == limit and sha(data) == digest,
            "Descriptor mismatch. Check the version. No replacement written.",
        )
        if missing:
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as out:
                out.write(data)
            fresh += 1
        count += 1
        size += len(data)
    status = check(
        [row],
        cache / row["labels"]["key"],
        [cache / row[k]["key"] for k in ("target", "replacement")],
    )
    require(status.get("selected_candidate") == 1, "Historical header check failed.")
    return {"headers": count, "bytes": size, "downloaded": fresh}


def _fixture(root, row):
    """Reconstruct a three-record example from published fields, rooted only at root."""
    sid, sample, vol = row["segment"], row["sample"], row["volume"]
    case = cases()[sid]
    prefix = row["labels"]["key"].rsplit("/", 1)[0]

    def record(kind, path, props, **extra):
        access = {"type": "local", "url": str(root), "usage": "public-read"}
        return {
            "type": kind,
            "origins": [{"path": path + "/", "access_roots": [access]}],
            "properties": props,
            "parameters": {"target_volume": vol, **extra},
        }

    old, new = row["target"]["key"], row["replacement"]["key"]
    label = record(
        "ink-labels",
        prefix,
        {
            "arrays": case["arrays"],
            "label_set": LABEL_SET,
            "registration": row["registration"],
        },
        label_set=LABEL_SET,
    )
    label["creation_info"] = {"target": {"render": str(root / old) + "/"}}
    hist = record("layers-zarr", old, {"superseded_by": {"path": new + "/"}})
    repl = record("layers-zarr", new, None, transform_revision="2")
    segment = {
        "id": sid,
        "sample_id": sample,
        "long_id": prefix.split("/")[2],
        "data": [hist, repl, label],
    }
    return {
        "samples": {
            sample: {
                "sample": {"id": sample, "properties": {"type": case["sample_type"]}},
                "segments": {sid: segment},
                "volumes": {vol: {"id": vol}},
            }
        }
    }


def _verify_storage(asset, key, root):
    allowed = {str(root / key)} if root is not None else {BUCKET + key, BASE + key}
    s = asset.storage
    urls = [s.location, *s.alternatives]
    require(
        not s.locations and all(u and u.rstrip("/") in allowed for u in urls),
        "Unexpected asset location. Use the pinned public catalog or verify the local example.",
    )


def _resolve(catalog, row, root):
    segment = catalog.samples.get(id=row["sample"]).segments.get(id=row["segment"])
    label = segment.labels.ink(label_set=LABEL_SET, volume=row["volume"])
    label_key = row["labels"]["key"]
    _verify_storage(label, label_key, root)
    source = label.source
    info = source.provenance.get("artifact", {}).get("creation_info") or {}
    reference = (info.get("target") or {}).get("render")
    historical = row["target"]["key"]
    expected = str(root / historical) if root is not None else BUCKET + historical
    require(
        isinstance(reference, str) and reference.rstrip("/") == expected,
        "Published image reference changed or missing.",
    )
    require(
        label.axes == ("y", "x") and label.volume.id == row["volume"],
        "Unexpected label axes or scan.",
    )
    names = cases()[row["segment"]]["arrays"][1:]
    require(
        sorted(c.name for c in source.companions) == sorted(names),
        "Companion list changed.",
    )
    for c in source.companions:
        _verify_storage(
            c.source, label_key.rsplit("/", 1)[0] + "/" + c.name + ".zarr", root
        )
    image = label.surface_volumes.zarr(include_superseded=True)
    _verify_storage(image, historical, root)
    require(
        image.axes == ("z", "y", "x") and image.volume.id == row["volume"],
        "Unexpected image axes or scan.",
    )
    return segment, label, image


def select_pair(catalog, segment_id):
    """Get the verified label and image from the public catalog. No store opens here."""
    row = lookup(index(), segment_id)
    _, label, image = _resolve(catalog, row, None)
    return label, image


def local_assets(cache, segment_id):
    """Get the label, historical image and replacement in a verified local example."""
    from vc_reader import Catalog

    row = lookup(index(), segment_id)
    prepare(cache, segment_id)
    root = Path(cache).resolve(strict=True)
    segment, label, image = _resolve(Catalog(_fixture(root, row)), row, root)
    replacement = segment.surface_volumes.zarr(volume=row["volume"])
    _verify_storage(replacement, row["replacement"]["key"], root)
    return label, image, replacement


def load_catalog(path):
    """Load local public metadata in plain or gzip form. Leave the original alone."""
    from tempfile import TemporaryDirectory
    import gzip
    from vc_reader import Catalog

    p = Path(path)
    require(p.is_file(), "Supply an existing local catalog.")
    p = p.resolve(strict=True)
    with p.open("rb") as stream:
        if stream.read(2) != b"\x1f\x8b":
            return Catalog.load(str(p))
    with TemporaryDirectory() as folder:
        dest = Path(folder) / "metadata.json"
        with gzip.open(p, "rb") as src, dest.open("xb") as out:
            while block := src.read(262144):
                require(
                    out.tell() + len(block) <= 128 * 1024**2,
                    "Catalog exceeds 128 MiB. Decompress it separately.",
                )
                out.write(block)
        return Catalog.load(str(dest))


def _expect(fn, failure):
    try:
        reader = fn()
    except failure:
        return failure.__name__
    reader.close()
    raise Refused("Expected a refused pairing. Check the Villa revision.")


def opening(row, label, historical, replacement):
    """Exercise only the local example. No arrays requested."""
    from vc_reader import NotFoundError

    implicit = _expect(label.open_paired, NotFoundError)
    alternate = _expect(lambda: label.open_paired(image=replacement), ValueError)
    with label.open_paired(image=historical, level=0) as reader:
        info = reader.metadata
        stats = reader.stats()
        require(
            info["pairing_evidence"] == "published image reference"
            and info["image_id"] == historical.id
            and info["label_id"] == label.id,
            "Wrong image relationship.",
        )
        yx = row["labels"]["canvas_yx"]
        image_shape = list(reader["image"].shape)
        label_shape = list(reader["label"].shape)
        require(
            list(reader.shape) == yx
            and image_shape == [1, *row["target"]["shape_zyx"]]
            and label_shape == [1, *yx],
            "Unexpected reader dimensions.",
        )
        masks = sorted(stats["masks"])
        require(
            sorted(stats["sources"]) == ["image", "label"]
            and masks == sorted(cases()[row["segment"]]["arrays"][1:]),
            "Unexpected reader sources.",
        )
        require(
            stats["tile_reads"] == 0
            and all(
                src["image_payload_bytes"]
                == src["remote_bytes"]
                == src["zarr"]["remote_fetches"]
                == src["decoded_cache"]["entries"]
                == 0
                for section in ("sources", "masks")
                for src in stats[section].values()
            ),
            "Unexpected payload or network activity.",
        )
        return {
            "implicit": implicit,
            "replacement": alternate,
            "historical": "opened",
            "evidence": info["pairing_evidence"],
            "image_shape": image_shape,
            "label_shape": label_shape,
            "masks": masks,
            "tile_reads": stats["tile_reads"],
            "payload_bytes": 0,
            "remote_fetches": 0,
        }


def catalog_entry(catalog, segment_id):
    """Check public source identity and count visible choices, without opening a store."""
    row = lookup(index(), segment_id)
    segment, label, image = _resolve(catalog, row, None)
    return {
        "historical": row["target"]["key"],
        "same_date_labels": len(segment.labels.filter(label_set=LABEL_SET)),
        "visible_label_images": len(label.images),
        "superseded": image.is_superseded,
        "masks": sorted(c.name for c in label.source.companions),
    }


def run(args):
    rows = index()
    if args.segment is not None:
        rows = [lookup(rows, args.segment)]
    catalog = load_catalog(args.catalog) if args.catalog is not None else None
    results = []
    n_new = 0
    for row in rows:
        sid = row["segment"]
        case = {
            "sample": row["sample"],
            "type": cases()[sid]["sample_type"],
            "segment": sid,
            "volume": row["volume"],
            "offset_yx": row["canvas_offset_yx"],
        }
        if catalog is not None:
            case.update(catalog_entry(catalog, sid))
        else:
            report = prepare(args.cache, sid, args.fetch)
            n_new += report.pop("downloaded")
            case.update(report)
            if args.open:
                case.update(opening(row, *local_assets(args.cache, sid)))
        results.append(case)
    doc = {
        "credits": "Vesuvius Challenge and contributors, CC BY-NC 4.0. Computed with OpenAI Codex.",
        "mode": "public catalog selection"
        if catalog is not None
        else (
            "local example with Villa" if args.open else "local descriptor verification"
        ),
        "cases": results,
    }
    if catalog is None:
        doc["headers"] = sum(r["headers"] for r in results)
        doc["bytes"] = sum(r["bytes"] for r in results)
    if args.json:
        print(json.dumps(doc, indent=2))
        return
    for case in results:
        print(case["sample"], case["segment"], case["volume"])
        if catalog is not None:
            print("Use", case["historical"])
            print("Default visible linked images", case["visible_label_images"])
        if args.open:
            print("Implicit", case["implicit"], "  Replacement", case["replacement"])
            print(
                "Historical opened",
                case["image_shape"],
                "with",
                ", ".join(case["masks"]),
                "and zero tile reads.",
            )
        if case["offset_yx"] is not None:
            print("Published YX offset", case["offset_yx"])
    if catalog is None:
        print(
            f"{doc['headers']} verified headers, {doc['bytes']} bytes, {n_new} downloaded."
        )
    print("No pixel alignment checked. Keep trial stores separate from training data.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--cache",
        type=Path,
        help="Root above PHerc directories in a local mirror or dedicated trial folder",
    )
    source.add_argument(
        "--catalog",
        type=Path,
        help="Local metadata.json for stock Villa selection only (plain or gzip)",
    )
    pick = p.add_mutually_exclusive_group(required=True)
    pick.add_argument("--segment", help="14-digit ID listed in the historical index")
    pick.add_argument("--all", action="store_true", help="All 16 indexed cases")
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing descriptors into a separate trial folder",
    )
    p.add_argument(
        "--open",
        action="store_true",
        help="Compare stock Villa opens on the verified local example",
    )
    p.add_argument(
        "--json", action="store_true", help="Print stable machine-readable results"
    )
    args = p.parse_args(argv)
    if args.catalog is not None and (args.open or args.fetch):
        p.error("Use --cache with --open or --fetch.")
    try:
        run(args)
    except Refused as e:
        p.exit(1, "STOP. " + str(e) + "\n")
    except ImportError:
        p.exit(
            1,
            "STOP. Check the vc_reader installation and the pinned Villa revision. Header-only checks do not need it.\n",
        )
    except Exception:  # noqa: BLE001 - Native errors can include private paths and URLs.
        p.exit(
            1,
            "STOP. Check the local files, public catalog, connection if fetching, and Villa revision. Do not substitute another render.\n",
        )


if __name__ == "__main__":
    main()
