# SPDX-License-Identifier: MIT
"""Read pinned PHerc0009B crops only after checking the labeled source and all required objects."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import build_opener

from canvas_fetch import BASE
from canvas_guard import Refused, index, lookup, sha
from historical_reader import NoRedirect, inventory, local_assets, require

SEGMENT = "20250919125754"
EXAMPLE = (5632, 2304)
N = 128
IMAGE_BYTES = 109 * N * N
ROLES = ("image", "label", "supervision", "validation")
ANNOTATIONS = ROLES[1:]
DATA = Path(__file__).resolve().parent / "results" / "readerstart"
MANIFEST = "69b10e19c6385d03516da67c2694c1f0be13765271b414f639ee754f00b1eec6"


def manifest():
    raw = (DATA / "crop-inputs.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == MANIFEST, "Restore the matching crop-inputs.json.")
    return json.loads(raw)


def source():
    return lookup(index(), SEGMENT)


def image_key(origin):
    y, x = origin
    return source()["target"]["key"] + f"/2/0/{y // N}/{x // N}"


def annotation(role):
    prefix = source()["labels"]["key"].rsplit("/", 1)[0]
    return prefix + "/" + ("inklabels" if role == "label" else role) + ".zarr"


def choose(origin):
    fields = manifest()["fields"]
    if origin is None:
        return fields
    require(
        isinstance(origin, (list, tuple))
        and len(origin) == 2
        and all(type(v) is int for v in origin),
        "Expected a level-2 row and column.",
    )
    match = [d for d in fields if d["origin"] == list(origin)]
    require(len(match) == 1, "Use an exact origin from the 78 published fields.")
    return match


def inputs(fields):
    """Yield the exact objects needed for a selected, independently checked replay."""
    yield from inventory(source())
    for key, rec in manifest()["shared"].items():
        yield key, rec["sha256"], rec["bytes"]
    for field in fields:
        yield image_key(field["origin"]), field["image"], IMAGE_BYTES


def _local(root, key):
    path = root
    require(not path.is_symlink(), "Use a directory without symbolic links.")
    for token in key.split("/"):
        require(
            token not in ("", ".", "..") and "\\" not in token and ":" not in token,
            "Unexpected pinned path.",
        )
        path = path / token
        require(not path.is_symlink(), "Unexpected link inside the example cache.")
    return path


def _object(root, key, digest, size, opener=None):
    p = _local(root, key)
    name = key.split("/")[-3:] if "/c/" not in key else key.split("/")[-5:]
    context = "/".join(name)
    missing = not p.exists()
    if missing:
        require(
            opener is not None,
            "Missing " + context + ". Use --fetch in a dedicated example cache.",
        )
        url = BASE + key
        with opener.open(url, timeout=50) as response:
            require(
                response.status == 200 and response.geturl() == url,
                "Unexpected response.",
            )
            data = response.read(size + 1)
    else:
        require(
            p.is_file() and p.stat().st_size == size,
            "Wrong file size or type for " + context + ".",
        )
        with p.open("rb") as f:
            data = f.read(size + 1)
    require(
        len(data) == size and sha(data) == digest, "Wrong bytes for " + context + "."
    )
    if missing:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as out:
            out.write(data)
    return data


def _stage(cache, fields, fetch, dest=None):
    opener = build_opener(NoRedirect()) if fetch else None
    count = total = 0
    for key, digest, size in inputs(fields):
        data = _object(Path(cache), key, digest, size, opener)
        if dest is not None:
            target = dest / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(data)
        count += 1
        total += size
    return {"objects": count, "bytes": total}


def check_cache(cache, origin=EXAMPLE):
    """Check all required pinned bytes locally. No Villa or numerical packages needed."""
    return _stage(cache, choose(origin), False)


@contextmanager
def _reader(root):
    label, image, _ = local_assets(root, SEGMENT)
    with label.open_paired(image=image, level=2) as reader:
        md = reader.metadata
        require(
            md["pairing_evidence"] == "published image reference"
            and md["image_selection"]["array_path"] == "2"
            and md["label_selection"]["array_path"] == "0"
            and tuple(reader.shape) == (6340, 5130),
            "Reader selected a different source. Check the pinned Villa build.",
        )
        yield reader


def _sample(reader, field, omitted=()):
    targets = reader.read(tuple(field["origin"]), (N, N)).targets
    image, label = targets["image"], targets["label"]
    require(
        image.valid.shape == (1, 109, N, N)
        and label.valid.shape == (1, N, N)
        and image.valid.all()
        and label.valid.all(),
        "Unexpected geometric validity.",
    )
    result = {
        "image": image.data[0],
        "label": label.data[0],
        "supervision": label.masks["supervision"][0],
        "validation": label.masks["validation"][0],
    }
    for role, values in result.items():
        expected = (109, N, N) if role == "image" else (N, N)
        require(
            values.shape == expected and values.dtype.name == "uint8",
            "Unexpected native format.",
        )
        if role in omitted:
            require(
                not values.any(), "Omission result changed. Check the Villa version."
            )
        else:
            require(
                sha(values.tobytes()) == field[role],
                "Native values disagree for " + role + ".",
            )
    return {role: v.copy() for role, v in result.items()}


def verified_read(cache, origin=EXAMPLE):
    """Return image, label and both masks for one pinned origin. No network or mutation."""
    require(origin is not None, "Choose one published field.")
    fields = choose(origin)
    with TemporaryDirectory() as temp:
        root = Path(temp)
        _stage(cache, fields, False, root)
        with _reader(root) as reader:
            return _sample(reader, fields[0])


def _direct_labels(root, fields):
    """Compare the independent v3 decoder on stored level 2 and stride-4 level 0."""
    import numpy as np
    from nine_labels import strided

    result = {tuple(field["origin"]): {} for field in fields}
    for role in ANNOTATIONS:
        for level, stride in ((2, 1), (0, 4)):
            path = root / annotation(role) / str(level)
            plane = strided(
                (path / "zarr.json").read_bytes(),
                (path / "c/0/0").read_bytes(),
                factor=stride,
            )
            require(plane.shape == (6340, 5130), "Unexpected annotation dimensions.")
            for field in fields:
                y, x = field["origin"]
                crop = plane[y : y + N, x : x + N]
                require(
                    sha(crop.tobytes()) == field[role],
                    "Annotation digest failed at level " + str(level) + ".",
                )
                if level == 2:
                    result[y, x][role] = crop.copy()
                else:
                    require(
                        np.array_equal(result[y, x][role], crop),
                        "Stored levels disagree.",
                    )
            del plane
    return result


def _direct(root, field, labels):
    import numpy as np

    key = image_key(field["origin"])
    image = np.fromfile(root / key, dtype="u1").reshape(109, N, N)
    require(sha(image.tobytes()) == field["image"], "Direct image digest failed.")
    return {"image": image, **labels[tuple(field["origin"])]}


def _count(arrays):
    import numpy as np

    def n(v):
        return int(np.count_nonzero(v))

    label = arrays["label"] != 0
    mask = arrays["supervision"] != 0
    validation = arrays["validation"] != 0
    return {
        "marked": n(label),
        "supervised": n(mask),
        "marked_supervised": n(label & mask),
        "apparent_supervised_background": n((~label) & mask),
        "validation": n(validation),
        "marked_validation": n(label & validation),
        "nonzero_image_values": n(arrays["image"]),
    }


def _add(totals, values):
    for k, v in values.items():
        totals[k] = totals.get(k, 0) + v


def _native_pass(root, fields, labels, omitted, arrays):
    import numpy as np

    counts, differences = {}, {}
    for_field = {}
    with _reader(root) as reader:
        for field in fields:
            got = _sample(reader, field, omitted)
            origin = tuple(field["origin"])
            reference = labels[origin]
            if "image" not in omitted:
                reference = _direct(root, field, labels)
            for role in ROLES:
                n = (
                    int(np.count_nonzero(got[role] != reference[role]))
                    if role in reference
                    else 0
                )
                if role not in omitted:
                    require(n == 0, "Unexpected mismatch against independent decoding.")
                differences[role] = differences.get(role, 0) + n
            _add(counts, _count(got))
            if origin == EXAMPLE:
                for_field = got
    if "image" in omitted:
        # Every returned intensity in the omitted-image control was verified zero.
        differences["image"] = arrays["reference_nonzero"]
    if for_field and not omitted:
        arrays["image"] = for_field["image"]
        for role in ANNOTATIONS:
            arrays["after_" + role] = for_field[role]
            arrays["direct_" + role] = labels[EXAMPLE][role]
    if for_field and omitted == ANNOTATIONS:
        for role in ANNOTATIONS:
            arrays["before_" + role] = for_field[role]
    pixels = len(fields) * N * N
    return {
        "counts": counts,
        "different_from_direct": differences,
        "valid_image_values": pixels * 109,
        "valid_label_positions": pixels,
    }


def _missing_keys(fields, roles):
    for role in roles:
        if role == "image":
            for field in fields:
                yield image_key(field["origin"])
        else:
            yield annotation(role) + "/0/c/0/0"


@contextmanager
def _simulate(root, fields, omitted):
    """Remove files only from an isolated, disposable copy of the verified inputs."""
    moved = []
    try:
        for i, key in enumerate(_missing_keys(fields, omitted)):
            p = root / key
            hidden = root.parent / f"omitted-{i}"
            require(
                not hidden.exists() and not hidden.is_symlink(),
                "Temporary filename in use.",
            )
            p.rename(hidden)
            moved.append((p, hidden))
        yield
    finally:
        for p, hidden in moved:
            hidden.rename(p)


def replay(
    cache, *, origin=EXAMPLE, fetch=False, mode="paired", simulate=False, output=None
):
    """Use origin=None for all 78 windows. The cache is never altered by the simulations."""
    require(mode in ("check", "direct", "paired"), "Unknown replay mode.")
    require(
        not simulate or mode == "paired", "Omission controls require the paired reader."
    )
    fields = choose(origin)
    require(
        output is None
        or (simulate and len(fields) == 1 and fields[0]["origin"] == list(EXAMPLE)),
        "Export is for the default field with --simulate-missing only.",
    )
    if output is not None:
        output = Path(output)
        require(
            output.suffix == ".npz" and not output.exists() and not output.is_symlink(),
            "Choose a new .npz filename.",
        )
    result = {
        "segment": SEGMENT,
        "mode": mode,
        "level": 2,
        "windows": len(fields),
        "origin": fields[0]["origin"] if len(fields) == 1 else None,
        "positions": len(fields) * N * N,
    }
    if mode == "check":
        result["inputs"] = _stage(cache, fields, fetch)
        return result
    with TemporaryDirectory() as temp:
        root = Path(temp) / "trial"
        result["inputs"] = _stage(cache, fields, fetch, root)
        labels = _direct_labels(root, fields)
        result["direct"] = {}
        for field in fields:
            _add(result["direct"], _count(_direct(root, field, labels)))
        if mode == "direct":
            return result
        arrays = {"reference_nonzero": result["direct"]["nonzero_image_values"]}
        result["paired"] = _native_pass(root, fields, labels, (), arrays)
        require(
            result["paired"]["counts"] == result["direct"],
            "Unexpected complete-pair counts.",
        )
        if simulate:
            result["controls"] = {}
            for name, roles in (
                ("without_label", ("label",)),
                ("without_supervision", ("supervision",)),
                ("without_validation", ("validation",)),
                ("without_annotations", ANNOTATIONS),
                ("without_image", ("image",)),
            ):
                with _simulate(root, fields, roles):
                    result["controls"][name] = _native_pass(
                        root, fields, labels, roles, arrays
                    )
        if output is not None:
            import numpy as np

            del arrays["reference_nonzero"]
            with output.open("xb") as f:
                np.savez(f, **arrays)
        return result


def summary(doc):
    sizes = doc["inputs"]
    noun = "window" if doc["windows"] == 1 else "windows"
    print(
        f"{doc['windows']} {noun}. Verified {sizes['objects']} objects, {sizes['bytes']} bytes."
    )
    if "direct" not in doc:
        print("Byte check only. No arrays decoded or paired.")
        return
    d = doc["direct"]
    print(
        f"Direct decode found {d['marked']} marked pixels on {d['supervised']} supervised positions."
    )
    print(
        "Stored level 2 and every fourth pixel at level 0 matched for labels and both masks."
    )
    if "paired" not in doc:
        print("Independent decoder only. No Villa comparison.")
        return
    print(
        "Complete pair matched the raw image, labels and both masks. Alignment remains unverified."
    )
    for key, trial in doc.get("controls", {}).items():
        counts = trial["counts"]
        print(
            f"Simulated read {key.replace('_', ' ')} returned {counts['marked']} marked, {counts['supervised']} supervised, "
            f"{counts['validation']} validation, {counts['nonzero_image_values']} nonzero image values."
        )
    if "controls" in doc:
        print(
            "All simulated omissions retained full geometric validity. Never use these controls as training data."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, required=True, help="Root containing PHerc0009B/"
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Get only absent objects into a dedicated demo cache",
    )
    select = p.add_mutually_exclusive_group()
    select.add_argument(
        "--all", action="store_true", help="Use 78 previously studied fields (139.6 MB)"
    )
    select.add_argument(
        "--origin",
        nargs=2,
        type=int,
        metavar=("ROW", "COL"),
        help="One published level-2 origin",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Byte integrity only, standard library"
    )
    mode.add_argument(
        "--direct", action="store_true", help="Decode inputs without Villa"
    )
    p.add_argument(
        "--simulate-missing",
        action="store_true",
        help="Run five omissions in an isolated temporary copy",
    )
    p.add_argument(
        "--arrays",
        type=Path,
        help="Export the default example with --simulate-missing to a new .npz",
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    try:
        doc = replay(
            args.cache,
            origin=None if args.all else (args.origin or EXAMPLE),
            fetch=args.fetch,
            mode="check" if args.check else "direct" if args.direct else "paired",
            simulate=args.simulate_missing,
            output=args.arrays,
        )
    except Refused as e:
        p.exit(1, "Stopped. " + str(e) + "\n")
    except ImportError:
        p.exit(
            1,
            "Install the dependencies for the requested mode or start with --check.\n",
        )
    except Exception:  # noqa: BLE001 - Hide native errors that can contain private filenames.
        p.exit(
            1,
            "Stopped. Check storage, network, headers, permissions and the pinned reader version.\n",
        )
    if args.json:
        print(json.dumps(doc, indent=2, allow_nan=False))
    else:
        summary(doc)


if __name__ == "__main__":
    main()
