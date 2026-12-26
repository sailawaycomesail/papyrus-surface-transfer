"""Replay the paired-render trial using the included sums or a local Zarr mirror."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

import paired_layers as layers
from paired_coords import check

DATA = layers.DATA
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SOURCES = "3d161a946e1283080f1c67907dc8e66f1d6aa77be453c0f0ef8198e686016753"
SCORES = "101915a0412a3cbbfa807269f98a241fb0fd55047c9cd62ed06ab35fd7e93bd2"


def document(key, digest):
    b = (DATA / key).read_bytes().replace(b"\r\n", b"\n")
    check(
        sha256(b).hexdigest() == digest,
        "Release file changed. Restore the original bundle.",
    )
    return json.loads(b)


def verify(b, pin):
    check(
        len(b) == pin["bytes"] and sha256(b).hexdigest() == pin["sha256"],
        "Object differs from the recorded version",
    )


def object_bytes(root, key, pin, fetch=False):
    """Use only keys from the pinned roster. Never overwrite a cache entry."""
    check(
        key.startswith("PHerc") and "/surface-volumes/" in key and ".zarr/2/" in key,
        "Not a layer object",
    )
    parts = key.split("/")
    check(
        all(n not in ("", ".", "..") and "\\" not in n and ":" not in n for n in parts),
        "Invalid key",
    )
    path = root
    for part in parts:
        path = path / part
        check(not path.is_symlink(), "Use a mirror without symbolic links")
    size = pin["bytes"]
    if path.exists():
        check(
            path.is_file() and path.stat().st_size == size,
            "Local object has wrong size or type",
        )
        with path.open("rb") as f:
            b = f.read(size + 1)
        verify(b, pin)
        return b
    check(
        fetch, "Missing local object. Check the mirror or fetch a separate trial copy."
    )
    url = BASE + key
    with urlopen(url, timeout=45) as r:
        check(r.geturl() == url and r.status == 200, "Unexpected response")
        b = r.read(size + 1)
    verify(b, pin)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(b)
    return b


class Inputs:
    def __init__(self, cache=None, fetch=False):
        meta = document("sources.json", SOURCES)
        self.objects = meta["objects"]
        self.cache = cache
        self.fetch = fetch
        self.seen = set()
        self.data = None
        if cache is None:
            check(not fetch, "Use --cache with --fetch")
            self.data = (DATA / "sums.u16").read_bytes()
            verify(self.data, meta["sums"])
        else:
            check(not cache.is_symlink(), "Use a dedicated cache folder")

    def read(self, key):
        self.seen.add(key)
        return object_bytes(self.cache, key, self.objects[key], self.fetch)

    def window(self, record, win):
        keys = list(layers.required(record, win))
        absent = [k for k in keys if self.objects[k].get("missing")]
        if absent:
            # Preserve acquisition failures. A later version cannot be mixed in.
            if self.cache is not None:
                for k in keys:
                    if k not in absent:
                        self.read(k)
            return {"failure": "missing input object", "pixels": 0}, None, None
        if self.cache is not None:
            return layers.evaluate(record, win, self.read)

        def tile(role, rc):
            meta = record["layers"][role]
            key = layers.tile_key(meta, rc)
            self.seen.add(key)
            offset = self.objects[key]["offset"]
            s = np.frombuffer(self.data, dtype="<u2", offset=offset, count=128**2)
            return s.reshape(128, 128) / float(meta["shape"][0])

        stack, mask = layers.crops(record, win, tile)
        return layers.grade(stack, mask), stack, mask


def run(inputs, segment=None, stratum=None):
    rows, pictures = [], []
    expected = document("scores.json", SCORES)
    index = {(v["segment"], v["stratum"]): v for v in expected["rows"]}
    for s, w in layers.windows():
        if segment is not None and s["segment"] != segment:
            continue
        if stratum is not None and w["stratum"] != stratum:
            continue
        stats, image, mask = inputs.window(s, w)
        row = {**layers.address(s, w), **stats}
        check(
            layers.rounded(row) == index[(s["segment"], w["stratum"])],
            "Result does not match the snapshot",
        )
        rows.append(row)
        pictures.append((image, mask))
    check(bool(rows), "No selected windows. Use --list for valid pairs and strata.")
    result = layers.rounded({"rows": rows, "summary": layers.summarize(rows)})
    if segment is None:
        check(result == expected, "Unexpected study summary")
    return result, pictures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--segment", help="restrict to one public segment ID")
    p.add_argument(
        "--stratum", type=int, choices=range(1, 9), help="one zone of that segment"
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="list selected windows and failures without opening any images",
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="read original published layer chunks under this mirror root",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="get missing known objects in a dedicated example cache, up to 228 MB",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="print every result and grouped summaries as JSON",
    )
    p.add_argument(
        "--gallery",
        type=Path,
        help="write a new standalone HTML comparison of this selection",
    )
    args = p.parse_args()
    if args.stratum is not None and args.segment is None:
        p.error("--stratum requires --segment")
    if args.fetch and args.cache is None:
        p.error("--fetch requires --cache")
    if args.list:
        for row in document("scores.json", SCORES)["rows"]:
            if args.segment and args.segment != row["segment"]:
                continue
            if args.stratum and args.stratum != row["stratum"]:
                continue
            print(
                row["sample"],
                row["segment"],
                row["stratum"],
                row["tile"],
                row.get("failure", "scored"),
            )
        return
    try:
        doc, pictures = run(Inputs(args.cache, args.fetch), args.segment, args.stratum)
        if args.gallery:
            from paired_view import gallery

            data = gallery(doc, pictures)
            with args.gallery.open("xb") as f:
                f.write(data)
        if args.all:
            print(json.dumps(doc, indent=2, allow_nan=False))
        else:
            for row in doc["rows"]:
                line = row.get("failure") or "  ".join(
                    f"{k} {r:.4f}" for k, r in row["detail"].items()
                )
                print(row["sample"], row["segment"], row["stratum"], line)
            a = doc["summary"]["all"]["detail"]
            print(
                f"{a['scored']} of {a['planned']} scored. All recorded outcomes reproduced."
            )
            if a["scored"]:
                d = a["affine"]
                counts = ", ".join(
                    f"{d[key]} {noun if d[key] == 1 else key}"
                    for key, noun in (
                        ("wins", "win"),
                        ("ties", "tie"),
                        ("losses", "loss"),
                    )
                )
                print(f"Local versus affine on texture detail: {counts}.")
            print("This checks published render texture. No labels were scored.")
    except (ValueError, OSError, RuntimeError) as e:
        p.exit(
            1,
            "Stopped. "
            + (
                str(e)
                if isinstance(e, ValueError)
                else "Check cache access, connectivity and output filename."
            )
            + "\n",
        )


if __name__ == "__main__":
    main()
