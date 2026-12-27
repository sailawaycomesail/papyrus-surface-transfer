# SPDX-License-Identifier: MIT
"""Recover a pinned PHerc0343P block from another byte range. Offline by default."""

import argparse
import hashlib
import json
from http.client import HTTPException
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/range/recovery.json"
PIN = "30e220c1ad6e2730b7acf06344d9a5a3f07f745c4d6346f9ec2ccc8e4e334598"
PREFIX = "PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/" + PREFIX
N = 128**3
EXAMPLE = "26/17/26"


class Refused(ValueError):
    """A precondition failed. Never substitute fill or a partial block."""


def require(ok, message):
    if not ok:
        raise Refused(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plan():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    require(sha(raw) == PIN, "Changed recovery plan. Use the matching release.")
    return json.loads(raw)["results"]


def key(indices):
    return "/".join(map(str, indices))


def file_name(slab):
    return "-".join(map(str, slab["outer"])) + f"-{slab['begin']}.raw"


def safe(path):
    path = Path(path).absolute()
    require(".." not in path.parts, "Use a directory without parent traversal.")
    for entry in [*reversed(path.parents), path]:
        require(not entry.is_symlink(), "Use a directory without symbolic links.")
    return path


def check(data, size, digest):
    require(len(data) == size, "Wrong byte count.")
    require(sha(data) == digest, "Wrong SHA-256. Check the scan version.")
    return data


def local(path, size, digest):
    p = safe(path)
    require(p.is_file() and p.stat().st_size == size, "Missing file or wrong size.")
    with p.open("rb") as f:
        metadata = os.fstat(f.fileno())
        require(
            stat.S_ISREG(metadata.st_mode) and metadata.st_size == size,
            "Unexpected file.",
        )
        return check(f.read(size + 1), size, digest)


def deposit(path, data):
    """Publish complete bytes exclusively, also if another process races this one."""
    p = safe(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=p.parent) as folder:
        temp = Path(folder) / "data"
        with temp.open("xb") as stream:
            stream.write(data)
        os.link(temp, p)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise Refused("Unexpected redirect.")


def read_range(slab, cache, fetch=False):
    path = safe(Path(cache) / file_name(slab))
    size, digest = slab["size"], slab["sha256"]
    if path.exists():
        return local(path, size, digest)
    require(fetch, "Missing range. Use --fetch with a separate cache to retrieve it.")
    span = f"bytes={slab['begin']}-{slab['end']}"
    url = BASE + key(slab["outer"])
    req = Request(url, headers={"Range": span, "Accept-Encoding": "identity"})
    with build_opener(NoRedirect()).open(req, timeout=60) as r:
        require(
            r.status == 206 and r.geturl() == url, "Server did not provide this range."
        )
        expected = f"bytes {slab['begin']}-{slab['end']}/{(128 * slab['m']) ** 3}"
        require(
            r.headers.get("Content-Range") == expected,
            "Wrong byte range or source size.",
        )
        require(
            r.headers.get("Content-Encoding", "identity") == "identity",
            "Encoded response.",
        )
        data = check(r.read(size + 1), size, digest)
    deposit(path, data)
    return data


def extract(slab, source, q):
    """Map an absolute native address to row spans inside the larger object."""
    m = slab["m"]
    side = 128 * m
    require(m in (2, 4) and len(source) == 128 * side**2, "Bad slab.")
    local_zyx = [i * 128 - j * side for i, j in zip(q, slab["outer"], strict=True)]
    z, y, x = local_zyx
    require(
        len(local_zyx) == 3 and all(0 <= v <= side - 128 for v in local_zyx),
        "Outside object.",
    )
    require(z * side**2 == slab["begin"], "Wrong slab.")
    out = bytearray()
    for k in range(128):
        start = (k * side + y) * side + x
        for i in range(start, start + 128 * side, side):
            out.extend(source[i : i + 128])
    require(len(out) == N, "Incomplete extraction.")
    return bytes(out)


def choices(rows, requested, edge=None):
    # Only fixed, known exact matches are eligible for a requested recovery.
    found = [
        (slab, c) for slab in rows for c in slab["cases"] if key(c["q"]) == requested
    ]
    require(found, "Unknown key. See --list for measured keys.")
    usable = [
        (s, c)
        for s, c in found
        if c["exact"] and (edge is None or s["m"] * 128 == edge)
    ]
    require(
        usable,
        "No verified exact replacement for this key and source. Use the original.",
    )
    return sorted(usable, key=lambda pair: pair[0]["size"])


def verified_block(cache, requested=EXAMPLE, *, fetch=False, edge=None):
    """Return one verified byte string. No output store is created."""
    selected = choices(plan(), requested, edge)
    # Prefer locally available sources, then the smallest download. Never ignore damage.
    slab, c = min(
        selected, key=lambda pair: not safe(Path(cache) / file_name(pair[0])).exists()
    )
    data = read_range(slab, cache, fetch)
    return check(extract(slab, data, c["q"]), N, c["reference_sha256"])


def replay(cache, fetch=False, reference=None):
    cases = []
    accepted = set()
    rows = plan()
    for slab in rows:
        data = read_range(slab, cache, fetch)
        for c in slab["cases"]:
            q = c["q"]
            name = key(q)
            raw = extract(slab, data, q)
            digest = sha(raw)
            equal = digest == c["reference_sha256"]
            require(
                digest == c["candidate_sha256"] and equal == c["exact"],
                "Candidate mismatch.",
            )
            other = q.copy()
            other[2] = (q[2] // slab["m"]) * slab["m"] + (q[2] + 1) % slab["m"]
            tests = {
                "first_bytes_equal": sha(data[:N]) == c["reference_sha256"],
                "adjacent_x_equal": sha(extract(slab, data, other))
                == c["reference_sha256"],
            }
            require(all(c[k] == v for k, v in tests.items()), "Control changed.")
            require(
                N - raw.count(0) == c["candidate_nonzero"], "Nonzero count changed."
            )
            case = dict(
                key=name,
                source=key(slab["outer"]),
                edge=128 * slab["m"],
                sha256=digest,
                exact=equal,
                **tests,
            )
            if reference is not None:
                native = local(
                    Path(reference) / PREFIX / name, N, c["reference_sha256"]
                )
                delta = sum(x != y for x, y in zip(native, raw, strict=True))
                extra = sum(x == 0 and y != 0 for x, y in zip(native, raw, strict=True))
                missing = sum(
                    x != 0 and y == 0 for x, y in zip(native, raw, strict=True)
                )
                counts = {
                    "different": delta,
                    "candidate_only_zeros": missing,
                    "reference_only_zeros": extra,
                    "both_nonzero_different": delta - extra - missing,
                    "reference_nonzero": N - native.count(0),
                }
                require(
                    all(c[k] == v for k, v in counts.items()),
                    "Reference counts changed.",
                )
                case.update(counts)
            if equal:
                accepted.add(name)
            cases.append(case)
    return {
        "range_bytes": sum(s["size"] for s in rows),
        "comparisons": len(cases),
        "exact": sum(c["exact"] for c in cases),
        "unique_keys": len({c["key"] for c in cases}),
        "recovered": sorted(accepted),
        "verified_original_counts": reference is not None,
        "cases": cases,
    }


def restore(cache, requested, out, *, fetch=False, edge=None):
    target = safe(out)
    require(
        not target.exists() and target.parent.is_dir(),
        "Choose a new output in an existing directory.",
    )
    require(
        not safe(cache).is_relative_to(target),
        "Keep the range cache outside the output.",
    )
    data = verified_block(cache, requested, fetch=fetch, edge=edge)
    target.mkdir()
    deposit(target / PREFIX / requested, data)
    return data


def plate(cache, reference):
    """Render an exact case and an adjacent failed comparison. No remote calls."""
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont

    slab = next(s for s in plan() if s["outer"] == [13, 8, 13] and s["begin"] == 0)
    data = read_range(slab, cache)
    bad, good = slab["cases"]
    originals = [
        local(Path(reference) / PREFIX / key(c["q"]), N, c["reference_sha256"])
        for c in [bad, good]
    ]
    fail, match = [extract(slab, data, c["q"]) for c in [bad, good]]
    require(
        originals[1] == match
        and sha(fail) == bad["candidate_sha256"]
        and originals[0] != fail,
        "Wrong comparison inputs.",
    )
    z = 14
    area = slice(z * 128**2, (z + 1) * 128**2)
    expect = sum(a != b for a, b in zip(originals[0][area], fail[area], strict=True))
    require(expect == 1568 and bad["different"] == 126144, "Wrong slice difference.")
    panel = Image.new("RGB", (1040, 1480), "#f8f6ed")
    draw = ImageDraw.Draw(panel)
    ink, green, red, muted = "#123637", "#016455", "#963b1c", "#3b5859"

    def text(x, y, label, size, color=ink, right=False):
        font = ImageFont.load_default(size=size)
        anchor = "rt" if right else "lt"
        box = draw.textbbox((x, y), label, font=font, anchor=anchor)
        require(
            min(box) > 0
            and box[2] < 1040
            and box[3] < 1480
            and box[2] - box[0] < (978 if x == 34 and not right else 465),
            label,
        )
        draw.text((x, y), label, fill=color, font=font, anchor=anchor)

    def draw_slice(x, y, raw, mark=False):
        pixels = Image.frombytes("L", (128, 128), raw[area]).convert("RGB")
        if mark:
            changed = bytes(
                255 if a != b else 0
                for a, b in zip(raw[area], originals[0][area], strict=True)
            )
            pixels.paste((248, 128, 62), mask=Image.frombytes("L", (128, 128), changed))
        panel.paste(pixels.resize((456, 456), Image.Resampling.NEAREST), (x, y))

    text(34, 24, "PHerc0343P   /   8.64 MICRONS   /   SOURCE 0/13/8/13", 23, green)
    text(34, 68, "One range, two different outcomes", 49)
    text(34, 139, "Native key 26/17/26", 32, green)
    text(34, 191, "First 2 MiB read as a cube", 28, red)
    text(550, 191, "Correct rows from the range", 28, green)
    draw_slice(34, 235, data[:N])
    draw_slice(550, 235, match)
    text(34, 711, "Wrong layout", 28, red)
    text(550, 711, "All 2,097,152 bytes match", 28, green)
    text(34, 782, "Neighboring key 26/16/26", 32, red)
    text(34, 836, "Native reference", 28, ink)
    text(550, 836, "Candidate with differences", 28, red)
    draw_slice(34, 881, originals[0])
    draw_slice(550, 881, fail, True)
    text(
        34,
        1355,
        "Orange marks 1,568 differences on slice 14. Reject the whole block.",
        28,
        red,
    )
    text(
        34,
        1404,
        "Both rows show local Z = 14 at original 8-bit contrast. The check uses every slice.",
        23,
        muted,
    )
    text(
        34,
        1450,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   OpenAI Codex",
        21,
        green,
    )
    stream = BytesIO()
    panel.save(stream, format="PNG", compress_level=9)
    return stream.getvalue()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list",
        action="store_true",
        help="List the known exact native keys and available sources",
    )
    mode.add_argument("--key", help="Native 128-cube key, e.g. 26/17/26")
    mode.add_argument(
        "--all",
        action="store_true",
        help="Replay all 29 comparisons. Writes no output store",
    )
    mode.add_argument(
        "--plate",
        type=Path,
        help="Save a new comparison PNG. Requires a local range, --reference and Pillow",
    )
    p.add_argument(
        "--cache", type=Path, help="Separate directory for downloaded ranges"
    )
    p.add_argument(
        "--fetch", action="store_true", help="Download missing pinned ranges"
    )
    p.add_argument(
        "--edge",
        type=int,
        choices=(256, 512),
        help="Select an available source edge for --key",
    )
    p.add_argument(
        "--out", type=Path, help="Write the verified block under a new directory"
    )
    p.add_argument(
        "--reference",
        type=Path,
        help="Prior local CT cache above PHerc0343P, for --all or --plate",
    )
    p.add_argument(
        "--json", action="store_true", help="Emit machine-readable results for --all"
    )
    a = p.parse_args(argv)
    if (a.out or a.edge) and a.key is None:
        p.error("--out and --edge require --key")
    if a.json and not a.all:
        p.error("--json requires --all")
    if a.reference and not (a.all or a.plate):
        p.error("--reference requires --all or --plate")
    if a.fetch and (a.list or a.plate):
        p.error("--fetch requires --key or --all")
    if not a.list and not a.cache:
        p.error("Specify --cache for this mode")
    if a.plate and not a.reference:
        p.error("--plate requires --reference")
    try:
        if a.list:
            rows = plan()
            for k in sorted(
                {key(c["q"]) for s in rows for c in s["cases"] if c["exact"]}
            ):
                print(
                    k,
                    "from",
                    ", ".join(
                        f"{key(s['outer'])} ({128 * s['m']} edge, {s['size'] // 2**20} MiB)"
                        for s, c in choices(rows, k)
                    ),
                )
        elif a.all:
            doc = replay(a.cache, a.fetch, a.reference)
            if a.json:
                print(json.dumps(doc, indent=2))
            else:
                print(
                    f"{doc['exact']} of {doc['comparisons']} comparisons exact. {len(doc['recovered'])} of {doc['unique_keys']} unique keys recoverable."
                )
                print(
                    "Native counts checked."
                    if a.reference
                    else "Compared to pinned native digests. No native files read."
                )
        elif a.plate:
            deposit(a.plate, plate(a.cache, a.reference))
            print("Saved the comparison.")
        else:
            if a.out:
                raw = restore(a.cache, a.key, a.out, fetch=a.fetch, edge=a.edge)
            else:
                raw = verified_block(a.cache, a.key, fetch=a.fetch, edge=a.edge)
            print("Verified", PREFIX + a.key, len(raw), "bytes, SHA-256", sha(raw))
            print(
                "Wrote one object only. This is a partial store."
                if a.out
                else "No output store written."
            )
    except Refused as e:
        p.exit(1, "Stopped. " + str(e) + "\n")
    except (OSError, EOFError, ImportError, HTTPException) as e:
        p.exit(
            1,
            "Stopped. Check paths, permissions, dependencies and connection. "
            + type(e).__name__
            + "\n",
        )


if __name__ == "__main__":
    main()
