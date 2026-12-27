# SPDX-License-Identifier: MIT
"""Plan, verify and assemble one small historical image and annotation crop for Villa."""

import argparse
import re
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory

from canvas_guard import Refused, index, lookup, sha
from historical_reader import inventory, require
from mirror_index import CREDIT, DEMO, PIN, profile_data, text, unpack
import mirror_s3

EXAMPLE = (5423, 3153, 97, 129)
MAX_SIDE = 512


def windows():
    for row in index():
        yield row["sample"], row["segment"]


def plan(segment=DEMO, window=EXAMPLE):
    """Choose a zero-based rectangle in the historical level-2 raster."""
    row = lookup(index(), segment)
    p = profile_data()[segment]
    d, h, w = p["shape"]
    require(
        len(window) == 4 and all(type(n) is int for n in window),
        "Expected row, column, height and width.",
    )
    y, x, a, b = window
    require(
        1 <= a <= MAX_SIDE
        and 1 <= b <= MAX_SIDE
        and 0 <= y <= h - a
        and 0 <= x <= w - b,
        "Choose a rectangle inside level 2, up to 512 rows and 512 columns.",
    )
    label = row["labels"]["key"].rsplit("/", 1)[0] + "/"
    image = row["target"]["key"] + "/2/"
    items = []

    def add(k, role, **meta):
        require(
            not k.startswith("/")
            and all(
                t not in ("", ".", "..") and ":" not in t and "\\" not in t
                for t in k.split("/")
            ),
            "Unsafe inventory path.",
        )
        items.append(dict(key=k, role=role, **meta))

    for k, digest, size in inventory(row):
        add(k, "header", size=size, sha256=digest)
    add(image + ".zarray", "header", **p["level2"])
    for k, spec in p["headers"].items():
        add(label + k, "header", **spec)
    for k, spec in p["annotations"].items():
        add(label + k, k.split(".")[0], **spec)
    cells = unpack(p)
    for i in range(y // 128, (y + a - 1) // 128 + 1):
        for j in range(x // 128, (x + b - 1) // 128 + 1):
            offset = i * p["grid"][1] + j
            n, etag = cells[offset]
            key = image + p["separator"].join(map(str, (0, i, j)))
            record = {"size": n, "tile": [i, j]}
            if n:
                record["etag"] = etag
            if str(offset) in p["known"]:
                record["sha256"] = p["known"][str(offset)]
            add(key, "image", **record)
    require(
        len(items) == len({v["key"] for v in items}) and len(items) <= 54,
        "Unexpected dependency set.",
    )
    return {
        "credit": CREDIT,
        "listing": PIN,
        "sample": row["sample"],
        "segment": segment,
        "volume": row["volume"],
        "level": 2,
        "window": list(window),
        "image_shape": [d, a, b],
        "objects": items,
    }


def local(root, spec):
    """Return verified-size bytes or a reason. Do not follow links inside a mirror."""
    if root is None:
        return "missing", None
    target = root
    for name in spec["key"].split("/"):
        target = target / name
        try:
            m = target.lstat()
        except FileNotFoundError:
            return "missing", None
        if stat.S_ISLNK(m.st_mode):
            raise Refused("Symbolic link in mirror. Use an ordinary directory tree.")
        if target != root / spec["key"]:
            require(stat.S_ISDIR(m.st_mode), "Expected an ordinary mirror directory.")
    require(stat.S_ISREG(m.st_mode), "Expected an ordinary mirror file.")
    if m.st_size != spec["size"]:
        return "wrong size", None
    with target.open("rb") as f:
        raw = f.read(spec["size"] + 1)
    if len(raw) != spec["size"]:
        return "wrong size", None
    return "present", raw


def remote(spec):
    """Refuse changed, incomplete or unexpected versions before accepting a body."""
    meta = mirror_s3.head(spec["key"])
    require(
        all(meta[k] == spec[k] for k in ("size", "etag", "crc64") if k in spec),
        "Public metadata changed. Review this version before use.",
    )
    return meta


def fits(data, spec, meta=None):
    if data is None or len(data) != spec["size"]:
        return False
    if "sha256" in spec and sha(data) != spec["sha256"]:
        return False
    if "crc64" in spec and mirror_s3.crc64(data) != spec["crc64"]:
        return False
    if meta is not None and mirror_s3.crc64(data) != meta["crc64"]:
        return False
    return any(k in spec for k in ("sha256", "crc64")) or meta is not None


def check_item(spec, root, online, fetch, donor=None):
    """Never use ETags as checksums. An unverified object is not an invitation to fill."""
    if spec["size"] == 0:
        return "unlisted", None
    reason, raw = local(root, spec)
    meta = None
    if raw is not None:
        if "sha256" not in spec and "crc64" not in spec:
            if not online:
                return "needs checksum", None
            meta = remote(spec)
        if fits(raw, spec, meta):
            return "reused", raw
        reason = "checksum mismatch"
    if donor is not None:
        _, candidate = local(donor, spec)
        if candidate is not None:
            if "sha256" not in spec and "crc64" not in spec:
                if not online:
                    return "needs checksum", None
                meta = meta or remote(spec)
            if fits(candidate, spec, meta):
                return "donor after " + reason, candidate
    if not fetch:
        return reason, None
    meta = meta or remote(spec)
    data = mirror_s3.fetch(spec["key"], meta)
    require(fits(data, spec, meta), "Public data disagree with the expected object.")
    return "downloaded after " + reason, data


def base_path(path):
    if path is None:
        return None
    path = Path(path)
    require(
        path.is_dir() and not path.is_symlink(),
        "Use an ordinary mirror directory above the sample folders.",
    )
    return path.resolve(strict=True)


def destination(out, root):
    p = Path(out)
    require(
        p.name not in ("", ".", "..")
        and not p.is_symlink()
        and not p.exists()
        and p.parent.is_dir(),
        "Choose a new output directory under an existing parent.",
    )
    p = p.parent.resolve(strict=True) / p.name
    require(
        root is None or not p.is_relative_to(root),
        "Keep the output outside the source mirror.",
    )
    return p


def use_receipt(doc, path):
    """Use only image checksums from an explicitly trusted earlier output for this exact crop."""
    if path is None:
        return doc
    path = Path(path)
    require(
        not path.is_symlink() and path.is_file(), "Expected an ordinary receipt file."
    )
    with path.open("rb") as f:
        raw = f.read(262145)
    require(len(raw) <= 262144, "Receipt too large.")
    try:
        prev = json.loads(raw)
        require(
            all(
                prev[k] == doc[k]
                for k in (
                    "listing",
                    "segment",
                    "window",
                    "level",
                    "volume",
                    "image_shape",
                )
            )
            and prev["summary"]["complete"] is True,
            "Use a complete receipt for this crop and snapshot.",
        )
        for s, t in zip(doc["objects"], prev["objects"], strict=True):
            require(all(t[k] == v for k, v in s.items()), "Different receipt object.")
            pin = t["verified_sha256"]
            require(
                re.fullmatch("[a-f0-9]{64}", pin) and pin == s.get("sha256", pin),
                "Wrong receipt checksum.",
            )
            if s["role"] == "image":
                s.setdefault("sha256", pin)
    except (IndexError, ValueError, KeyError, TypeError, RecursionError):
        raise Refused(
            "Invalid receipt. Use a trusted patch.json for this exact crop."
        ) from None
    doc["trusted_receipt_sha256"] = sha(raw)
    return doc


def stage(doc, root, folder, online=False, fetch=False, donor=None):
    doc.pop("summary", None)
    for item in doc["objects"]:
        item.pop("verified_sha256", None)
        item.pop("state", None)
    missing = any(s["size"] == 0 for s in doc["objects"])
    # Resolve the listing first. Never transfer other objects for an unsupported rectangle.
    for s in doc["objects"]:
        if not s["size"]:
            state, data = "unlisted", None
        elif missing:
            state, data = "not checked", None
        elif root is None and not fetch:
            state, data = "planned", None
        else:
            try:
                state, data = check_item(s, root, online or fetch, fetch, donor)
            except (OSError, ValueError, Refused) as exc:
                raise Refused(
                    "Could not verify "
                    + s["key"]
                    + ". Check the source version, network and mirror access. No fill was assumed."
                ) from exc
        s["state"] = state
        if data is not None:
            s["verified_sha256"] = sha(data)
            if folder is not None:
                p = folder / s["key"]
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as f:
                    f.write(data)
    objects = doc["objects"]
    doc["summary"] = {
        "objects": len(objects),
        "listed_bytes": sum(s["size"] for s in objects),
        "unlisted": sum(s["state"] == "unlisted" for s in objects),
        "donated": sum(s["state"].startswith("donor after") for s in objects),
        "reused": sum(s["state"] == "reused" for s in objects),
        "downloaded": sum(s["state"].startswith("downloaded") for s in objects),
        "downloaded_bytes": sum(
            s["size"] for s in objects if s["state"].startswith("downloaded")
        ),
        "verified": sum("verified_sha256" in s for s in objects),
        "complete": all("verified_sha256" in s for s in objects),
    }
    return doc


def arrays(root, doc, mode):
    from mirror_decode import compare, decode, native

    require(doc["summary"]["complete"], "The crop is incomplete.")
    row = lookup(index(), doc["segment"])
    y, x, a, b = doc["window"]
    return {"direct": decode, "villa": native, "compare": compare}[mode](
        root, row, (y, x), (a, b)
    )


def measure(values):
    return {
        name: {
            "shape": list(a.shape),
            "nonzero": int(a.astype(bool).sum()),
            "sha256": sha256(a.tobytes()).hexdigest(),
        }
        for name, a in values.items()
    }


@contextmanager
def scratch(parent=None):
    with TemporaryDirectory(dir=parent, prefix=".pair-") as tmp:
        yield Path(tmp)


def read_patch(
    mirror, segment=DEMO, window=EXAMPLE, *, mode="direct", online=False, receipt=None
):
    """Verify a fixed-size local snapshot and return its arrays. No writes to the mirror."""
    require(mode in ("direct", "villa", "compare"), "Choose direct, villa or compare.")
    with scratch() as folder:
        doc = stage(
            use_receipt(plan(segment, window), receipt),
            base_path(mirror),
            folder,
            online,
        )
        return arrays(folder, doc, mode)


def run(
    segment=DEMO,
    window=EXAMPLE,
    *,
    mirror=None,
    donor=None,
    receipt=None,
    online=False,
    fetch=False,
    out=None,
    mode=None,
):
    root = base_path(mirror)
    donor = base_path(donor)
    require(
        donor is None or (root is not None and out is not None),
        "Use --donor with --mirror and a new --out.",
    )
    require(receipt is None or root is not None, "Use --receipt with --mirror.")
    require(not fetch or out is not None, "Fetching requires --out NEW_DIRECTORY.")
    require(
        not (out is not None or mode or online) or (root is not None or fetch),
        "Use --mirror or --fetch with these options.",
    )
    require(mode in (None, "direct", "villa", "compare"), "Unexpected decoder.")
    target = destination(out, root) if out is not None else None
    if donor is not None:
        destination(out, donor)
    doc = use_receipt(plan(segment, window), receipt)
    if target is None and not mode:
        return stage(doc, root, None, online)
    with scratch(target.parent if target else None) as folder:
        stage(doc, root, folder, online, fetch, donor)
        if not doc["summary"]["complete"]:
            return doc
        if mode:
            import numpy as np

            values = arrays(folder, doc, mode)
            doc["decoder"] = mode
            doc["arrays"] = measure(values)
            if target:
                with (folder / "patch.npz").open("xb") as f:
                    np.savez_compressed(f, **values)
        if target:
            require(
                not target.exists() and not target.is_symlink(),
                "Output appeared during verification. Choose a new folder.",
            )
            target.mkdir(mode=0o700)
            # The receipt is written last. A partial output never passes as a finished transfer.
            for src in sorted(folder.iterdir()):
                require(
                    src.name in (doc["sample"], "patch.npz"),
                    "Unexpected file in scratch directory.",
                )
                src.rename(target / src.name)
            with (target / "patch.json").open("x", encoding="utf-8", newline="\n") as f:
                f.write(text(doc))
    return doc


def summary(doc):
    q = doc["summary"]
    desc = (
        f"{doc['sample']} {doc['segment']}, level 2. Row, column, height, width: "
        + ", ".join(map(str, doc["window"]))
    )
    lines = [
        desc,
        f"{q['objects']} required objects. {q['listed_bytes']:,} listed bytes.",
    ]
    if q["unlisted"]:
        lines.append(
            "STOP. Image tile absent from the listing. Fill is unknown. No requests made."
        )
    elif doc["objects"][0]["state"] == "planned":
        lines.append(
            "Plan only. Use --mirror DIR to check or --fetch --out trial to build a partial store."
        )
    else:
        lines.append(
            f"{q['verified']} verified. {q['reused']} reused. {q['downloaded']} downloaded ({q['downloaded_bytes']:,} bytes)."
        )
        if q["donated"]:
            lines.append(f"{q['donated']} copied from the second mirror.")
        if q["complete"]:
            lines.append("Verified this crop only. Do not read outside it.")
        else:
            lines.append(
                "STOP. For an image needing a checksum, add --online. For missing or damaged files add --fetch --out NEW_DIR."
            )
    for s in doc["objects"]:
        if s["state"] not in ("planned", "reused", "not checked") and not (
            s["state"] == "downloaded after missing" and q["downloaded"] == q["objects"]
        ):
            lines.append(s["state"] + ": " + s["key"])
    for name, a in doc.get("arrays", {}).items():
        lines.append(f"{name}: {a['nonzero']:,} nonzero values, shape {a['shape']}.")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--list",
        action="store_true",
        help="Show the 16 segment IDs and level-2 dimensions",
    )
    p.add_argument("--segment", default=None, help="Published 14-digit ID from --list")
    p.add_argument(
        "--window",
        type=int,
        nargs=4,
        metavar=("ROW", "COL", "HEIGHT", "WIDTH"),
        help="Zero-based level-2 rectangle, maximum 512 by 512",
    )
    p.add_argument(
        "--mirror", type=Path, help="Read-only local root above PHerc... folders"
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="Query public checksums for other image tiles. No data payloads.",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Get only required missing or mismatched data into a new output",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New partial mirror and receipt, plus patch.npz when decoding",
    )
    p.add_argument(
        "--decode",
        choices=["direct", "villa", "compare"],
        help="Decode locally, optionally check both readers",
    )
    p.add_argument(
        "--donor",
        type=Path,
        help="Read missing or damaged objects from this second mirror first",
    )
    p.add_argument(
        "--receipt",
        type=Path,
        help="Trust your own earlier patch.json for offline image hashes on the same crop",
    )
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.list:
            require(
                not (
                    a.segment
                    or a.window
                    or a.mirror
                    or a.receipt
                    or a.donor
                    or a.online
                    or a.fetch
                    or a.out
                    or a.decode
                ),
                "Use --list by itself.",
            )
            profiles = profile_data()
            rows = [
                {"sample": n, "segment": s, "shape": profiles[s]["shape"]}
                for n, s in windows()
            ]
            print(
                text(rows).rstrip()
                if a.json
                else "\n".join(
                    f"{r['sample']} {r['segment']} {r['shape']}" for r in rows
                )
            )
            return 0
        require(not a.segment or a.window, "Supply --window for an explicit segment.")
        doc = run(
            a.segment or DEMO,
            a.window if a.window is not None else EXAMPLE,
            mirror=a.mirror,
            donor=a.donor,
            receipt=a.receipt,
            online=a.online,
            fetch=a.fetch,
            out=a.out,
            mode=a.decode,
        )
        print(text(doc).rstrip() if a.json else summary(doc))
        q = doc["summary"]
        return (
            0
            if q["complete"] or (not q["unlisted"] and a.mirror is None and not a.fetch)
            else 1
        )
    except Refused as exc:
        print("Stopped.", exc, file=sys.stderr)
    except ImportError:
        print(
            "Stopped. Install the dependencies for this decoder, or omit --decode.",
            file=sys.stderr,
        )
    except (OSError, RuntimeError, ValueError):
        print(
            "Stopped. Check access, object formats and the pinned reader. No output is complete without patch.json.",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
