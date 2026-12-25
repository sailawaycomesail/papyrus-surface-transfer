"""Build an offline, area-level comparison of fixed and overlapping predictions."""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from eight_metrics import CONTEXTS, METHODS, _check, _components

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "eight"
BIN = 4
CHANNELS = (
    "support",
    "mark",
    "common",
    "guard",
    "native",
    "wide",
    "smooth",
    "restored",
    "lost",
    "primary_fixed",
    "primary_overlap",
    *(f"{m}_{c}" for m in METHODS for c in CONTEXTS),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _pair(values):
    result = [values["ap"], values["auroc"]]
    require(
        result == [None, None]
        or all(type(v) in (int, float) and 0 <= v <= 1 for v in result),
        "Invalid ranking values",
    )
    return result


def _table(row, methods):
    return {m: [_pair(row[c][m]) for c in CONTEXTS] for m in methods}


def _stats(report, group, key=None):
    def get(panel):
        table = report[panel][group]
        return table if key is None else table[key]

    primary, common = get("primary"), get("common")
    out = {"primary": _table(primary, ("guard",)), "common": _table(common, METHODS)}
    if group != "macro":
        out.update(
            total=int(get("coverage")["n_supervised"]),
            retained=[int(primary["n_supervised"]), int(common["n_supervised"])],
        )
    return out


def aggregate(case, origin, where):
    """One component only. Store no source-pixel addresses, labels or CT."""
    tile, u, v = where
    require(len(tile) > 0, "Empty area")
    r = (origin[tile, 0] + u) // BIN
    c = (origin[tile, 1] + v) // BIN
    top, left = int(r.min()), int(c.min())
    h, w = int(r.max()) - top + 1, int(c.max()) - left + 1
    require(h * w <= 8_000_000, "Unexpected area dimensions")
    address, index, size = np.unique(
        (r - top) * w + c - left, return_inverse=True, return_counts=True
    )
    cells = len(address)
    require(int(size.max()) <= BIN * BIN, "Overlapping source pixels")

    def count(select):
        return np.bincount(index[select], minlength=cells)

    def mean(method, context, select, denominator):
        scores = case[context][method][where][select]
        require(
            np.all((scores >= 0) & (scores <= 1)), "Invalid score on a retained center"
        )
        sums = np.bincount(index[select], weights=scores, minlength=cells)
        return np.rint(255 * sums / np.maximum(1, denominator)).astype("u1")

    valid = {m: case["valid"][m][where] for m in METHODS}
    require(
        valid["raw"].all() and valid["reference"].all(),
        "Unexpected raw or reference gate",
    )
    retained = np.logical_and.reduce(list(valid.values()))
    guard, native = valid["guard"], valid["native"]
    # 0 is suppressed support, 1 is no strict majority, 2 is a positive majority.
    # A code gives neither the marked count nor its subcell positions.
    mark = np.where(
        size >= 8, 1 + (2 * count(case["labels"][where]) > size).astype("u1"), 0
    )
    common_n, guard_n = count(retained), count(guard)
    data = [
        size,
        mark,
        common_n,
        guard_n,
        count(native),
        count(valid["wide"]),
        count(valid["smooth"]),
        count(guard & ~native),
        count(native & ~guard),
        *(mean("guard", ctx, guard, guard_n) for ctx in CONTEXTS),
        *(mean(m, ctx, retained, common_n) for m in METHODS for ctx in CONTEXTS),
    ]
    arrays = np.asarray(data, dtype=np.uint8)
    require(arrays.shape == (len(CHANNELS), cells), "Unexpected display channels")
    packed = address.astype("<u4").tobytes() + arrays.tobytes()
    require(len(packed) == 27 * cells, "Unexpected packed length")
    return {
        "start": [BIN * top, BIN * left],
        "shape": [h, w],
        "cells": cells,
        "total": int(size.sum()),
        "retained": [int(guard_n.sum()), int(common_n.sum())],
    }, packed


def pack(cases, report):
    """Construct a fixed allowlist of display values from the local input arrays."""
    areas = []
    payload = bytearray()
    segments = {}
    for s in sorted(cases):
        require(
            isinstance(s, str) and len(s) == 14 and s.isascii() and s.isdigit(),
            "Expected segment ID",
        )
        case = cases[s]
        rc = _check(case)
        require(not np.any(rc % 128), "Expected global 128-aligned origins")
        mask = case["mask"]
        component, starts = _components(mask, rc)
        ijk = np.nonzero(mask)
        for i, start in enumerate(starts):
            key = f"{s}/{i + 1}"
            require(
                report["area_index"][key] == {"segment": s, "first_rc": start},
                "Area identity differs",
            )
            keep = component == i
            meta, raw = aggregate(case, rc, tuple(a[keep] for a in ijk))
            stats = _stats(report, "areas", key)
            require(
                meta["total"] == stats["total"]
                and meta["retained"] == stats["retained"],
                "Area count differs",
            )
            areas.append(
                {
                    **meta,
                    "segment": s,
                    "area": i + 1,
                    "stats": stats,
                    "offset": len(payload) // 3 * 4,
                }
            )
            payload.extend(raw)
        segments[s] = _stats(report, "segments", s)
    require(len(areas) == len(report["area_index"]) and areas, "Unexpected area count")
    pooled = _stats(report, "pooled")
    require(
        sum(a["total"] for a in areas) == pooled["total"]
        and [sum(a["retained"][j] for a in areas) for j in range(2)]
        == pooled["retained"],
        "Pooled support differs",
    )
    return {
        "areas": areas,
        "segments": segments,
        "pooled": pooled,
        "macro": _stats(report, "macro"),
        "channels": list(CHANNELS),
        "methods": list(METHODS),
        "bin": BIN,
    }, bytes(payload)


def render(model, payload, *, synthetic=False):
    """Embed one uncompressed base64 store with independent area boundaries."""
    meta = {**model, "synthetic": synthetic}
    html = (HERE / "eight.html.in").read_text(encoding="utf-8")
    for key, value in {
        "APP": (HERE / "eight_app.js").read_text(encoding="utf-8"),
        "MODEL": json.dumps(meta, separators=(",", ":"), allow_nan=False).replace(
            "<", "\\u003c"
        ),
        "PAYLOAD": base64.b64encode(payload).decode("ascii"),
    }.items():
        token = "@@" + key + "@@"
        require(html.count(token) == 1, f"Missing or repeated {key} slot")
        html = html.replace(token, value)
    raw = html.encode("utf-8")
    require(
        len(raw) < 48 * 1024**2 and "@@" not in html, "Viewer size or template mismatch"
    )
    return raw


def build(cache):
    from eight_eval import arrays

    cases = arrays(cache, fetch=False)
    report = json.loads((ROOT / "metrics.json").read_bytes())
    model, payload = pack(cases, report)
    require(
        len(model["segments"]) == 3 and len(model["areas"]) == 7,
        "Unexpected study scope",
    )
    return render(model, payload)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--cache",
        required=True,
        type=Path,
        help="Existing, verified local annotation cache",
    )
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path, help="New standalone HTML file")
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild and compare with results/eight/view.html",
    )
    a = p.parse_args()
    try:
        raw = build(a.cache)
        if a.verify:
            require(
                raw == (ROOT / "view.html").read_bytes(), "Different offline viewer"
            )
        else:
            with a.output.open("xb") as f:
                f.write(raw)
    except (ValueError, KeyError, IndexError, OSError, BadZipFile) as exc:
        p.error(str(exc))
    print(
        "Verified" if a.verify else "Wrote", len(raw), "bytes", sha256(raw).hexdigest()
    )


if __name__ == "__main__":
    main()
