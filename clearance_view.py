# SPDX-License-Identifier: MIT
"""Build or verify the offline PHerc1667 field explorer from two pinned JSON files."""

from __future__ import annotations

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "results" / "clearance"
PAGE = BASE / "explore.html"
PINS = {
    "fields.json": "855b74ae2723917f1d97fb727b5ad630c43d72307ddee20649c44cda1001af92",
    "witnesses.json": "ab669aa384c9b8fdf3676220a8b02e4c83a1bbc1cbf3ee61e2160689a0f73f91",
}
WRAPS = ("w013", "w018", "w023", "w028", "w029", "w031")
# Fields, joint positions, screened fields, screened positions.
EXPECTED = {
    "w023": (52, 589349, 18, 233005),
    "w028": (42, 401932, 0, 0),
    "w031": (73, 594493, 16, 186305),
}
PITCH = 2.399


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(folder, name):
    data = (folder / name).read_bytes()
    require(sha256(data).hexdigest() == PINS[name], f"Different audit file {name}")
    return json.loads(data)


def address(rc):
    return len(rc) == 2 and all(type(i) is int and i >= 0 for i in rc)


def geometry(pair, key):
    a, b = pair["candidate_xyz"], pair["other_xyz"]
    require(
        len(a) == len(b) == 3
        and all(math.isfinite(i) and i > 0 for i in (*a, *b))
        and abs(math.dist(a, b) * PITCH - pair[key]) < 1e-7,
        "Inconsistent scan distance",
    )


def check(fields, witnesses):
    seen = set()
    for field in fields:
        wrap, pos = field["case"], field["origin"]
        key = (wrap, *pos)
        require(
            wrap in EXPECTED
            and address(pos)
            and all(i % 128 == 0 for i in pos)
            and key not in seen
            and 0 < field["joint"] <= 128**2,
            "Unexpected field address or support",
        )
        seen.add(key)
        for kind in ("tile", "context"):
            area = field[kind]
            require(
                sorted(area["dist"]) == list(WRAPS)
                and area["missing"] >= 0
                and area["count"] > 0,
                "Incomplete control screen",
            )
            for source, pair in area["dist"].items():
                geometry(pair, "um")
                s = pair["surface_lower"]
                require(
                    address(pair["candidate_rc"])
                    and address(pair["other_rc"])
                    and 0 <= s <= pair["um"] <= field["tile"]["dist"][source]["um"]
                    and abs(max(0, s - 120 * PITCH) - pair["depth_lower"]) < 1e-7,
                    "Invalid control bound or address",
                )
        halo = field["context"]
        keep = not halo["missing"] and all(
            p["depth_lower"] > 250 for p in halo["dist"].values()
        )
        require(field["strict"] is keep, "Inconsistent clearance decision")
    for wrap, expected in EXPECTED.items():
        rows = [f for f in fields if f["case"] == wrap]
        kept = [f for f in rows if f["strict"]]
        counts = tuple(
            n for t in (rows, kept) for n in (len(t), sum(f["joint"] for f in t))
        )
        require(counts == expected, "Unexpected field census")
        entry = witnesses["candidates"][wrap]
        require(
            entry["n"] == counts[1] and not entry["missing"], "Witness census changed"
        )
    pairs = []
    for wrap, meta in witnesses["candidates"].items():
        for source, pair in meta["witnesses"].items():
            geometry(pair, "nearest")
            require(
                source in witnesses["references"]
                and wrap != source
                and address(pair["candidate"])
                and address(pair["old"])
                and (wrap, *(i // 128 * 128 for i in pair["candidate"])) in seen
                and pair["phase_low"] - 1e-7
                <= pair["nearest"]
                <= pair["phase_high"] + 1e-7,
                "Invalid witness",
            )
            pairs.append(dict(case=wrap, source=source, **pair))
    pairs.sort(key=lambda x: x["nearest"])
    require(
        len(pairs) == 4
        and pairs[0]["case"] == "w028"
        and pairs[0]["source"] == "w023"
        and pairs[0]["candidate"] == [6359, 2639]
        and pairs[0]["old"] == [7320, 2939]
        and round(pairs[0]["nearest"], 2) == 56.95,
        "Unexpected witness set",
    )
    return {
        "fields": fields,
        "pairs": pairs,
        "sources": WRAPS,
        "pitch": PITCH,
        "pins": PINS,
    }


def build(audit=BASE / "audit"):
    obj = check(pinned(audit, "fields.json"), pinned(audit, "witnesses.json"))
    raw = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))
    template = (HERE / "clearance.html.in").read_text(encoding="utf-8")
    script = (HERE / "clearance_app.js").read_text(encoding="utf-8")
    require(
        template.count("@@DATA@@") == template.count("@@SCRIPT@@") == 1
        and "</script" not in script.lower(),
        "Invalid HTML template",
    )
    return (
        template.replace("@@SCRIPT@@", script)
        .replace("@@DATA@@", raw.replace("<", "\\u003c"))
        .encode("utf-8")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--verify", action="store_true", help="Rebuild in memory and compare"
    )
    action.add_argument("--output", type=Path, help="Write to a new path instead")
    args = parser.parse_args()
    try:
        data = build()
        if args.verify:
            require(
                PAGE.read_bytes() == data, "Explorer differs from the pinned rebuild"
            )
        else:
            with (args.output or PAGE).open("xb") as out:
                out.write(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{sha256(data).hexdigest()}  {len(data)} bytes")


if __name__ == "__main__":
    main()
