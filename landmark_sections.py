"""Link each supported location to a real historical and December CT section."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atlas_sections import footprints, stations
from landmark_query import Lookup, ROOT
from local_source import checked

SAMPLE = "PHerc0343"
PINS = "34edbf7b35752007185fffc88235148df027da9b28b4ac03a417a4f7d91a957e"


def choose(lookup):
    """Closest accepted center to each raw rectangle center, without looking at CT scores."""
    result = []
    for info in lookup.doc["boxes"]:
        box = info["id"]
        cells = sorted(lookup.cells[box])
        if not cells:
            continue
        xy = np.asarray(info["raw_xyxy"]).reshape(2, 2).mean(0)
        rc = np.array(cells)
        uv = (lookup.uv[tuple(rc.T)] + lookup.uv[tuple((rc + 1).T)]).mean(1) * 10
        dist = np.sum((uv[:, ::-1] - xy) ** 2, axis=1)
        index = int(np.argmin(dist))
        r, c = cells[index]
        result.append((r, c, f"Box {box}"))
    return result


def build(cache, fetch):
    rows = choose(Lookup())
    pins = json.loads(checked(ROOT / "section_inputs.json", PINS))
    if json.loads(json.dumps(footprints(SAMPLE, rows))) != pins["cubes"]:
        raise ValueError("Unexpected section footprint")
    data = stations(SAMPLE, rows, cache, fetch=fetch, pins=pins["ranges"])
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing, pinned CT byte ranges from the open data collection",
    )
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument("--verify", action="store_true")
    flags.add_argument("--output", type=Path)
    args = cli.parse_args()
    data = build(args.cache, args.fetch)
    if args.verify:
        if data != (ROOT / "sections.json").read_bytes():
            raise ValueError("Paired section bytes or geometry changed")
    else:
        with args.output.open("xb") as f:
            f.write(data)
    print(f"{len(json.loads(data))} section pairs verified against pinned CT inputs.")


if __name__ == "__main__":
    main()
