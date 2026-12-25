"""Snapshot unsuperseded source grids for the ten additional reconstructions.

The published snapshot is the reproducible input. Discovery is a separate
maintenance step and will only write to a new file.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from mesh import FILES, ORIGIN, RESULTS, get_file

EXTRA = RESULTS / "selected" / "sources.json"


def resolve(catalog):
    volumes = json.loads((RESULTS / "expansion" / "sources.json").read_text())
    records = {}
    for name, reg in volumes.items():
        for ident, seg in catalog[name].get("segments", {}).items():
            for item in seg["data"]:
                if (
                    item["type"] != "tifxyz-transformed"
                    or item["parameters"]["target_volume"] != reg["old_id"]
                ):
                    continue
                if item.get("properties", {}).get("superseded_by"):
                    continue
                path = item["origins"][0]["path"]
                key = name + "/" + ident
                if (
                    not path.startswith(name + "/segments/" + ident)
                    or ".." in path
                    or not path.endswith(".tifxyz/")
                    or key in records
                ):
                    raise ValueError(f"Unsupported or duplicate path {path}")
                records[key] = {"path": path, "sha256": {}}
    return dict(sorted(records.items()))


def download(records):
    jobs = [(key, info, fn) for key, info in records.items() for fn in FILES]
    with ThreadPoolExecutor(4) as pool:
        for key, name, digest in pool.map(get_file, jobs):
            records[key]["sha256"][name] = digest
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--discover",
        type=Path,
        help="Write a new manifest instead of using existing pins.",
    )
    args = ap.parse_args()
    if args.discover:
        if args.discover.exists():
            ap.error("Choose an unused output path")
        r = requests.get(ORIGIN + "metadata.min.json", timeout=30)
        r.raise_for_status()
        data = download(resolve(r.json()["samples"]))
        args.discover.write_text(json.dumps(data, indent=2) + "\n")
    else:
        data = download(json.loads(EXTRA.read_text()))
    print("Verified", len(data), "source grids")
