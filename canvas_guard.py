# SPDX-License-Identifier: MIT
"""Look up or preflight local Zarr headers for 16 historical Vesuvius ink/render pairs."""

import argparse
import hashlib
import json
from pathlib import Path

INDEX_SHA256 = "2c9ee34a43099015d1360236a6c7ec09c7437c49b21346348205c2c68d7697ef"
INDEX = Path(__file__).with_name("canvas_pairs.json")
LIMIT = 65536


class Refused(Exception):
    """Only fixed, shareable messages go here. Never echo local paths or header values."""


def read(path, name):
    try:
        if path.is_symlink() or not path.is_file():
            raise Refused(f"Missing or nonregular {name}. Supply an ordinary file.")
        with path.open("rb") as f:
            data = f.read(LIMIT + 1)
    except (OSError, ValueError):
        raise Refused(f"Cannot read {name}. Check access.") from None
    if len(data) > LIMIT:
        raise Refused(f"Oversize {name}. Expected at most 64 KiB.")
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


def index(path=INDEX):
    data = read(path, "canvas_pairs.json").replace(b"\r\n", b"\n")
    if sha(data) != INDEX_SHA256:
        raise Refused(
            "Index mismatch. Restore canvas_pairs.json from the same release as this script."
        )
    return json.loads(data)["pairs"]


def lookup(rows, segment):
    matches = [r for r in rows if r["segment"] == segment]
    if len(matches) != 1:
        raise Refused(
            "Segment outside the 16 pinned cases. Use --list to see supported sets."
        )
    return matches[0]


def identify(rows, labels):
    data = read(labels / "zarr.json", "label zarr.json")
    token = sha(data)
    matches = [r for r in rows if r["labels"]["zarr_json_sha256"] == token]
    if len(matches) != 1:
        raise Refused(
            "Unrecognized label descriptor. Check the 20260918 inklabels.zarr copy and --list."
        )
    row = matches[0]
    if json.loads(data)["attributes"]["canvas_size"] != row["labels"]["canvas_yx"]:
        raise Refused("Label canvas disagrees with the pinned dimensions.")
    return row


def classify(row, folder):
    # Basenames distinguish revision suffixes. Both hashes bind the rest of the
    # header information, even when another segment uses this same basename.
    roles = [
        kind
        for kind in ("target", "replacement")
        if folder.name == Path(row[kind]["key"]).name
    ]
    if len(roles) != 1:
        raise Refused(
            "Unexpected render directory name. Keep the catalog basename and revision suffix."
        )
    role = roles[0]
    record = row[role]
    attrs = read(folder / ".zattrs", "render .zattrs")
    array = read(folder / "0" / ".zarray", "render 0/.zarray")
    if sha(attrs) != record["zattrs_sha256"] or sha(array) != record["zarray_sha256"]:
        raise Refused(
            "Render headers differ from the pinned copy. Check segment, revision and byte integrity."
        )
    shape = json.loads(array)["shape"]
    if (
        shape != record["shape_zyx"]
        or shape[1:] != json.loads(attrs)["canvas_size"][::-1]
    ):
        raise Refused("Render axis metadata disagrees with the index.")
    if role == "target" and shape[1:] != row["labels"]["canvas_yx"]:
        raise Refused("Target and label dimensions disagree.")
    return role


def check(rows, labels, candidates):
    result = {"status": "refuse"}
    if len(rows) == 1:
        result["pair"] = rows[0]
    try:
        row = identify(rows, labels)
        result["pair"] = row
        roles = []
        for i, folder in enumerate(candidates, 1):
            try:
                roles.append(classify(row, folder))
            except Refused as e:
                raise Refused(f"Candidate {i}. {e}") from None
        if "target" not in roles:
            raise Refused(
                "Only the replacement is present. Obtain the historical target before pairing."
            )
        if roles.count("target") != 1:
            raise Refused("Ambiguous copies. Supply the historical target once.")
        result.update(status="pass", selected_candidate=roles.index("target") + 1)
    except Refused as e:
        result["reason"] = str(e)
    return result


def describe(result):
    row = result.get("pair")
    if row:
        print(
            f"{row['sample']}  {row['segment']}  volume {row['volume']}  {row['resolution_um']} um"
        )
    if result["status"] == "pass":
        print(
            f"PASS  Candidate {result['selected_candidate']} matches the pinned headers. Data and registration remain unchecked."
        )
    elif result["status"] == "refuse":
        print("STOP ", result["reason"])
    else:
        print("LOOKUP  Catalog only. No local headers checked.")
    if row:
        print("Labels    ", row["labels"]["key"])
        print("Use       ", row["target"]["key"], " YX", row["target"]["shape_zyx"][1:])
        print(
            "Avoid     ",
            row["replacement"]["key"],
            " YX",
            row["replacement"]["shape_zyx"][1:],
        )
        print(
            "Target retain_until", row["target"]["retain_until"], " (catalog snapshot)"
        )
        if row["canvas_offset_yx"] is not None:
            print(
                "Published offset (dy, dx)",
                row["canvas_offset_yx"],
                "  Check alignment before sampling.",
            )
        else:
            print("Native labels. No offset declared here.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "stores",
        metavar="STORE",
        type=Path,
        nargs="*",
        help="Local inklabels.zarr then one or more render .zarr directories",
    )
    parser.add_argument(
        "--segment", help="Look up a segment, or constrain a local check"
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="Mirror root above PHerc* directories. Checks the expected target only.",
    )
    parser.add_argument(
        "--list", action="store_true", help="Display all 16 catalog pairs"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable results"
    )
    args = parser.parse_args(argv)
    if args.list and (args.stores or args.segment is not None or args.cache):
        parser.error("--list takes no catalog selectors or stores")
    if args.cache and args.stores:
        parser.error("use --cache or explicit stores")
    if len(args.stores) == 1:
        parser.error("supply the label store followed by at least one render store")
    if not (args.stores or args.list or args.cache or args.segment is not None):
        parser.error("use --list, --segment ID, --cache ROOT or LABEL.zarr RENDER.zarr")
    try:
        rows = index()
        if args.segment is not None:
            rows = [lookup(rows, args.segment)]
        if args.stores:
            results = [check(rows, args.stores[0], args.stores[1:])]
        elif args.cache:
            results = [
                check(
                    [r],
                    args.cache / r["labels"]["key"],
                    [args.cache / r["target"]["key"]],
                )
                for r in rows
            ]
        else:
            results = [{"status": "lookup", "pair": r} for r in rows]
    except Refused as e:
        results = [{"status": "refuse", "reason": str(e)}]
    if args.json:
        print(json.dumps(results, sort_keys=True, indent=2))
    else:
        for item in results:
            describe(item)
    return int(any(item["status"] == "refuse" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
