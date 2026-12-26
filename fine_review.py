# SPDX-License-Identifier: MIT
"""Build or check the standalone PHerc0343P two-cohort review."""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

from fine_compare import ROOT, displayed, load, replay, require
from fine_scores import PLACEMENTS, SIGNALS, scores
from fine_select import metadata

TEMPLATE = Path(__file__).with_suffix(".html.in")
REVIEW = ROOT / "review.html"
ORDER = ("spatial", "pilot")
MAPS = ("detail", *SIGNALS, *PLACEMENTS)


def bundle(data, group, studies, arrays=None, packed=None):
    """Rebuild the reference tables from authenticated scores. Verify every display byte."""
    records = data["samples"][group]
    sites = studies[group]["rows"]
    require(
        [(r["id"], r["cell_rc"]) for r in sites]
        == [(r["id"], r["cell_rc"]) for r in records],
        "Site order changed",
    )
    if arrays is not None:
        require(
            arrays["ids"].tolist() == [r["id"] for r in sites]
            and arrays["cell_rc"].tolist() == [r["cell_rc"] for r in sites],
            "Wrong cache order",
        )
    images = {}
    for key in MAPS:
        width = 80 if key == "detail" else 20
        if arrays is None:
            raw = base64.b64decode(packed[key]["pixels"], validate=True)
        else:
            raw = displayed(key, arrays[key]).tobytes()
        length = 5 * width * width
        require(len(raw) == length * len(sites), "Unexpected display length")
        for i, record in enumerate(records):
            cell = raw[i * length : (i + 1) * length]
            require(
                sha256(cell).hexdigest() == record["display_u8"][key],
                f"Altered {key} at {record['id']}",
            )
        images[key] = {
            "pixels": base64.b64encode(raw).decode("ascii"),
            "sha256": sha256(raw).hexdigest(),
            "width": width,
        }
    return {
        "rows": sites,
        "images": images,
        "scores": scores(records),
        "zero": [r["zero_stencils"] for r in records],
    }


def build(cache=None):
    """With no CT cache, extract only the existing page's pixel blocks for verification."""
    spec = load()
    studies = metadata()["studies"]
    template = TEMPLATE.read_text(encoding="utf-8")
    before, after = template.split("%%DATA%%")
    if cache is None:
        page = REVIEW.read_bytes().decode("utf-8")
        require(page.startswith(before) and page.endswith(after), "HTML shell changed")
        stored = json.loads(page[len(before) : -len(after)])
        require(len(stored) == 2, "Expected two cohorts")
    data = []
    for i, name in enumerate(ORDER):
        if cache is None:
            row = bundle(spec, name, studies, packed=stored[i]["images"])
        else:
            _, arrays = replay(cache, name, fetch=False)
            row = bundle(spec, name, studies, arrays=arrays)
        data.append(row)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True)
    require("<" not in payload, "Unsafe script data")
    return (before + payload + after).encode("utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--verify",
        action="store_true",
        help="Check the released page against the pinned crops, scores and template.",
    )
    choice.add_argument(
        "--out",
        type=Path,
        metavar="NEW.html",
        help="Build a new page using a populated CT cache.",
    )
    cli.add_argument(
        "--cache",
        type=Path,
        help="Rerender every site from the cache. No network access.",
    )
    args = cli.parse_args()
    if args.out and (
        args.cache is None
        or args.out.suffix != ".html"
        or args.out.exists()
        or args.out.is_symlink()
        or not args.out.parent.is_dir()
    ):
        cli.error("--out requires --cache and a new .html in an existing directory")
    try:
        body = build(args.cache)
        if args.verify:
            require(
                REVIEW.read_bytes() == body,
                "Generated review differs from the released file",
            )
        else:
            with args.out.open("xb") as f:
                f.write(body)
        print(
            json.dumps(
                {
                    "sha256": sha256(body).hexdigest(),
                    "bytes": len(body),
                    "verified": args.verify,
                    "ct_replayed": args.cache is not None,
                }
            )
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
