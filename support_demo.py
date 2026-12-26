# SPDX-License-Identifier: MIT
"""Check a PHerc0343P edit and optionally render it from the offline rescue kit."""

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path

import fine_projection as fine
import numpy as np
import support_render as tool
from field_return import require
from fieldmap_build import _separate
from local_source import checked, digest

HERE = Path(__file__).resolve().parent
MANIFEST = "results/support/example.json"
PIN = "25b39884158921a2c992de698478cc2ba8a38fb7703dc034d81758cfb18c20cc"


def info():
    return json.loads(checked(fine.check_path(HERE / MANIFEST), PIN))


def pristine(folder):
    """Authenticate the closed original, the two separate exports and both CT strips."""
    root = fine.check_path(folder)
    site = info()
    for suffix in ("-wal", "-shm", "-journal", "-owner"):
        p = root / "project" / ("surfaces.vcobj" + suffix)
        require(
            not (p.exists() or p.is_symlink()),
            "Use a fresh extraction. Never remove live store files.",
        )
    strips = {}
    for name, pin in site["files"].items():
        path = fine.check_path(root / name)
        require(
            path.is_file() and path.stat().st_size <= 3 * 1024**2,
            "Missing or oversized kit file " + name,
        )
        body = checked(path, pin)
        if name.startswith("context/"):
            strips[name] = body
    return site, strips


def restore(case, site, strips):
    """Reassemble and hash the full native envelope, then honor only the requested bounds."""
    plan = case.receipt["plan"]
    require(
        plan["status"] in ("extended", "unchanged"),
        "Unsupported edit. " + plan["reason"],
    )
    require(
        all(
            case.spec[k] == site[k]
            for k in ("origin_xyz", "shape_zyx", "segment", "center_rc", "ct_sha256")
        ),
        "Wrong project geometry",
    )
    ct = case.original_ct
    require(
        ct.dtype == np.uint8
        and list(ct.shape) == site["shape_zyx"]
        and digest(ct.tobytes()) == site["ct_sha256"],
        "Wrong source volume",
    )
    if plan["status"] == "unchanged":
        require(
            plan["origin_xyz"] == site["origin_xyz"]
            and plan["shape_zyx"] == site["shape_zyx"],
            "Changed original bounds",
        )
        return ct
    low, high = np.asarray(site["context"]["box_zyx"])
    start = np.asarray(site["origin_xyz"][::-1])
    stop = start + ct.shape
    z, _, x = ct.shape
    parts = [
        np.frombuffer(strips["context/" + key + ".u8"], np.uint8).reshape(z, count, x)
        for key, count in (("lo", start[1] - low[1]), ("hi", high[1] - stop[1]))
    ]
    full = np.concatenate([parts[0], ct, parts[1]], axis=1)
    require(
        np.array_equal(full.shape, high - low)
        and digest(full.tobytes()) == site["context"]["full_ct_sha256"],
        "Wrong CT extension",
    )
    a = np.asarray(plan["origin_xyz"][::-1])
    b = a + plan["shape_zyx"]
    require(
        np.all((low <= a) & (a <= start) & (stop <= b) & (b <= high)),
        "Requested extension exceeds the included CT strips",
    )
    return np.ascontiguousarray(
        full[tuple(slice(i, j) for i, j in zip(a - low, b - low, strict=True))]
    )


def run(
    folder=HERE,
    *,
    example=None,
    edit=None,
    include_rim=False,
    appimage=None,
    output=None,
):
    require(
        example is None or (edit is None and example in ("saved", "directed")),
        "Choose one example or one custom edit",
    )
    require(
        appimage is None or output is not None, "Supply --output to render with VC3D"
    )
    root = fine.check_path(folder)
    example = example or "directed"
    source = fine.check_path(root / (example + ".tifxyz") if edit is None else edit)
    if output is not None:
        output = fine.new_path(output)
        _separate(output, source)
        for name in (
            "project",
            "context",
            "directed.tifxyz",
            "saved.tifxyz",
            "results",
        ):
            _separate(output, root / name)
    site, strips = pristine(root)
    case = tool.inspect(
        root / "project",
        source,
        expected=site["field_sha256"],
        include_rim=edit is None or include_rim,
    )
    rec = case.receipt
    if edit is None:
        expected = site["examples"][example]
        require(
            all(rec[k] == expected[k] for k in ("edit_sha256", "changed_controls"))
            and rec["plan"]["status"] == expected["status"]
            and rec["plan"]["original"]["edited"]["outside"] == expected["outside"],
            "Saved example differs",
        )
    ct = restore(case, site, strips)
    if output is None:
        return dict(
            rec,
            rendered=False,
            source_cache_checked=False,
            render_ct_sha256=digest(ct.tobytes()),
        )
    return tool.write_stacks(case, ct, output, appimage=appimage)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "--folder", type=Path, default=HERE, help="Clean extracted rescue kit"
    )
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument(
        "--example",
        choices=("directed", "saved"),
        help="Directed (default) or center stroke",
    )
    choice.add_argument(
        "--edit", type=Path, help="Your closed store or untrimmed local TIFXYZ"
    )
    cli.add_argument(
        "--include-rim",
        action="store_true",
        help="Allow moving rim controls after parent checks",
    )
    cli.add_argument(
        "--output", type=Path, help="New output folder. Omit for verification only"
    )
    cli.add_argument(
        "--appimage", type=Path, help="Optional pinned Linux VC3D AppImage"
    )
    try:
        answer = run(**vars(cli.parse_args()))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        IndexError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as exc:
        cli.error(str(exc))
    print(json.dumps(answer, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
