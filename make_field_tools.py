# SPDX-License-Identifier: MIT
"""Build or verify the compact field workflow ZIP from a full checkout."""

from __future__ import annotations

import argparse
import json
import os
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
DESTINATION = Path("results/locator/field-tools.zip")
SAMPLES = ("PHerc0009B", "PHerc0139", "PHerc0211", "PHerc0814", "PHerc1447")
MODULES = (
    "coarse",
    "ct",
    "expand_measure",
    "field_desktop",
    "field_locator",
    "field_project",
    "field_return",
    "field_starter",
    "get_grids",
    "inspect_surface",
    "mesh",
    "project_check",
    "register",
    "selected_support",
    "support",
)
FILES = (
    "DATA.md",
    "FIELD_DESKTOP.md",
    "FIELD_KIT.md",
    "LICENSE",
    "requirements.txt",
    "volumes.json",
    "results/coverage/masks.json",
    "results/expansion/sources.json",
    "results/inspection/index.json",
    "results/locator/starters.zip",
    "results/projects/remote.json",
)
MASKS_PIN = "338562cfef646aca1aca0e57a068c6f41b5becea0af2638f1949c735c9bcb8f3"
STARTERS_PIN = "44eb0e9537f158b1f11fdee4ff3e094a551272a26b9051dff42e9790e2fb7ffe"


def digest(data):
    return sha256(data).hexdigest()


def sources(root):
    """Explicit allowlist plus the 94 registered support maps in the pinned manifest."""
    root = Path(root).resolve()

    def read(name):
        path = root / name
        if (
            path.resolve() != path
            or not path.is_file()
            or path.stat().st_size > 3_000_000
        ):
            raise ValueError(f"Missing, linked or oversized member: {name}")
        return path.read_bytes()

    files = {name: read(name) for name in FILES}
    files["README.md"] = read("QUICK_FIELD.md")
    for item in MODULES:
        files[item + ".py"] = read(item + ".py")
    masks = files["results/coverage/masks.json"]
    if (
        digest(masks) != MASKS_PIN
        or digest(files["results/locator/starters.zip"]) != STARTERS_PIN
    ):
        raise ValueError("Different support manifest or starter archive")
    manifest = json.loads(masks)["samples"]
    if set(manifest) != set(SAMPLES):
        raise ValueError("Unexpected samples")
    for sample in SAMPLES:
        name = f"results/selected/{sample}.json"
        files[name] = read(name)
        for row in manifest[sample]["grids"]:
            seg = row["segment"]
            if (
                not re.fullmatch("[0-9]{14}", seg)
                or row["mask"] != f"{sample}/{seg}.png"
            ):
                raise ValueError("Unrecognized support map name")
            path = f"results/coverage/{sample}/{seg}.png"
            data = read(path)
            if path in files or digest(data) != row["mask_sha256"]:
                raise ValueError(f"Duplicate or changed support mask: {path}")
            files[path] = data
    if sum(k.endswith(".png") for k in files) != 94:
        raise ValueError("Expected exactly 94 support maps")
    return files


def build(root=HERE):
    files = sources(root)
    files["SHA256SUMS"] = "".join(
        digest(b) + "  " + k + "\n" for k, b in sorted(files.items())
    ).encode("utf-8")
    buf = BytesIO()
    # Already-compressed PNG and nested starter data predominate. Stored entries
    # keep exact reproduction independent of the local zlib implementation.
    with ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name, (2026, 12, 26, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_STORED)
    return buf.getvalue()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    choices = p.add_mutually_exclusive_group()
    choices.add_argument(
        "--verify",
        action="store_true",
        help="Compare the existing ZIP offline without changing it",
    )
    choices.add_argument(
        "--replace",
        action="store_true",
        help="Regenerate the release ZIP after changing a listed source",
    )
    args = p.parse_args(argv)
    try:
        raw = build()
        target = HERE / DESTINATION
        if target.resolve() != target:
            raise ValueError("Refusing a linked archive or output directory")
        if args.verify:
            if target.read_bytes() != raw:
                raise ValueError("Field tools ZIP differs from this checkout")
        else:
            if os.path.lexists(target) and not args.replace:
                raise FileExistsError(
                    "Archive exists. Check it with --verify or regenerate explicitly with --replace"
                )
            with TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / target.name
                staged.write_bytes(raw)
                if args.replace:
                    staged.replace(target)
                else:
                    os.link(staged, target)
        print(f"{DESTINATION} · {len(raw):,} bytes · SHA-256 {digest(raw)}")
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
