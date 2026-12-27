# SPDX-License-Identifier: MIT
"""Reproduce a missing image and damaged label in an isolated example, never in a working store."""

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from canvas_guard import Refused, sha
from historical_reader import local_assets, require
from mirror_index import CREDIT, DATA, text
from paired_patch import DEMO, EXAMPLE, measure, read_patch, run


def inspect_missing(path):
    """Deliberately bypass the guard on the temporary missing-image control only."""
    label, image, _ = local_assets(path, DEMO)
    with label.open_paired(image=image, level=2) as reader:
        fields = reader.read(EXAMPLE[:2], EXAMPLE[2:]).targets
        im, ink = fields["image"], fields["label"]
        require(
            im.valid.all() and ink.valid.all(), "The pinned reader behavior changed."
        )
        return {
            "image": im.data[0].copy(),
            "label": ink.data[0].copy(),
            "supervision": ink.masks["supervision"][0].copy(),
            "validation": ink.masks["validation"][0].copy(),
        }


def plate(before, after):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    page = Image.new("RGB", (1040, 888), "#f8f7f1")
    draw = ImageDraw.Draw(page)
    ink, teal, rust, gray = "#102f34", "#006958", "#973d1e", "#365459"

    def write(x, y, t, size, color=ink, limit=976):
        font = ImageFont.load_default(size=size)
        box = draw.textbbox((x, y), t, font=font, anchor="lt")
        require(
            0 <= box[0] <= box[2] <= 1040
            and 0 <= box[1] <= box[3] <= 888
            and box[2] - box[0] <= limit,
            "Caption overflow.",
        )
        draw.text((x, y), t, font=font, fill=color, anchor="lt")

    write(
        32,
        27,
        "PHerc0009B    /    LEVEL 2    /    ROW 5,423    /    COLUMN 3,153",
        22,
        teal,
    )
    write(32, 72, "One missing tile, 723,978 zeros", 51)
    write(32, 144, "Villa marked the whole crop valid in both reads.", 29, gray)
    for x, a, name, note, color in [
        (32, before, "Incomplete copy", "6,642 image positions lost", rust),
        (548, after, "Repaired copy", "All 12,513 positions match", teal),
    ]:
        write(x, 212, name, 34, color, 461)
        mean = a[46:63].astype(np.int64).sum(axis=0)
        view = np.clip(((mean - 17 * 50) * 255 + 17 * 65) // (17 * 130), 0, 255).astype(
            np.uint8
        )
        page.paste(
            Image.fromarray(view).resize((460, 346), Image.Resampling.NEAREST), (x, 267)
        )
        write(x, 635, note, 25, color, 463)
    write(32, 710, "All 109 image layers match the complete copy after repair.", 30)
    write(
        32,
        763,
        "Mean of layers 46 to 62, clipped to 50 to 180. The omission was deliberate.",
        24,
        gray,
    )
    write(
        32,
        837,
        "Vesuvius Challenge and contributors   /   CC BY-NC 4.0   /   OpenAI Codex",
        21,
        gray,
    )
    dest = BytesIO()
    page.save(dest, format="PNG", compress_level=9)
    return dest.getvalue()


def snapshot(root):
    return {
        p.relative_to(root).as_posix(): (sha(p.read_bytes()), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def replay(source, fetch=False):
    import numpy as np

    expected = read_patch(source, mode="compare")
    with TemporaryDirectory() as t:
        scratch = Path(t)
        damaged = scratch / "mirror"
        initial = run(mirror=source, out=damaged)
        require(
            initial["summary"]["complete"], "The example source needs to be complete."
        )
        obj = initial["objects"]
        missing = next(s["key"] for s in obj if s.get("tile") == [42, 25])
        corrupt = next(s["key"] for s in obj if s["role"] == "inklabels")
        (damaged / missing).unlink()
        before = inspect_missing(damaged)
        diff = {k: int(np.count_nonzero(before[k] != v)) for k, v in expected.items()}
        require(
            diff
            == {"image": 81 * 82 * 109, "label": 0, "supervision": 0, "validation": 0}
            and not before["image"][:, :81, 47:].any(),
            "Unexpected missing tile behavior.",
        )
        # Keep the size. The damaged label never reaches the native decoder.
        with (damaged / corrupt).open("r+b") as f:
            f.seek(100)
            value = f.read(1)
            f.seek(100)
            f.write(bytes([value[0] ^ 1]))
        hashes = snapshot(damaged)
        check = run(mirror=damaged)
        failed = {
            s["key"]: s["state"] for s in check["objects"] if s["state"] != "reused"
        }
        require(
            failed == {missing: "missing", corrupt: "checksum mismatch"},
            "Expected two refusals.",
        )
        fixed = run(
            mirror=damaged, donor=source, out=scratch / "repaired", mode="compare"
        )
        require(
            fixed["arrays"] == measure(expected) and fixed["summary"]["donated"] == 2,
            "Repair mismatch.",
        )
        if fetch:
            remote = run(
                mirror=damaged, fetch=True, out=scratch / "remote", mode="compare"
            )
            require(
                remote["arrays"] == fixed["arrays"]
                and remote["summary"]["downloaded"] == 2
                and remote["summary"]["downloaded_bytes"] == 1890402,
                "Unexpected download or recovery.",
            )
        require(hashes == snapshot(damaged), "The damaged example changed.")
        report = {
            "credit": CREDIT,
            "segment": DEMO,
            "window": list(EXAMPLE),
            "conditions": "Local deliberate omission of one image tile. Separate same-size corruption of a label shard before repair.",
            "valid_positions": 97 * 129,
            "before": measure(before),
            "after": fixed["arrays"],
            "differences": diff,
            "refusals": failed,
            "damaged": check["summary"],
            "local_repair": fixed["summary"],
            "required_replacement_bytes": sum(
                s["size"] for s in obj if s["key"] in failed
            ),
        }
        return text(report).encode(), plate(before["image"], expected["image"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mirror", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Also restore the two example files from public S3 (1,890,402 bytes)",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Write the comparison to a new directory instead of verifying",
    )
    args = p.parse_args()
    try:
        report, img = replay(args.mirror, args.fetch)
        if args.out:
            args.out.mkdir()
        for k, b in [("repair.json", report), ("preview.png", img)]:
            if args.out:
                with (args.out / k).open("xb") as f:
                    f.write(b)
            else:
                require(b == (DATA / k).read_bytes(), "Example differs from " + k)
            print(k, len(b), sha(b))
        if args.fetch:
            print("Public repair verified. 31 objects reused and 2 downloaded.")
    except Refused as exc:
        p.exit(1, "Stopped. " + str(exc) + "\n")
    except (ImportError, RuntimeError, OSError, ValueError):
        p.exit(
            1,
            "Stopped. Check the example, output path, network and reader dependencies.\n",
        )


if __name__ == "__main__":
    main()
