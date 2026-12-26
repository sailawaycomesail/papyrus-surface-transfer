# SPDX-License-Identifier: MIT
"""Verify or rebuild the PHerc0343P two-chunk demo locally. Python standard library only.

--repack DIR reads an extracted sample. --mirror DIR instead reads the seven
original S3 keys under DIR/PHerc0343P, preserving the public key hierarchy.
Both modes require a new --output name. --verify ZIP checks every member.
Use the matching release copies of depth_check.py and LICENSE beside this file.
The builder never imports or runs the renderer and never uses the network.
"""

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
STAMP = (2026, 12, 26, 0, 0, 0)
README = """# Sample a real papyrus strip across two CT chunks

Extract the whole ZIP. Open a terminal in the folder containing this README and the included [depth_check.py](depth_check.py). The scan data for this window are already here. To run the example, enter this command with [uv](https://docs.astral.sh/uv/). The first run may download Python and three pinned packages. Nothing runs automatically.

```sh
uv run --python 3.14 depth_check.py source.tifxyz --store scan.zarr --window 81 72 6 6 --subdivide 20 --offsets -6 0 6 --output strip
```

Open **strip/report.html**. The three 101 × 101 planes in **strip/depth.tif** should contain 30,603 supported samples. The stack follows the surface at −51.84, 0 and +51.84 µm. Each layer crosses the same boundary between two source chunks. To repeat the example without overwriting the first result, run the same command with `--output strip2` at the end in place of `--output strip`. See the [Zarr guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.33.0/ZARR_STRIP.md) for details.

**This is a partial array.** Its header describes the full PHerc0343P scan. Only level-zero chunks `18/14/22` and `18/15/22` are present. Keep the hidden `.zarray` file and the original hierarchy. A generic Zarr reader may silently supply zeros for omitted chunks. Those zeros would not represent measurements. Do not change the origin to the corner of the supplied chunks.

The original [segment](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/meta.json) and [scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray) use global coordinates at 8.64 µm per voxel. The six-by-six window starts at control row 81, column 72, counted from zero. This is an existing development region. The example demonstrates local access and interpolation. It does not establish ink, sheet identity or registration accuracy.

Each source object is unchanged. Only the enclosing paths and subset selection differ. The two uint8 chunks are uncompressed once extracted. See [provenance.json](provenance.json) for all seven original URLs and SHA-256 pins. On Linux, run `sha256sum -c SHA256SUMS` in this folder to check the extraction.

## Credit and reuse

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri.* Vesuvius Challenge. Surface by Vesuvius Challenge segmentation contributors.

[Original data and citation](https://scrollprize.org/data#how-to-cite) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain these credits, links and change notes. OpenAI Codex agents assembled and checked this subset and wrote the software and instructions independently. The original software and text are covered by the [MIT license](LICENSE).
"""
PROVENANCE = {
    "sample": "PHerc0343P",
    "segment": "20250902170441",
    "volume_id": "20250521134555",
    "level": 0,
    "voxel_um": 8.64,
    "origin_xyz": [0, 0, 0],
    "shape_zyx": [5398, 5057, 5057],
    "source_format": "Uncompressed C-order uint8 Zarr v2 with slash keys",
    "partial": True,
    "source_files": {
        "source.tifxyz/x.tif": {
            "bytes": 83294,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/x.tif",
            "sha256": "bc80761d2bfef33542f0f7aeb062f4674df602a6abb6b0b9f888ea6cc0b9a191",
        },
        "source.tifxyz/y.tif": {
            "bytes": 83294,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/y.tif",
            "sha256": "13054930528f57fe02f31e846ac498abd350a7c5d3c4ccc660740d38dffe67a8",
        },
        "source.tifxyz/z.tif": {
            "bytes": 83294,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/z.tif",
            "sha256": "bd55a41e72f35974c794d6be3edcc77743f8a3b934f16ab387f4f7e18a46839d",
        },
        "source.tifxyz/meta.json": {
            "bytes": 296,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/meta.json",
            "sha256": "a25690c40102af6d11a468bc18a2fba6b7903ebd7ba0d95a08528f638457a69c",
        },
        "scan.zarr/.zarray": {
            "bytes": 238,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray",
            "sha256": "8b4ef9c53385287f9412318519362d0af381a97bcecc4d15122b8eb888bc842c",
        },
        "scan.zarr/18/14/22": {
            "bytes": 2097152,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/18/14/22",
            "sha256": "0c64c4cce402885233b0751981da487cbf02723a9a11f846a25e52648e3edfc9",
        },
        "scan.zarr/18/15/22": {
            "bytes": 2097152,
            "source": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/18/15/22",
            "sha256": "499d466bb9f1b11be7ce5bb514fbe575911dc8a9dbdad72075919cc65fa8cb58",
        },
    },
    "references": [
        {
            "url": "https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/results/slices/surface_bytes.json",
            "sha256": "b634d93ff8a065359030c93737143b3ebd122e1a5c1c629b9b496a956b6cb91f",
        },
        {
            "url": "https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/results/slices/plan.json",
            "sha256": "4b3ea568152aaf4e26728b13ad29f8b13ac622d47c48247d614f087f5732ddf7",
        },
        {
            "url": "https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/results/local/source.json",
            "sha256": "2a260b318d8e3ff9f44a5a1f75c2443d71da8984f6b084468a7eec38af36cdac",
        },
        {
            "url": "https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/results/local/scans.json",
            "sha256": "82a123d480f3c216ec8e0862f17b29d7bb88c52598195487da258452905d2a12",
        },
    ],
    "window_rc_hw": [81, 72, 6, 6],
    "subdivide": 20,
    "offsets_voxels": [-6, 0, 6],
    "development_region": {
        "segment_center_rc": [85, 75],
        "training_shard_zyx": [2, 1, 2],
        "historical_box_start_zyx": [2240, 1856, 2752],
        "historical_box_shape_zyx": [320, 192, 256],
    },
    "changes": "Two original CT objects and their original header, plus the original four-file historical TIFXYZ export. Byte-exact sources, renamed top-level folders. All other chunks intentionally omitted. Never treat unprovided chunks as measured zeros.",
    "credit": "Vesuvius Challenge and scan and segmentation contributors. OpenAI Codex agents selected this development example and assembled the subset. No determination of ink or sheet identity.",
    "source_credit": "https://scrollprize.org/data#how-to-cite",
    "license": {
        "name": "CC BY-NC 4.0",
        "url": "https://creativecommons.org/licenses/by-nc/4.0/",
    },
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def regular(path):
    p = Path(path).absolute()
    check(
        not any(q.is_symlink() for q in [p, *p.parents]),
        "Use paths without symbolic links",
    )
    return p


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extras():
    files = {
        "README.md": README.encode(),
        "provenance.json": (
            json.dumps(PROVENANCE, indent=2, sort_keys=True) + "\n"
        ).encode(),
    }
    # The seven input paths are the only bytes taken from an extraction or
    # mirror. Always use the local release sources, even if the input folder
    # contains a script with an identical name. Nothing here executes it.
    for name in ("depth_check.py", "LICENSE"):
        source = regular(HERE / name)
        check(
            source.is_file() and 0 < source.stat().st_size <= 1024**2,
            "Expected a small regular sibling file " + name,
        )
        files[name] = source.read_bytes()
    pins = {name: item["sha256"] for name, item in PROVENANCE["source_files"].items()}
    pins.update({key: digest(data) for key, data in files.items()})
    files["SHA256SUMS"] = "".join(
        f"{pin}  {key}\n" for key, pin in sorted(pins.items())
    ).encode()
    return files


def verify(path):
    path = regular(path)
    check(
        path.is_file() and path.stat().st_size < 6 * 1024**2,
        "Expected a small regular ZIP",
    )
    text = extras()
    inputs = PROVENANCE["source_files"]
    names = sorted([*inputs, *text])
    with zipfile.ZipFile(path) as arc:
        check(
            arc.namelist() == names and not arc.comment, "Unexpected archive inventory"
        )
        for entry in arc.infolist():
            name = entry.filename
            size = inputs[name]["bytes"] if name in inputs else len(text[name])
            check(
                entry.file_size == size
                and entry.orig_filename == name
                and entry.date_time == STAMP
                and entry.compress_type == zipfile.ZIP_DEFLATED
                and entry.external_attr == 0o100644 << 16
                and entry.create_system == 3
                and not any((entry.comment, entry.extra, entry.flag_bits)),
                "Unexpected member metadata for " + name,
            )
            raw = arc.read(entry)
            if name in inputs:
                check(
                    digest(raw) == inputs[name]["sha256"],
                    "Wrong input digest for " + name,
                )
            else:
                check(raw == text[name], "Release file differs for " + name)
    return {
        "members": len(names),
        "source_files": len(inputs),
        "sha256": digest(path.read_bytes()),
        "bytes": path.stat().st_size,
    }


def build(root, output, *, mirror=False):
    root, output = regular(root), regular(output)
    check(
        root.is_dir()
        and output.suffix == ".zip"
        and output.parent.is_dir()
        and not output.exists()
        and not output.resolve().is_relative_to(root.resolve()),
        "Choose a new .zip in an existing directory outside the inputs",
    )
    files = extras()
    for name, item in PROVENANCE["source_files"].items():
        key = item["source"].removeprefix(BASE) if mirror else name
        p = regular(root / key)
        check(
            p.is_file() and p.stat().st_size == item["bytes"],
            "Wrong or missing source file " + key,
        )
        raw = p.read_bytes()
        check(digest(raw) == item["sha256"], "Changed source file " + key)
        files[name] = raw
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "demo.zip"
        with zipfile.ZipFile(stage, "x") as arc:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(name, STAMP)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                arc.writestr(
                    info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6
                )
        result = verify(stage)
        output.hardlink_to(stage)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", type=Path, metavar="ZIP")
    action.add_argument("--repack", type=Path, metavar="EXTRACTED")
    action.add_argument("--mirror", type=Path, metavar="LOCAL_BUCKET_ROOT")
    parser.add_argument("--output", type=Path, metavar="NEW.zip")
    args = parser.parse_args()
    try:
        if args.verify is not None:
            check(args.output is None, "Omit --output when verifying")
            info = verify(args.verify)
        else:
            check(args.output is not None, "Supply --output NEW.zip")
            info = build(
                args.mirror or args.repack, args.output, mirror=args.mirror is not None
            )
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
