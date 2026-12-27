# SPDX-License-Identifier: MIT
"""Build and verify two small archives. Only the named public inputs are included."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/camerapair"
REPO = "https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.43.0"
DEMO = (
    """WHAT CHANGES THE INK MAP?    PHerc0343P · 8.64 µm

Extract the folder. Open explore.html in a browser with JavaScript enabled.
Select Reverse depth to compare real CT detector responses at the same points
as letters traced from an infrared photograph. Select Average two passes to
see what happens when both images are processed in the original depth order.
Click a map to inspect a block. The three views share the same coordinates.

To compare your own maps, open compare.html. Try the invented eight-position
example first. The real comparison requires your own two registered NPY
probability maps and the three original PNG files from Domenico Russo.
The page links to the exact data folder. Download the three PNG files there
and select them together. No local file is uploaded. Do not use preview
images or maps registered to a different surface, resolution or origin.

Read how the maps were made and get the Python kit
"""
    + REPO
    + "/CAMERA.md\n"
)
KIT = (
    """REPRODUCE THE COMPARISON    PHerc0343P · 8.64 µm

Use Python 3.12. In this directory, create and activate an isolated environment.
On Linux, the following checks need no model weights or scroll files.

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python camera_compare.py demo

For registered predictions you already have, fetch the three exact PNG masks
once, or use your own local copy of the author's pinned data directory.

python camera_compare.py fetch labels
python camera_compare.py compare labels map-A.npy map-B.npy

Use --mask-a and --mask-b if a finite number stands for missing data. Use raw
probabilities, not a display preview. See CAMERA.md for registration, the
full prediction procedure and the different upstream test. The optional
Torch installation, model, masks and scan are separate from this archive.

"""
    + REPO
    + "/CAMERA.md\n"
)
ORIGIN = """
Vesuvius Challenge and contributors supplied the CT, infrared photography and
traced letters. The original masks and their placement on this scan are by
Domenico Russo. The viewer uses block summaries of labels and of results
from the ScrollPrize hybrid 9 µm detector, seed 42, step 75,000.
The figure and derived data retain CC BY-NC 4.0. Code is MIT. See CREDITS.txt.
OpenAI Codex agents prepared the software, tests and comparative analysis.
No new reading is claimed.

https://github.com/DomRusso2/ir-truth-9um/tree/7e96b969d3a1407504db4826543136573bda78b8
https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1
https://scrollprize.org/data
https://creativecommons.org/licenses/by-nc/4.0/
"""
REQUIREMENTS = b"numpy==2.5.5\nPillow==13.0.0\ntifffile==2026.12.12\n"
FILES = [
    "camera_compare.py",
    "camera_predict.py",
    "camera_source.py",
    "camera_output.py",
    "camera_study.py",
    "camera_gallery.py",
    "camera_gallery.html.in",
    "pair.py",
    "ink_reference.py",
    "continuous_blend.py",
    "continuous_cpu.py",
    "p2_cpu.py",
    "eight_data.py",
    "nine_overlap.py",
    "layout.json",
    "test_camera_compare.py",
    "test_camera_source.py",
    "test_camera_predict.py",
    "test_camera_view.py",
    "test_camera_gallery.py",
    "CAMERA.md",
    "results/camerapair/source.json",
    "results/camerapair/study.json",
    "results/camerapair/compare.html",
]


def payload(demo):
    credit = (
        (ROOT / "DATA.md").read_text(encoding="utf-8").split("## Input versions")[0]
    )
    data = {
        "CREDITS.txt": (credit + ORIGIN).encode("utf-8"),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "START-HERE.txt": ((DEMO if demo else KIT) + ORIGIN).encode("utf-8"),
    }
    if demo:
        for name in ["explore.html", "compare.html"]:
            data[name] = (DATA / name).read_bytes()
    else:
        data.update({f: (ROOT / f).read_bytes() for f in FILES})
        data["requirements.txt"] = REQUIREMENTS
    data["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(data.items())
    ).encode()
    return data


def build(demo):
    entries = payload(demo)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, b in sorted(entries.items()):
            info = zipfile.ZipInfo(k, (2026, 12, 26, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        action="store_true",
        help="Create new archives. Default checks decoded contents.",
    )
    args = parser.parse_args()
    for demo in (True, False):
        name = "camera-demo.zip" if demo else "camera-kit.zip"
        target = DATA / name
        if args.build:
            data = build(demo)
            with target.open("xb") as f:
                f.write(data)
        expected = payload(demo)
        with zipfile.ZipFile(target) as z:
            if z.namelist() != sorted(expected) or any(
                i.external_attr >> 16 != 0o100644 or z.read(i) != expected[i.filename]
                for i in z.infolist()
            ):
                raise ValueError(f"{name} has unexpected content")
        print(
            hashlib.sha256(target.read_bytes()).hexdigest(),
            name,
            len(expected),
            target.stat().st_size,
        )


if __name__ == "__main__":
    main()
