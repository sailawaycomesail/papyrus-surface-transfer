# SPDX-License-Identifier: MIT
"""Build or byte-verify the portable Villa score comparison kit, entirely offline.

Use --verify for the published archive or --out NEW.zip to make a fresh copy.
Use both flags to verify an alternative archive from the same release.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import villa_compare

HERE = Path(__file__).resolve().parent
RESULTS = Path("results/native")
KIT = HERE / RESULTS / "compare.zip"
TIFFS = {
    "mirror-area1.tif": "89805410b731e1ea9566c996b1c5ac7b2af999f0bef5a6243a8a209c841ec158",
    "weave-area1.tif": "466f6872c0d9e45a09bffc75e7e3923c49486ceb3ab15e7113411320e4106403",
}
ROI = "769d3e55da140d9125aaac7a2e604a899ae3ecdb847743ffa8d2445d405047f8"
EXAMPLE = "22af5ab432219127a1e16f3476f7b95d9c2a0653354c66ca33fb520feccc9f18"
SOURCES = (
    "villa_compare.py",
    "villa_compare.html.in",
    "native_view.js",
    "test_villa_compare.py",
    "DATA.md",
    "LICENSE",
)
PACKAGES = ("imagecodecs", "numpy", "tifffile")
README = """# Compare Villa score maps locally

Open [example.html](example.html) in a browser with JavaScript enabled. It
contains both PHerc1667 w029 score maps. No installation, server or connection
is needed to inspect them.

1. Enter row **366** and column **217**, then click **Go**. Mirror reads 93
   and Weave reads 114. The signed change is +21, measured in score bytes.
2. Use **+** to magnify both maps and drag to pan. Click a map to hold the
   probe. Arrow keys move one pixel or 16 with Shift. Press **0** to fit.
3. **Save point** adds a location to the review list. **Download CSV** keeps
   the shared coordinates, both file-local addresses and the two values.
   Reloading or closing the page clears the list.

This example compares two view schedules on the same CT. No marks are
included. A larger score does not establish greater accuracy. Zero may
represent a low score or missing signal. The color limit affects display only.

## Make your own comparison

Use Python 3.12 or newer in a fresh environment. We tested Python 3.14.
Installing the three pinned packages may require internet access. All later
steps run locally. From the extracted folder, run

```sh
python -m pip install -r requirements.txt
python villa_compare.py results/native/mirror-area1.tif results/native/weave-area1.tif --names Mirror Weave --output rebuilt.html
python -m unittest -v test_villa_compare
```

The rebuilt page should match the included example byte for byte. The
converter refuses to overwrite existing files. Replace the two TIFF paths
and display names to inspect your own maps.

```sh
python villa_compare.py before.tif after.tif --names Before After --output review.html
python villa_compare.py --help
```

- Use upright, single-page grayscale uint8 LZW TIFFs with black at zero.
  Keep the converter, HTML template and JavaScript file together.
- If present, keep both matching Villa sidecars beside the images, e.g.
  `before.tif.roi.json`. The converter checks the retained parent grid and
  uses the intersection of the two rectangles. The named Zarr array is
  provenance only. It is never opened.
- Without sidecars, supply equally sized, registered maps. If needed, give
  their shared upper-left address with `--origin ROW COL`. Confirm physical
  alignment yourself. No resizing or registration is performed.
- Coordinates are zero-based, row then column. For large images add
  `--crop ROW COL HEIGHT WIDTH` within the shared frame. The converter reads
  only touched tiles or strips and accepts at most 4,194,304 output pixels,
  up to 8,192 per side. The output embeds both score crops. Share it only
  under the terms of the original inputs.

## Check the files

On systems with GNU coreutils, run `sha256sum -c SHA256SUMS` from this
directory. The list includes every supplied file except itself. Use
`python native_kit.py --verify` in the [full release][release] to check
the complete ZIP against the release sources and pinned example.

## Source and reuse

These are Villa outputs from Area 1 of the [retrospective study][study].
The source is PHerc1667 w029, volume `20251217075048`. The 768 × 384
rectangle starts at row 3072, column 6912 on the level-2 surface.
The parent Zarr origin is (2944, 6784), so the TIFF starts at parent
(128, 128). Parent (366, 217) is file (238, 89) and surface (3310, 7001).
The example displays the two supplied byte rasters and their difference.

Credit the [Vesuvius Challenge data contributors][data], [Villa developers][villa]
and [detector authors][model]. The TIFFs, associated metadata and example
data are [CC BY-NC 4.0][terms]. Keep the [source credits](DATA.md), source
links and change description with redistributed derivatives. Project-wide
relative references in DATA.md refer to the [full release][release].
Original software uses the [MIT license](LICENSE). OpenAI Codex agents
implemented and tested this tool. No upstream endorsement is implied.

[release]: https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.15.0
[study]: https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.15.0/NATIVE.md
[data]: https://scrollprize.org/data#how-to-cite
[villa]: https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99
[model]: https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1
[terms]: https://creativecommons.org/licenses/by-nc/4.0/
"""


def checked(data, expected, name):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return data


def requirements():
    """Take exactly one numeric version pin per runtime dependency."""
    lines = (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = []
    for package in PACKAGES:
        matches = [s for s in lines if s.partition("==")[0] == package]
        if len(matches) != 1 or not all(
            v.isdecimal() and v.isascii()
            for v in matches[0].partition("==")[2].split(".")
        ):
            raise ValueError(f"Expected one version pin for {package}")
        pins.append(matches[0])
    return ("\n".join(pins) + "\n").encode("ascii")


def materials():
    """Pin both TIFFs, both retained-grid sidecars and the actual generated HTML."""
    files = {name: (HERE / name).read_bytes() for name in SOURCES}
    files["README.md"] = README.encode("utf-8")
    files["requirements.txt"] = requirements()
    for filename, expected in TIFFS.items():
        for name, pin in ((filename, expected), (filename + ".roi.json", ROI)):
            path = RESULTS / name
            files[path.as_posix()] = checked((HERE / path).read_bytes(), pin, name)
    example = villa_compare.build(
        HERE / RESULTS / "mirror-area1.tif",
        HERE / RESULTS / "weave-area1.tif",
        names=("Mirror", "Weave"),
    )
    files["example.html"] = checked(example, EXAMPLE, "example.html")
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("ascii")
    return files


def build(files):
    """Use stored members to avoid zlib variation and fix times, order and modes."""
    stream = BytesIO()
    with ZipFile(stream, "w") as result:
        for name, data in sorted(files.items()):
            member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            result.writestr(member, data, compress_type=ZIP_STORED)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=KIT,
        help="Archive path, default results/native/compare.zip",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild in memory and check every byte without writing",
    )
    args = parser.parse_args()
    if not args.verify and (args.out.exists() or args.out.is_symlink()):
        parser.error("Choose a new archive path or use --verify")
    try:
        files = materials()
        raw = build(files)
        if args.verify:
            if args.out.stat().st_size != len(raw) or args.out.read_bytes() != raw:
                raise ValueError("ZIP differs from the rebuilt kit")
        else:
            with args.out.open("xb") as f:
                f.write(raw)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        "verified" if args.verify else "wrote",
        len(files),
        "files",
        len(raw),
        "bytes",
        sha256(raw).hexdigest(),
    )


if __name__ == "__main__":
    main()
