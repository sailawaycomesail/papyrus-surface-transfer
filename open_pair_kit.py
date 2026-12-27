# SPDX-License-Identifier: MIT
"""Build or verify the portable historical render and label example."""

import argparse
import hashlib
import io
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUT = "results/readerstart/open-pair.zip"
FILES = (
    "historical_reader.py",
    "historical_headers.json",
    "historical_crop.py",
    "canvas_fetch.py",
    "canvas_guard.py",
    "canvas_pairs.json",
    "nine_labels.py",
    "pair_gallery.py",
    "pair_gallery.html.in",
    "test_historical_reader.py",
    "test_historical_crop.py",
    "test_pair_gallery.py",
    "READER_INSTALL.md",
    "LICENSE",
    "DATA.md",
    "results/canvas/sources.json",
    "results/nine/label_sources.json",
    "results/nine/support.json",
    "results/readerstart/catalog.json",
    "results/readerstart/opens.json",
    "results/readerstart/crop-inputs.json",
    "results/readerstart/crop-results.json",
    "results/readerstart/open.html",
    "results/readerstart/preview.png",
)
REQUIREMENTS = """numpy==2.5.5
numcodecs==0.18.0
google-crc32c==1.9.1
requests==2.34.2
pillow==13.0.0
"""
WELCOME = """# Did the labels load?

Open [the comparison](results/readerstart/open.html) from this extracted folder in a browser with JavaScript enabled. The page works offline. On the first patch, removing the label file hides 6,842 published marks. Select **Blank control** to see a patch with zero marks even when every file is present. Choose **Find my render** to copy Python for a different segment.

[Open the historical render](OPEN_PAIR.md) to check a mirror, decode one patch or run the same comparisons with Villa. A [still image](results/readerstart/preview.png) shows both examples.

Derived views of Vesuvius Challenge data by the project contributors. [Data credits and CC BY-NC 4.0 terms](DATA.md) · [MIT code license](LICENSE). Prepared and checked with OpenAI Codex.
"""
GUIDE = """# Open the historical render

Run the commands in this extracted folder. Start with a new `trial` directory, separate from training data. It will contain only part of each store. Omit `--fetch` to use files already present. The [interactive comparison](results/readerstart/open.html) needs no installation.

## Open a pair with Villa

Use [the tested CPU reader](READER_INSTALL.md) or a compatible environment with `vc_reader`. If you built the reader with that guide, substitute `"$PY"` for `python` below.

```sh
python historical_reader.py --cache trial --segment 20250919125754 --fetch --open
```

This fetches 10 public headers totaling 20,247 bytes. The example constructs a small local catalog from published fields. Expect `Historical opened`, shape `[1, 109, 25360, 20520]`, supervision and validation masks, and zero tile reads. The pinned build rejects the implicit and replacement choices. To verify descriptors with just Python, omit `--open`. Use `--all` in place of `--segment 20250919125754` for 16 cases.

To check a full local copy of the [public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json), run `python historical_reader.py --catalog metadata.json --all`. The catalog may change. The lookup checks the historical path without opening the arrays. Select the label by volume and label set, then follow its image reference with `include_superseded=True`. The [gallery](results/readerstart/open.html) provides a Python lookup for each segment.

## Verify one crop without Villa

A plain Python byte check is available with `python historical_crop.py --cache trial --fetch --check`. The default field uses 33 objects totaling 2,081,010 bytes, including the 10 headers above. For a separate decode and the packaged tests, use [uv](https://docs.astral.sh/uv/) or install `requirements.txt` into a dedicated Python 3.14 environment. The first uv run can download Python and packages.

```sh
uv run --python 3.14 --with-requirements requirements.txt historical_crop.py --cache trial --fetch --direct
uv run --python 3.14 --with-requirements requirements.txt python -m unittest discover
```

Expect 6,842 marked and 16,384 supervised pixels at level 2, row 5,632 and column 2,304. Both stored label levels agree on those samples. A level-2 image request in this pair uses level-0 annotations in Villa. A missing file there can leave every position marked valid.

## Compare the paired read and five omissions

In the Villa environment, install the additional packages from `requirements.txt`. With the guide’s environment use `uv pip install --python "$PY" -r requirements.txt`. The following command uses the populated trial folder and simulates omissions only inside a temporary copy.

```sh
python historical_crop.py --cache trial --simulate-missing
```

The complete pair should match the independent decode. With the label file withheld, the marked count drops to zero and both masks stay unchanged. These deliberate omissions say nothing about missing data in the public archive. To use your own complete local mirror, point `--cache` at the parent of `PHerc0009B/` and omit `--fetch`. For all 78 fields, add `--all --fetch` in the dedicated trial folder. This uses 139,591,922 input bytes in total. With those inputs, `python pair_gallery.py --cache trial` checks the HTML and preview against the release.

The source reports a full-resolution row and column offset of (−38.351, −44.944) for this pair. These checks do not correct or establish registration. The overlays show published labels, not new ink readings.

See the [full study](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.37.0/OPEN_PAIR.md) or [report a result or failed step](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A public segment ID, the step and one sentence about the outcome are enough. Reports are public. Omit private paths and credentials.

Vesuvius Challenge and contributors, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Derived outputs include selected metadata, hashes, contrast-scaled means of planes 46–62, annotation coverage per 2 × 2 cell and measurements. See [data credits](DATA.md) and the [MIT code license](LICENSE). Prepared and tested with OpenAI Codex.
"""


def build(root=ROOT):
    files = {k: (root / k).read_bytes() for k in FILES}
    files["README.md"] = WELCOME.encode()
    files["OPEN_PAIR.md"] = GUIDE.encode()
    files["requirements.txt"] = REQUIREMENTS.encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(files.items())
    ).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for k, b in sorted(files.items()):
            item = zipfile.ZipInfo(k, (2026, 12, 26, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, b)
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", type=Path, help="write a new file instead of verifying")
    args = p.parse_args()
    b = build()
    if args.write:
        with args.write.open("xb") as f:
            f.write(b)
    elif (ROOT / OUTPUT).read_bytes() != b:
        raise SystemExit("Kit mismatch")
    print(len(b), hashlib.sha256(b).hexdigest())
