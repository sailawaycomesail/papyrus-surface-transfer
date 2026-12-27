# SPDX-License-Identifier: MIT
"""Build or verify a deterministic, self-contained patch checker and offline picker."""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = "results/mirror/patch-kit.zip"
FILES = (
    "paired_patch.py",
    "mirror_index.py",
    "mirror_s3.py",
    "mirror_decode.py",
    "patch_picker.py",
    "patch_picker.html.in",
    "patch_example.py",
    "test_paired_patch.py",
    "test_mirror_s3.py",
    "test_mirror_decode.py",
    "range_recovery.py",
    "range_points.py",
    "results/range/vertices.json",
    "test_range_recovery.py",
    "RANGE_RECOVERY.md",
    "results/mirror/listing.json",
    "results/mirror/choose.html",
    "results/mirror/preview.png",
    "results/mirror/repair.json",
    "results/range/recovery.json",
    "results/range/comparison.png",
    "historical_reader.py",
    "historical_headers.json",
    "canvas_guard.py",
    "canvas_pairs.json",
    "canvas_fetch.py",
    "LICENSE",
    "DATA.md",
    "results/readerstart/crop-inputs.json",
)
REQUIREMENTS = """numpy==2.5.5
numcodecs==0.18.0
google-crc32c==1.9.1
pillow==13.0.0
"""
WELCOME = """# Check one patch before you read it

Open [the offline picker](results/mirror/choose.html) in a browser with JavaScript enabled. Choose a segment and rectangle to see which files it needs and copy a command. The map shows listed image tiles. It cannot tell you where ink is present. [See what one missing tile does](results/mirror/preview.png) in a controlled experiment.

## Try the example

From this extracted folder, use Python 3.10 or later. The first command shows the plan offline. The second downloads 33 objects totaling 7,406,426 bytes from the Vesuvius Challenge public bucket. The third verifies your copy offline.

```sh
python3 paired_patch.py
python3 paired_patch.py --fetch --out trial
python3 paired_patch.py --mirror trial --receipt trial/patch.json
```

Use a new output directory each time. Keep the receipt with the partial copy and trust only receipts you obtained yourself. Read only the requested rectangle. Other parts of this partial store can silently read as zeros.

To check an existing local mirror, replace `trial` with the parent of the `PHerc…` folders and omit `--receipt` unless you have the matching receipt. You may need `--online` to check other image tiles against public checksum headers. If a required tile is absent from the listing, stop and choose another patch. The tool makes no assumption about fill values there.

## Decode the patch

With [uv](https://docs.astral.sh/uv/), run the following commands. The first run may download Python and packages. You can also install `requirements.txt` in a dedicated Python 3.14 environment.

```sh
uv run --python 3.14 --with-requirements requirements.txt paired_patch.py --mirror trial --decode direct --out decoded
uv run --python 3.14 --with-requirements requirements.txt python -m unittest discover
```

The example in `decoded/patch.npz` includes a 109 × 97 × 129 image and three 97 × 129 arrays. Expect 11,937 nonzero label values. These are published annotations. The comparison does not establish registration or identify new text.

With [Villa’s CPU reader](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.38.0/READER_INSTALL.md) and the same requirements installed together, compare the readers and reproduce the [repair experiment](results/mirror/repair.json). The experiment works on temporary copies.

```sh
python paired_patch.py --mirror trial --decode compare
python patch_example.py --mirror trial
```

For a different task, [recover a known PHerc0343P block](RANGE_RECOVERY.md) from an alternate byte range. This uses its own cache. Reproduce the CT intensity at a real mesh point with the same ranges.

See the [full patch guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.38.0/PATCH.md) or [report what worked or failed](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). Reports are public. Include the public segment ID and command step. Omit credentials and private paths.

Vesuvius Challenge and contributors, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Derivatives include object metadata, checksums, measurements, a tile map and image comparisons. [Data credits](DATA.md) include relative links that resolve in the [full tagged release](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.38.0/DATA.md). [MIT code license](LICENSE). Prepared and tested with OpenAI Codex.
"""


def build(root=ROOT):
    """Return a stored ZIP with fixed member order, timestamps and file permissions."""
    files = {name: (root / name).read_bytes() for name in FILES}
    files["README.md"] = WELCOME.encode()
    files["requirements.txt"] = REQUIREMENTS.encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo(name, (2026, 12, 27, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data)
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="Write a new file instead of verifying"
    )
    args = parser.parse_args()
    content = build()
    if args.write:
        with args.write.open("xb") as stream:
            stream.write(content)
    elif (ROOT / OUTPUT).read_bytes() != content:
        raise SystemExit("Kit mismatch")
    print(len(content), hashlib.sha256(content).hexdigest())
