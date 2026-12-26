"""Build or verify the small standalone catalog checker and texture replay."""

import argparse
import hashlib
import io
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUT = "results/canvas/canvas-kit.zip"
FILES = (
    "canvas_guard.py",
    "canvas_pairs.json",
    "test_canvas_guard.py",
    "build_canvas_pairs.py",
    "canvas_fetch.py",
    "canvas_score.py",
    "canvas.html.in",
    "canvas_view.py",
    "test_canvas_score.py",
    "LICENSE",
    "DATA.md",
    "results/canvas/check.html",
    "results/canvas/sources.json",
    "results/canvas/scores.json",
    "results/canvas/sum.u16",
    "results/canvas/uv.npz",
    "results/canvas/protocol.md",
)
GUIDE = """# Which render matches these ink labels?

Open `results/canvas/check.html` in a browser. Choose a segment or identify the small `zarr.json` inside a local `inklabels.zarr` folder. No upload. If local file hashing is unavailable, use the Python checker below. The image comparison is always the PHerc0009B example.

## First check

From this extracted folder, with standard Python 3.9 or newer, look up a segment without a network connection.

```sh
python3 canvas_guard.py --segment 20250919125754
```

For a real trial in a dedicated empty folder, fetch five public descriptors (10,384 bytes in this example). The second command checks the original label and target offline.

```sh
python3 canvas_fetch.py --cache trial --segment 20250919125754
python3 canvas_guard.py --cache trial --segment 20250919125754
```

Use `python3 canvas_guard.py --cache ROOT --segment ID` to check your own canonical mirror. Or pass your local label store and candidate directories, with their original render basenames. The program returns the correct candidate number if its descriptors match exactly. See the [checker guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.35.0/CANVAS_GUARD.md) for exit codes. A header pass cannot verify the chunks, registration or offsets. Keep the incomplete example separate from real data. Do not train on these partial stores. Some upstream metadata includes file paths. Do not send raw descriptors in reports.

## Optional numerical replay

The kit includes all 78 pairs of depth sums and the stock Villa geometry map. A local Python environment with the listed NumPy and SciPy versions works offline. If you have uv, the first command below obtains dependencies as needed.

```sh
uv run --python 3.12 --with-requirements requirements.txt canvas_score.py
uv run --python 3.12 --with-requirements requirements.txt python -m unittest discover
```

Expect median texture correlation 0.928 for Villa on the replacement versus -0.070 after resizing. These are comparisons on one segment. No annotations were transferred or scored. See the [experiment guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.35.0/CANVAS.md) for the raw window replay and [report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A segment ID, first failing step and one sentence on the outcome are enough. Reports are public.

Vesuvius Challenge and contributors, CC BY-NC 4.0. See DATA.md for attribution. Adaptations include selected metadata, descriptor fingerprints, projected layer sums, geometry coordinates and display views. Code is MIT licensed. Prepared with OpenAI Codex.
"""


def build(root=ROOT):
    files = {k: (root / k).read_bytes() for k in FILES}
    files["README.md"] = GUIDE.encode()
    files["requirements.txt"] = b"numpy==2.5.5\nscipy==1.18.1\n"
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
