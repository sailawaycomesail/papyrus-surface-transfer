"""Build or verify the portable paired texture comparison and replay."""

import argparse
import hashlib
import io
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
OUTPUT = "results/paired/paired-kit.zip"
FILES = (
    "paired_coords.py",
    "paired_layers.py",
    "paired_window.py",
    "paired_lag.py",
    "PAIRED_LAG.md",
    "paired_render.html.in",
    "paired_view.py",
    "test_paired_window.py",
    "LICENSE",
    "DATA.md",
    "results/paired/compare.html",
    "results/paired/sources.json",
    "results/paired/scores.json",
    "results/paired/sums.u16",
    "results/paired/lag.json",
    "results/paired/plan.json",
    "results/paired/protocol.md",
    "results/paired/sequence.json",
    "results/paired/geometry.json",
)
GUIDE = """# Does the old render line up with the replacement?

Open `results/paired/compare.html` locally. It works offline without an install. Choose **Split images** to compare the replacement against a global affine fit and Villa's local map. With all windows selected, **Smallest local gain** shows a case where the affine fit did slightly better. **Show unavailable** jumps to a window that could not be scored.

The local map beat the affine fit in 47 of 48 scored windows. Four of 52 planned windows remain unscored. These scores measure agreement of render texture across three scrolls. They cannot verify the sheet, label placement or ink. To [identify which render a label store belongs to](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.36.0/CANVAS_QUICK.md), use the separate header checker.

## Reproduce every window offline

The archive includes the selected coordinate patches and depth sums. From this extracted folder, run the following with Python 3.12 and the packages pinned in `requirements.txt`. No GPU, Villa installation or volume download is needed. If you have uv, it can obtain packages on the first run.

```sh
uv run --python 3.12 --with-requirements requirements.txt paired_window.py
uv run --python 3.12 --with-requirements requirements.txt python -m unittest discover
```

With the dependencies installed, plain `python paired_window.py` also works. Use `--list` for segment IDs, `--all` for JSON and `--gallery new.html` to export a selection. The replay checks the measured scores against the included snapshot.

## Inspect the original layers

For the PHerc0841 case above, use an empty example directory. The first command downloads four public objects totaling 3,572,124 bytes. The second works offline from those objects. For a local mirror, point `--cache` above `PHerc0841/` and omit `--fetch`.

```sh
uv run --python 3.12 --with-requirements requirements.txt paired_window.py --segment 20260221022814 --stratum 8 --cache trial --fetch
uv run --python 3.12 --with-requirements requirements.txt paired_lag.py --cache trial
```

See [the exploratory depth check](PAIRED_LAG.md) to interpret the lag signs and compare 23 other windows. The trial directory is a partial store. Keep it separate from working data. Fetching all planned windows requires 227,201,429 bytes of available objects, including this case. Historical gaps stay excluded.

See the [study and full geometry rebuild](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.36.0/PAIRED_RENDERS.md) or [report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A public segment ID, stratum and one sentence about the result or first failure are enough. Reports are public. Leave out local paths and private data.

Vesuvius Challenge and contributors, CC BY-NC 4.0. See DATA.md for attribution. Derived materials include coordinates from the Villa map, selected metadata, depth sums, measurements and display views. Code is MIT licensed. Prepared with OpenAI Codex.
"""


def build(root=ROOT):
    files = {k: (root / k).read_bytes() for k in FILES}
    files["README.md"] = GUIDE.encode()
    files["requirements.txt"] = b"numpy==2.5.5\nscipy==1.18.1\nnumcodecs==0.18.0\n"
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
