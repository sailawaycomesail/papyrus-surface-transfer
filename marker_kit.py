# SPDX-License-Identifier: MIT
"""Build an offline PHerc1447 review kit from pinned, redistributable project files."""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

from prepare_markers import PIN

ROOT = Path(__file__).resolve().parent
OUTPUT = "results/markers/PHerc1447-review.zip"
ARCHIVE = "results/locator/PHerc1447-small.zip"
FILES = (
    "LICENSE",
    "DATA.md",
    "depth_check.py",
    "field_return.py",
    "review_points.py",
    "review_view.py",
    "prepare_markers.py",
    "extend_markers.py",
    "marker_replay.py",
    "marker_corners.py",
    "test_marker_boundaries.py",
    "test_marker_freshness.py",
    "test_prepare_markers.py",
    "test_extend_markers.py",
    ARCHIVE,
    "results/markers/PHerc1447-y2769.u8",
    "results/markers/source.json",
    "results/markers/results.json",
)
GUIDE = """# Follow two depth warnings into VC3D

Open `compare.html` in a local browser to see both repairs. This works offline without installing anything. The first display uses one simulated omission and one real crop boundary on PHerc1447. Choose **Block restored**, then **Crop extended**. The three views use identical sampling depths.

## Rebuild the example

In the extracted folder, run with Python 3.12 and the three packages in `requirements.txt`. With uv, the first command can download Python, NumPy, tifffile and imagecodecs.

```sh
uv run --python 3.12 --with-requirements requirements.txt marker_replay.py --output demo
```

Open `demo/compare.html`. Check for 53 samples restored by the block and 14 by a new plane of real CT. The final shape holds 19,683 supported samples. A separate test refuses a stale review after a half-voxel change. Regenerate in a new folder to rerun.
For an independent check of the 14 boundary points, run `uv run --python 3.12 --with-requirements requirements.txt marker_corners.py demo`. The check reconstructs the eight contributing CT values for every newly supported measurement.

In VC3D, open only the disposable `demo/source/project/PHerc1447.vcproj`. Use **Viewer Controls → View → Focus**. Paste the full XYZ triple from **Copy Focus XYZ**, then press Enter. Choose `44, 29, 111` or `112, 68, 100`. These are rounded surface positions in this specific crop. The project keeps all original blocks. The test withholds one from a separate diagnostic copy. The extended volume has a different local coordinate frame. Do not paste these coordinates into it.

## Check your own local data

Use a matching native, scale-one VC3D TIFXYZ export and level-zero Zarr v2 directory with matching volume UUIDs. The following example selects the first five by five controls and uses offsets in voxels. Adjust them to your own field. Add `--allow-missing` only when you want to diagnose absent blocks.

```sh
uv run --python 3.12 --with-requirements requirements.txt review_points.py surface.tifxyz ct.zarr review --window 0 0 5 5 --subdivide 20 --offsets -6 0 6
uv run --python 3.12 --with-requirements requirements.txt review_points.py surface.tifxyz ct.zarr review --check
```

Open `review/focus.html`. Before reusing a review, check it against a fresh export and the volume. If anything differs, create a new review. Work only on stable local inputs and disposable project copies. Your local reports can include CT and identifiers. Keep them private. Avoid treating sparse chunks, missing normals or review points as evidence of ink or of sheet identity.

The [full guide](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.34.0/REVIEW_POINTS.md) covers precise point collections, file formats and limits. [Report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md) with just the input format and first failing step. Reports are public.

The source kit is the unchanged published PHerc1447-small.zip. Data and derivatives by the Vesuvius Challenge and contributors, CC BY-NC 4.0. See DATA.md and results/markers/source.json. Code is MIT licensed. Prepared with OpenAI Codex.
"""


def build(root=ROOT):
    root = Path(root)
    files = {k: (root / k).read_bytes() for k in FILES}
    if hashlib.sha256(files[ARCHIVE]).hexdigest() != PIN:
        raise ValueError("Unexpected PHerc1447 archive")
    files["compare.html"] = (root / "results/markers/compare.html").read_bytes()
    files["README.md"] = GUIDE.encode()
    files["requirements.txt"] = (
        b"numpy==2.5.5\ntifffile==2026.12.12\nimagecodecs==2026.11.11\n"
    )
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {k}\n"
        for k, data in sorted(files.items())
    ).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for k, data in sorted(files.items()):
            entry = zipfile.ZipInfo(k, (2026, 12, 26, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write to a new file instead of checking the published archive",
    )
    args = parser.parse_args()
    data = build()
    if args.output:
        with args.output.open("xb") as f:
            f.write(data)
    elif data != (ROOT / OUTPUT).read_bytes():
        parser.error("Rebuilt bytes differ from published kit")
    print(len(data), hashlib.sha256(data).hexdigest())
