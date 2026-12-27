# SPDX-License-Identifier: MIT
"""Pack 13 already authenticated regions. A rebuild can use original pinned ranges."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import bounded_ct as bc
import range_recovery as rr

ROOT = Path(__file__).resolve().parent
OUTPUT = "results/bounded/cube-kit.zip"
FILES = (
    "bounded_ct.py",
    "range_recovery.py",
    "bounded_render.py",
    "bounded_edit.py",
    "bounded_local.py",
    "test_bounded_local.py",
    "bounded_view.py",
    "bounded_view.html.in",
    "bounded_tiff.py",
    "bounded_audit.py",
    "test_bounded_ct.py",
    "test_bounded_tiff.py",
    "test_bounded_render.py",
    "test_bounded_edit.py",
    "results/range/recovery.json",
    "results/bounded/cubes.json",
    "results/bounded/mesh.json",
    "results/bounded/render.json",
    "results/bounded/edits.json",
    "LICENSE",
    "DATA.md",
)
WELCOME = """# Move a small surface patch through real CT

These 13 offline crops come from PHerc0343P, volume 20250521134555. They cover six meshes. A matching crop authenticates only its own 64 × 64 × 64 voxels. Never put a crop in a native 128³ Zarr slot.

## Start here

Unzip into a new folder and open a terminal inside it. Python 3.10 or later can verify the data and write a TIFF stack with native offsets using only the standard library.

```sh
python3 bounded_ct.py --check-all bounded
python3 bounded_tiff.py bounded/26-16-26 --out stack
```

In `stack/cube.tif` the original nearest voxel on page 30 (counting from 1) at x 31 and y 27 (counting from 0) is 72. Keep `stack/offset.json` with the image.

## Make an edit

Use the [standalone viewer](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.39.0/BOUNDED.md) or generate it below. The renderer needs NumPy. Use a dedicated Python 3.14 environment with `requirements.txt` or run these commands with [uv](https://docs.astral.sh/uv/). Only the environment setup may need the internet.

```sh
uv run --python 3.14 --with-requirements requirements.txt bounded_view.py --folder bounded --out inspect.html
uv run --python 3.14 --with-requirements requirements.txt bounded_edit.py --out demo.npz
uv run --python 3.14 --with-requirements requirements.txt python -m unittest discover
```

Open `inspect.html` locally. Expand **Move a patch of the surface** and press **Try +1 voxel**. The surface reading changes from 66.8495 to 21.0543. This is a controlled perturbation. It does not demonstrate better placement or ink.

To try your own edit, choose a key, tap the surface, set the center and adjust the height. **Save edit** produces a small JSON recipe. **Save XYZ** exports the moved 65 × 65 × 3 grid in native XYZ voxels. Move the two files into this folder. Use a fresh output name each time. For the second command, change the key if you chose a different one.

```sh
uv run --python 3.14 --with-requirements requirements.txt bounded_edit.py edit.json --out replay.npz
uv run --python 3.14 --with-requirements requirements.txt bounded_render.py --key 26/16/26 --xyz edited.npy --out grid.npz
```

The arrays `image` and `valid` have axes offset, row, column. Layer index 4 is the surface. The recipe replay also supplies `original_image` and `original_valid`. Compare intensities only where both masks are true. The coordinate grid is a local sample, unsuitable as a replacement for a full mesh.

## Bring your own CT and surface

Use a 64³ uint8 `ct.npy` in ZYX order and a 65 × 65 × 3 numeric `xyz.npy` of global XYZ voxel coordinates. Substitute your own integer Z Y X origin for the first voxel. The dimensions and order must match. This tool assumes equal voxel spacing on all axes. It cannot detect a misregistered grid, missing upstream data or zeros that a reader inserted.

```sh
uv run --python 3.14 --with-requirements requirements.txt bounded_local.py --ct ct.npy --xyz xyz.npy --origin-zyx 3328 2112 3392 --viewer local.html --out original.npz
```

Open `local.html` and move a patch. **Save XYZ** gives you an edited grid for a second run with the same CT and origin, `--xyz edited.npy` and a new output name. The local HTML contains your data. Keep it private. The browser works offline and sends no usage reports.

For a separate CPU Villa check, run `python bounded_audit.py --starter` with [the pinned reader](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.39.0/READER_INSTALL.md) installed. The [complete guide and sources](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.39.0/BOUNDED.md) explain how to reproduce the original range comparisons and 52 edits. [Report a result or failure](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md) with a public key, step and outcome. Leave out private data, paths and credentials.

Vesuvius Challenge and contributors, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Derivatives include cropped voxels, mesh windows, edited coordinates and measurements. [Credits](DATA.md) include links that resolve in the [full release](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.39.0/DATA.md). [MIT code](LICENSE). Prepared and tested with OpenAI Codex.
"""


def build(cache=None):
    files = {name: (ROOT / name).read_bytes() for name in FILES}
    for key, row in bc.cases().items():
        if not row["available"]:
            continue
        cube = bc.fixture(key) if cache is None else bc.recover(cache, key)
        prefix = "bounded/" + key.replace("/", "-") + "/"
        files[prefix + "cube.u8"] = rr.check(cube.data, bc.N, row["sha256"])
        files[prefix + "cube.json"] = bc._metadata(key, row)
    rr.require(len(files) == len(FILES) + 26, "Incomplete examples.")
    files["README.md"] = WELCOME.encode()
    files["requirements.txt"] = b"numpy==2.5.5\n"
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    output = BytesIO()
    with ZipFile(output, "w") as z:
        for name, data in sorted(files.items()):
            item = ZipInfo(name, (2026, 12, 27, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, data)
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Pinned local ranges for an independent rebuild"
    )
    parser.add_argument(
        "--write", type=Path, help="Write a new file instead of verifying"
    )
    args = parser.parse_args()
    data = build(args.cache)
    if args.write:
        with args.write.open("xb") as out:
            out.write(data)
    elif data != (ROOT / OUTPUT).read_bytes():
        raise SystemExit("Kit differs.")
    print(len(data), sha256(data).hexdigest())
