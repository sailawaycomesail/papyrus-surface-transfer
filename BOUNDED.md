# Move a patch through CT and replay the edit

**[Save the offline viewer · 4.79 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.39.0/results/bounded/inspect.html)** · **[Get the Python kit · 3.74 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.39.0/results/bounded/cube-kit.zip)** · [Use your own data](#use-your-own-ct-and-surface) · [Alternate download](#alternate-download)

A small move on a flattened surface can place a sample on a different part of the same CT section. Here you can see exactly which voxels change, inspect the surrounding layers and carry the coordinates into Python. The viewer and the kit each include all 13 PHerc0343P examples. You can use either file on its own.

## Try one edit in a browser

1. Save the viewer as `inspect.html`. If your browser shows code, use **Save link as** on the link above. Open the saved file in a browser with JavaScript enabled. No installation or internet connection is needed.
2. Leave the key at `26/16/26`. Expand **Move a patch of the surface** and press **Try +1 voxel**. At the center the interpolated reading changes from **66.8495 to 21.0543**. Use **Show original** and **Show edit** to compare. The three sections follow the nearest voxel.
3. Tap the surface, press **Set center here** and adjust the height and radius. Try the nine depth buttons. Purple means there is no supported reading. When a sample is unavailable the sections keep their last location.
4. Choose **Save edit** for a recipe that records the key, center, height and radius. **Save XYZ** gives the moved grid. Save before switching keys. **Clear edit** discards the change. **Reset view** keeps the change and returns the cursor to the middle.

![Original and moved surfaces, absolute difference and two perpendicular CT sections through the original nearest voxel](results/bounded/preview.png)

This example moves 437 grid points within a radius of 12 pixels. Across nine layers, 4,477 of 36,057 supported readings changed, including 2,951 by at least one intensity unit. This is a deliberate displacement. The change alone cannot tell us whether the new surface is better, follows one sheet or reveals ink.

## Use your own CT and surface

Extract the Python kit into a new folder. From that folder, run Python 3.14 with `python -m pip install -r requirements.txt` in a dedicated environment. Only NumPy is required. With [uv](https://docs.astral.sh/uv/) you can instead replace `python` in these examples with `uv run --python 3.14 --with-requirements requirements.txt`. Environment setup may need internet access. The examples run offline.

Supply two single-array NumPy files from the **same native, isotropic voxel grid**. Verify upstream reads before saving. The renderer cannot recognize missing files that another reader silently filled with zeros.

| Input | Required form |
| --- | --- |
| `ct.npy` | 64 × 64 × 64 unsigned 8-bit CT, ordered Z, Y, X. Zero is a real intensity. |
| `xyz.npy` | 65 × 65 × 3 numeric surface in global X, Y, Z voxels. Negative or nonfinite positions are holes. |
| `--origin-zyx` | Integer Z Y X of `ct[0, 0, 0]` in the same volume. Replace the example numbers below. |

To practice with the included data first, run the following from the kit root. Both output files must be new.

```sh
python - <<'PY'
import numpy as np
import bounded_ct as bc
import bounded_render as br

cube = bc.fixture()
with open("ct.npy", "xb") as f:
    np.save(f, np.frombuffer(cube.data, np.uint8).reshape(64, 64, 64))
with open("xyz.npy", "xb") as f:
    np.save(f, br.surface())
print(cube.origin_zyx)
PY
```

```sh
python bounded_local.py --ct ct.npy --xyz xyz.npy --origin-zyx 3328 2112 3392 --viewer local.html --out original.npz
```

Open `local.html`, try an edit and choose **Save XYZ**. Move the resulting `edited.npy` next to the two inputs. **Keep the HTML private.** It contains a full copy of your CT crop and surface. There are no automatic network requests or usage reports. The local mode makes no claim about your source, license or alignment.

```sh
python bounded_local.py --ct ct.npy --xyz edited.npy --origin-zyx 3328 2112 3392 --out moved.npz
```

For the same example from the command line, add `--brush 32 32 1 12` to the original command and choose new output names. Arguments are dense row, column, height in voxels and radius in pixels. The optional viewer always starts from the input grid. The NPZ includes the original and edited arrays. A completely unsupported surface stops the command. For a partial result, compare only positions where both masks are true.

## Replay the included examples

When using the 13 built-in regions, prefer the **Save edit** recipe. It keeps the key with your change. The commands below work in the kit or the complete tagged repository. Use a new output path each time.

```sh
python bounded_edit.py --out demo.npz
python bounded_edit.py edit.json --out replay.npz
```

The first command needs no file from the browser. The second needs your saved recipe. Each output includes `xyz`, `normals`, `image`, `valid`, `original_image` and `original_valid`. Layer arrays have axes offset, row, column. Index 4 is the surface. The browser reports support changes at the selected offset. The command totals all nine layers.

```python
import numpy as np
with np.load("demo.npz", allow_pickle=False) as patch:
    common = patch["valid"] & patch["original_valid"]
    delta = patch["image"] - patch["original_image"]
    print(common.sum(), (np.abs(delta[common]) >= 1).sum())  # 36057 2951
```

If you already have a dense edited grid from another program, use `python bounded_render.py --key 26/16/26 --xyz edited.npy --out grid.npz`. Match the key to the grid. An NPY file alone carries no key. The grid is a local sample and must not replace a complete TIFXYZ mesh.

## Open the raw CT in Villa

Choose **Save TIFF** and **Save offsets** in the reference viewer. Keep the two files in the same new folder for each key. These exports preserve the original CT regardless of the surface edit. In the kit, the following two commands require only Python 3.10 or later.

```sh
python3 bounded_ct.py --check-all bounded
python3 bounded_tiff.py bounded/26-16-26 --out stack
```

With [Villa's CPU reader](READER_INSTALL.md), check a real pixel and optionally replay the original nine layers on all 13 cubes. The first command reads TIFFs through `vc_reader.images`. The second uses `render_points` in temporary local Zarr stores and compares the supported values to the recorded stock digests. Different CPU builds can round differently.

```sh
python - <<'PY'
from vc_reader import images
a = images.read("stack/cube.tif")
print(a.shape, a[29, 27, 31])  # (64, 64, 64) 72
PY
python bounded_audit.py --starter
```

TIFF page 30, x 31, y 27 is the nearest voxel to the unedited center. Its global ZYX is 3357, 2139, 3423. The lower interpolation corner is one row earlier and reads 20. Pages count from one. All other indices count from zero.

Use **Compare your local CT bytes** in the reference viewer to compare a raw 64³ crop or just the corresponding region of a 128³ native block. A difference moves the sections to the first differing location in the reference. No part of a larger block outside that region is checked.

## What the measurements establish

The [oversized object report](https://github.com/ScrollPrize/villa/issues/1965) motivated a search for alternate copies at **different native addresses**. The [whole-block replay](RANGE_RECOVERY.md) found seven complete 128³ matches. Here 17 of 29 candidate 64³ extractions matched previously recorded SHA-256 hashes at 13 of 23 distinct training locations. Six of those locations had no matching whole block. Ten had no matching crop either. The originals were accessible. This does not replace the oversized objects at their own addresses or validate cross-scan registration. Never write a 64³ crop to a native 128³ key.

The [original surfaces](results/bounded/render.json) span six meshes. At each stored vertex we interpolate a 65 × 65 grid from a [5 × 5 TIFXYZ window](results/bounded/mesh.json) in steps of 0.05 mesh cells. The normal follows column tangent crossed with row tangent. The sign has no ink-side meaning. Each offset from −4 to +4 requires all eight trilinear neighbors inside the cube, including zero-weight neighbors. Missing normals and incomplete footprints produce a false mask and NaN.

The [edit replay](results/bounded/edits.json) uses four synthetic height and radius pairs on each surface, (+1, 12), (−2, 8), (+4, 20) and (−4, 24). Displacement along each original normal equals `height × max(0, 1 − distance² / radius²)²`. We recompute normals before sampling.

| Stock CPU Villa comparison | 13 original grids | 52 edited grids |
| --- | ---: | ---: |
| Supported layer samples | 404,041 | 1,616,102 |
| Unsupported layer samples | 90,284 | 361,198 |
| Exact values against independently cropped original CT in the same frame | 404,041 | 1,616,102 |
| Exact values against the 128³ native frame | 147,436 | 586,121 |
| Maximum absolute difference after changing frames | 0.000939 | 0.000939 |

Changing the local origin changes float32 rounding. The final row rounds up. Of the original supported values, 191,817 came from the six crop-only keys. Across the edits, 197 layer samples gained support and 259 lost it. These are overlapping measurements on previously examined training data. They test the software and the alternate bytes. They do not measure generalization, better segmentation or ink recovery.

## Reproduce the scan comparisons

The [crop manifest](results/bounded/cubes.json) retains failed comparisons. The kit needs no scans to rerun the examples. For an independent extraction, the following commands use the **full tagged repository**. The first downloads 12 pinned ranges totaling 168 MiB when the cache is empty. Omit `--fetch` to work offline. The final two require the original native blocks in `ct-train/PHerc0343P/volumes/…/0/Z/Y/X`, the [original mesh files](results/local/source/PHerc0343P), and the pinned CPU reader. See the [native training data](results/local/training.json) and [whole-block procedure](RANGE_RECOVERY.md#replay-all-comparisons).

```sh
python3 bounded_ct.py --cache ranges --all --fetch
python3 bounded_kit.py --cache ranges
python bounded_view.py
python bounded_audit.py --cache ranges --reference ct-train
python bounded_edit_audit.py --cache ranges --reference ct-train
```

[Report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A public key, the step you tried, your reader version and what happened are enough. For your own data, describe the shapes and axis order. Omit private files, local paths and credentials.

## Alternate download

If a direct link gives an error, the following optional Python 3 snippet requests the same viewer from GitHub's public Git blob API. For the ZIP, change the first line inside the script to `name = "cube-kit.zip"`. It checks the length and SHA-256 before saving and leaves existing files alone. Run in Bash or Zsh. The API may rate-limit anonymous requests.

```sh
python3 -I - <<'PY'
name = "inspect.html"
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

files = {
    "inspect.html": (4792203, "2251f9a3f5375d14aabbdefd50f1da17776f4db9",
        "a0ea7433186e13191deb2b833b0abb18dffe772f84c7e9566ff833e9b54d7489"),
    "cube-kit.zip": (3736190, "edbec2c543811ee39d2c63b833f61678c9729475",
        "942fc7e2b861e0328956390171996e541e92ee46d8a1444bfc0232a664da97f5"),
}
size, blob, digest = files[name]
base = "https://api.github.com/repos/sailawaycomesail/papyrus-surface-transfer/git/blobs/"
url = base + blob
req = Request(url, headers={"Accept": "application/vnd.github.raw+json"})
with urlopen(req, timeout=60) as response:
    if response.status != 200 or response.geturl() != url:
        raise SystemExit("Unexpected response")
    data = response.read(size + 1)
if len(data) != size or sha256(data).hexdigest() != digest:
    raise SystemExit("Unexpected file. Check the version.")
with Path(name).open("xb") as out:
    out.write(data)
print("Verified and saved", name)
PY
```

Vesuvius Challenge and contributors supplied the scan, surface coordinates and metadata. Derived crops, coordinates, images and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [credits](DATA.md) and [MIT code license](LICENSE). OpenAI Codex agents implemented and tested the examples.
