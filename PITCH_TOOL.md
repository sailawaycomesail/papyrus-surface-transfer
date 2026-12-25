# Measure the physical pitch of a TIFXYZ grid

[Save pitch.py](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/pitch.py) to inspect a local grid. Bring the **isotropic voxel size of the scan that the XYZ coordinates refer to**. The tool cannot infer it from the grid. It reads no CT intensities, calls no network services and needs no model.

Use the original grid for existing UV annotations. A coarser or finer raster can be intentional. A separate scale is useful when a downstream measurement or detector expects a particular physical pitch. Changing scale does not add detail to the scan, alter the traced sheet or establish ink.

## Try one grid

The standalone script was tested with Python 3.14, NumPy 2.5.5 and tifffile 2026.12.12. From a fresh directory with the script, install the two packages and select an unpacked grid. This example uses the [PHerc0814 grids](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/selected/PHerc0814-on-20261223201937.zip) from the December reconstruction. Other scans can have different voxel sizes.

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python numpy==2.5.5 tifffile==2026.12.12
. .venv/bin/activate
grid=20250928235954-smooth-on-20261223201937.tifxyz
python pitch.py "$grid" --voxel-um 9.362
python pitch.py "$grid" --voxel-um 9.362 --target-um 9.596
```

Both calls print JSON. The second previews a change without writing. To create a **separate** grid and inspect it, run these commands.

```sh
python pitch.py "$grid" --voxel-um 9.362 --target-um 9.596 --output example-9596.tifxyz
python pitch.py example-9596.tifxyz --voxel-um 9.362
```

| PHerc0814 segment 20250928235954 | Original | Separate copy |
|---|---:|---:|
| Stored rows × columns | 117 × 174 | 117 × 174 |
| Supported vertices | 13,235 | 13,235 |
| Estimated median pitch across columns | 36.8125 µm | 9.596 µm |
| Estimated median pitch across rows | 36.7961 µm | 9.596 µm |
| Villa full raster, rows × columns | 600 × 892 | 2,299 × 3,421 |

The larger raster takes about 14.7 times as many pixels. Check the proposed dimensions before rendering a stack. Neither shape guarantees support at every location. For this copy the middle 90% of local estimates span approximately 9.32–9.86 µm across columns and 9.35–9.76 µm across rows.

## What is measured

The grid stores XYZ points in scan voxels. Count each adjacent pair of stored vertices once along each axis, including boundary edges. Both endpoints must have three finite nonnegative coordinates and pass any vertex mask. Take the Euclidean length in 3D. Exclude zero lengths and never bridge a gap. Equal lengths at distinct locations still count. The pitch estimate is a local control-edge approximation. Interpolation, curvature, skew and discontinuities can affect actual distances between rendered samples.

For each axis, let `m` be the median length in voxels and `v` the voxel size in µm.

* `native_pitch_xy_um` is `m × v × scale`.
* `step_xy` is the proposed increment in stored grid units per raster pixel, `target_um / (m × v)`. Without a target this field is null.
* `axes.x` and `axes.y` report counts, percentiles and median absolute deviation divided by the median. An axis without positive edges has no pitch estimate. A warning identifies tails extending beyond ±10% of the median or a longest edge over twice the median.
* `complete_cells` counts four supported corners. For `valid_cells`, both triangles on the upper-left to lower-right diagonal must have positive area and their normals must have a positive dot product. This diagnostic leaves the edge population unchanged. It cannot exclude self-intersections or certify a surface.

The [Villa reader](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/tifxyz/tifxyz.cpp#L439-L458) stores scale in **X,Y order** on disk, across columns then rows. Shape fields in this tool are always rows then columns. [Villa fullExtent](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/tifxyz/tifxyz.cpp#L150-L167) uses a float32 scale and rounds the full extent to the nearest integer, with half ties upward. [Villa measureSpacing](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/tifxyz/tifxyz.cpp#L341-L426) takes float32 point differences and chooses the upper middle length for even counts. This tool subtracts in float64 and averages the middle pair. Small numerical differences are expected.

## Reuse coordinates safely

The output keeps each XYZ TIFF byte for byte. Its identifier is the new directory name without `.tifxyz`. Only scale, UUID and any necessary bounds update change in `meta.json`. Keep `pitch.json` with the copy. It contains the exact original metadata text, SHA-256 hashes, measurements, both conversion factors and the sampling convention. The original metadata may contain project-specific information. Review it before sharing.

At the native full-raster origin, `new_index = old_index × old_scale / new_scale` on each axis. Keep fractional positions. Converting rounded pixel addresses back can be lossy. Use the following with both directories from the example.

```python
import json
from pathlib import Path

from pitch import convert_uv

sidecar = Path("example-9596.tifxyz/pitch.json")
record = json.loads(sidecar.read_bytes())
old = json.loads(record["source_meta_json"])["scale"]
new = record["measurement"]["step_xy"]
xy = convert_uv([150.25, 93.5], old, new)
original = convert_uv(xy, new, old)
```

Use `centered=True` in both calls only for rasters that both sample at `(index + 0.5) × scale`. For cropped rasters, add the source crop origin first and subtract the destination origin after conversion. Check bounds, masks and geometry again. Regenerate textures, labels and derived maps from their authoritative sources using the intended sampling convention.

## Accepted inputs and safeguards

* Use a TIFXYZ directory with UTF-8 `meta.json`, `format` set to `tifxyz`, two positive finite scale values and, if present, `type` set to `seg`. Each of `x.tif`, `y.tif` and `z.tif` must be a single upright scalar float32 image of identical dimensions, at least 2 × 2. Some TIFF compression schemes require the optional `imagecodecs` package.
* An optional `mask.tif` must be a single unsigned or Boolean image matching the stored grid, with values 0, 1 or 255. Zero excludes the vertex. A supported mask is copied unchanged. Resolve multiresolution and ambiguous masks separately.
* Export requires a new directory outside the input, a distinct UUID, usable cells, no collapsed triangles or coincident neighbors, and usable native and proposed dimensions. Review any opposed cells before use. Their geometry stays unchanged.
* The script preserves recognized descriptive metadata and attribution files. Unknown metadata, extra companions or an existing pitch sidecar block export. Keep the originals intact. If needed, prepare a separate reviewed geometry directory with its vertex mask, provenance and credits. Never remove a mask merely to make a copy pass.
* For a NumPy array of shape `(rows, columns, 3)`, call `pitch.measure(xyz, scale_xy, voxel_um, target_um)`. Represent masked vertices with negative triples in a working copy. To exercise the [offline synthetic tests](test_pitch.py), run `python -m unittest -v test_pitch`.

Original software is MIT. Vesuvius Challenge source data and derivatives retain their [attribution and CC BY-NC 4.0 terms](DATA.md).
