# PHerc0500P2 · one fine surface in two scan volumes

[Download both TIFXYZ grids](results/p2/grids.zip) · [Geometry checks](results/p2/grids.json) · [Native Villa checks](results/p2/grid_villa.json) · [Input hashes](results/p2/grid_sources.json)

These grids let you look up the same point on segment `20250825181859--1` in two destination scans. Unpack the ZIP and choose the `.tifxyz` directory ending in the ID of the scan you have. Keep its four files together. The download contains geometry only.

| Destination | Volume ID | Mapping from the fine scan | Median pitch along row / column |
|---|---|---|---|
| Mid, 4.317 µm | `20250528085330` | [Mid-to-fine revision 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/transforms/20250528085330-to-20250526151718-r2/fit/transform.json), inverse | 8.878 / 8.870 µm |
| Coarse, 9.362 µm | `20250820143440` | [Fine-to-coarse revision 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/transforms/20250526151718-to-20250820143440-r2/fit/transform.json), forward | 8.899 / 8.889 µm |

## Find a point

Both grids retain the **1,238 × 694** controls of the [original fine surface](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/mesh/20250825181859-on-20250526151718-2.215um.tifxyz/meta.json) on `20250526151718`. The fine scan’s [level-2 layer canvas](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718.zarr/2/.zarray) has 6,190 rows and 3,470 columns. Each control interval spans 20 fine pixels, or 5 pooled pixels at scale `[0.2, 0.2]`. Nominal pooled pitch is 4 × 2.215 = 8.860 µm. The table reports actual adjacent control distances times that scale and the destination voxel size.

For zero-based pooled pixel `(r, c)` use fractional control coordinates `((r+0.5)/5, (c+0.5)/5)`. This locates the center of a pooled 4 × 4 bin. When calling Villa’s generic `fullRaster`, supply the centered origin explicitly with the raster API to avoid a half-pixel difference. The native layer rasters from the mid and coarse acquisitions have their own UV layouts.

Here is a local lookup with NumPy and tifffile. Run this inside the extracted directory.

```python
from pathlib import Path
import numpy as np
import tifffile

r, c = 3095, 1735
y, x = (r + 0.5) / 5, (c + 0.5) / 5
i, j = int(y), int(x)
for folder in sorted(Path(".").glob("*.tifxyz")):
    xyz = np.dstack([tifffile.imread(folder / f"{axis}.tif") for axis in "xyz"])
    q = xyz[i:i+2, j:j+2].astype(float)
    if min(r, c) < 0 or q.shape != (2, 2, 3) or not np.isfinite(q).all() or (q < 0).any():
        print(folder.name, "unsupported")
        continue
    point = np.einsum("i,j,ijk->k", [1-y+i, y-i], [1-x+j, x-j], q)
    print(folder.name, np.round(point, 2))
```

Expect XYZ near `(4618.35, 4457.44, 7896.65)` on mid and `(1951.51, 1842.70, 3990.12)` on coarse. Values are absolute level-zero XYZ in each scan’s own voxels. A ZYX volume indexes these in reverse order. Check every interpolation and ray footprint against its actual support and volume limits. Missing controls are exactly `(−1, −1, −1)`. A control or valid cell center alone cannot certify a whole sampling ray.

## What the checks establish

- Both transfers keep 572,070 present controls and 287,102 holes. The [code](p2_grid.py) applies the published affine and its appropriate fitted spline residual. The affine already includes scaling. Each grid has a new UUID, updated bounding box and native XYZ units.
- On the two smaller, paired `-t2` meshes, all 38,233 present fine controls project within 0.000492 coarse voxel of the corresponding stored position. Those meshes have a different sampling lattice. There is no matching mid `-t2` lattice in this set. For mid we checked both transformation directions by round trips. On all 572,070 transferred controls, returning to the fine scan differed by at most 0.013576 fine voxel from mid and 0.007616 from coarse. Both procedures check numerical consistency of shared calibrations. Neither tests registration against an independent landmark.
- The fine-to-coarse affine includes a large rotation. The code transforms the row-cross-column normal by the inverse transpose of the map’s linear part, then compares that prediction to the actual transferred cell-center normal in the destination frame. All 570,020 complete cells in each target have a positive dot product, with minimum cosine above 0.999997. This center check cannot rule out folds elsewhere.
- The [native Villa reader](PITCH_VILLA.md#replay-and-use-locally) at `54e1f07ad8097953035351f4b1db834ee1d59c99` reproduced all XYZ and sentinel locations in both extracted grids. Across 11 windows per grid, 52,822 positions including 4,802 missing samples matched the predicted support. The largest finite 3D discrepancy against the independent linear raster was below 0.001821 destination voxel. This tests CPU import and interpolation only.

## Verify or regenerate

From the project root, use a directory for the 24 public geometry and calibration files (15.15 MB total). The first command allows downloads of missing pinned inputs. The rest run offline. Use a new directory for `--out`.

```sh
export P2_GRID_CACHE=./geometry-inputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python p2_grid.py --fetch --verify
python p2_grid.py --verify
python p2_grid.py --out ./new-grids
python -m unittest -v test_p2_grid
```

For optional native verification, [build the reader](PITCH_VILLA.md#replay-and-use-locally), set `PITCH_VILLA_BINARY` and run `python p2_grid.py --verify --reader "$PITCH_VILLA_BINARY"`. Add the same reader option when generating a new archive to write a native receipt. Alternatively `p2_grid.grids(directory, fetch=False)` returns `fine`, `mid` and `coarse` float32 XYZ arrays on the fine lattice, checking each array against its recorded hash.

The Vesuvius Challenge and its contributors supplied the scans, meshes and calibrations. See [data terms and credits](DATA.md). Retain the CC BY-NC 4.0 terms, attribution and change notes with the outputs.
