# Using December ray exports in Villa

**Use the stored vertices and `valid.tif` to address the exported stack.** Villa’s linear raster can drop additional samples next to holes, even at integer coordinates. In the [five example exports](results/rays/examples.zip) the native CPU reader recovered all 80,903 valid vertices and all 1,017 holes exactly. A linear query at those same integer addresses returned **393 fewer valid positions**.

## What the coordinates mean

Each `.tifxyz` stores a dense 128 × 128 local grid with unit scale. The renderer already applied the original UV phase and spacing. Local row 0, column 0 is the first stored vertex. Applying another half-pixel shift would move the query to a cell center.

* `xyz.tif` contains three float32 pages in X, Y, Z order. Its coordinates are at **zero offset**, in December level-zero voxels. The native grid contains the same XYZ words. Missing positions contain (−1, −1, −1).
* `normal.tif` contains the three signed unit-direction components. At valid pixels the position of plane `k` is `XYZ + depth_voxels[k] × normal`. Use the offsets in `map.json` and the saved directions. Recomputing normals from the masked surface can alter the rays.
* `stack.tif` contains 21 uint8 slices ordered depth, row, column. The standalone `plane10.tif` equals zero-based stack page 10. **Plane 10 lies +1.1995 µm along the signed ray.** The plane spacing is 9.596 µm.
* `valid.tif` selects the 128 × 128 usable vertices. At a rejected pixel all 21 intensities and three direction components are zero. A valid intensity can also be zero. The 127 × 127 `quad_ok.tif` records internal cell decisions. Vertex validity requires all four incident cells, including the exterior ring at crop boundaries.

## Why the raster loses nearby points

Villa’s [linear interpolation](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/points.hpp) requires all four corners of the chosen cell. At an interior integer address it chooses the cell extending toward increasing row and column. At the final row or column it uses the last cell on that axis.

For example, PHerc0009B has a valid vertex at local row 54, column 1. Its enclosing cell has a hole at row 55, column 2. Villa reads the stored vertex but returns a NaN triple for the linear query at (54, 1). This is an interpolation restriction. The corresponding exported CT ray remains present.

| Scroll | Segment and site | Stored valid | Stored holes | Valid integer raster | Additional gaps |
| --- | --- | ---: | ---: | ---: | ---: |
| PHerc0009B | 20250919125605-2 | 16,219 | 165 | 16,156 | 63 |
| PHerc0139 | 20260422000000-2 | 15,954 | 430 | 15,805 | 149 |
| PHerc0211 | 20261028201525-1 | 16,384 | 0 | 16,384 | 0 |
| PHerc0814 | 20250925222237-3 | 16,366 | 18 | 16,354 | 12 |
| PHerc1447 | 20260928183144-2 | 15,980 | 404 | 15,811 | 169 |
| **Total** | **5 fields** | **80,903** | **1,017** | **80,510** | **393** |

These examples were selected **after measurement**. For each scroll the selection takes the field with the largest decrease in cells having a nonpositive corner Jacobian between the original and guarded directions. The full field ID breaks ties. They illustrate file behavior. Use [all 279 fields](results/rays/fields.json) to assess the method.

## Reproduce offline

Build the bridge following [the native instructions](PITCH_VILLA.md#replay-and-use-locally), using [Villa commit 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader). Set `PITCH_VILLA_BINARY` to that executable, or pass `--binary PATH`. The receipt names the expected upstream source revision and hashes the bridge source. It cannot identify how an arbitrary local binary was built.

Run these commands from the repository root with a new extraction directory. No CT cache or connection is needed.

```sh
python -m zipfile -e results/rays/examples.zip december-examples
python -m unittest -v test_ray_villa
python ray_villa.py --root december-examples --verify
```

To compare on another platform, use `--out new-report.json` in place of `--verify`. The [verifier](ray_villa.py) compares the following against the [saved receipt](results/rays/villa.json).

1. Reconstruct positions, signed guarded directions and the two support masks from the original selected grids and halos using the [independent replay](ray_verify.py). Check the TIFF axes, page order, fills, hashes, field identity and depth offsets. At all 21 offsets the maximum difference between coordinates computed from the float32 exports and from the independent float64 geometry was below 0.000518 voxel.
2. Recompute the eight-neighbor trilinear chunk footprint and compare the 75 field-level chunk entries and digest ledgers. The check uses the exported images and recorded hashes. It does not reread raw CT payloads or independently verify their intensities.
3. Read every native XYZ word and validity flag. Check scale, dimensions, UUID, bounding box and edge medians. Compare all 81,920 integer addresses and all 80,645 cell centers to the four-corner rule. The 80,510 usable integer queries matched their stored coordinates exactly. Of the cell centers, 79,279 were usable. Their maximum 3D deviation from the four-corner average was below 0.000883 voxel.

The test covers the local CPU reader. It does not test the interactive viewer, sheet identity or detector accuracy. The [Vesuvius Challenge data](https://scrollprize.org/data) and derivatives carry [CC BY-NC 4.0 terms and attribution](DATA.md).
