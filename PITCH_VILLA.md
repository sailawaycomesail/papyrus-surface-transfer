# Sampling TIFXYZ grids with Villa

The [native audit](results/pitch/villa.json) tests how Villa reads and interpolates the 94 grids in the five [selected archives](results/selected/). It repeats the checks on temporary copies made by [pitch.py](pitch.py) for a target pitch of **9.596 µm**. The same 7,496,586 valid control points and 4,027,220 holes survived in both sets. The three coordinate TIFF files in each copy were byte-identical to the originals.

## What changed in the sampled maps

| Measurement across 188 grid directions | Original scale | Adjusted scale |
|---|---:|---:|
| 5th percentile of local pitch medians | 8.632 µm | 9.530 µm |
| Median | 9.357 µm | 9.595 µm |
| 95th percentile | 36.762 µm | 9.666 µm |
| Median absolute distance from the target | 0.267 µm | 0.018 µm |
| Directions within 5% of the target | 104 | 188 |

The local median moved closer to the target for 187 of 188 directions. For the remaining direction, columns on PHerc0814 segment `20250925204843`, it moved from 9.507 to 9.749 µm. Both measurements lie within 5% of 9.596 µm. Six PHerc0814 surfaces originally had local pitch medians above 36 µm in both directions.

The audit selects complete cells by row-major rank at 10%, 30%, 50%, 70% and 90% of each grid's complete-cell list. For each scale, it rounds the selected cell centers to the nearest output pixel and fits a 49 × 49 window around each, shifting inward at the boundaries. Villa samples the five windows. For each grid and direction, the audit pools positive finite 3D distances between adjacent output pixels within each window, takes the median and multiplies by the volume's isotropic voxel pitch. The table gives each of the 94 row medians and 94 column medians equal weight.

These windows share their anchors with the corresponding original regions. Their physical footprints can differ, and nearby windows can overlap. The calibration and checks use the same surface geometry. The 5% band is a descriptive threshold. The result measures spacing, without establishing local sheet identity, detector accuracy or an optimal physical resolution. A global scale change cannot undo folds, fill holes or prevent local variation.

## Two sampling conventions

**Use the original grid to recover an existing UV map.** A metadata scale changes the correspondence between pixel indices and control-grid addresses. An annotation or texture stored in old pixel coordinates must be remapped before overlaying it on a new raster.

- In [TIFXYZ metadata](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/tifxyz/tifxyz.cpp), file order is `[column, row]`. Villa reverses this into `[row, column]` in memory. Each scale is a step in control-grid intervals per output pixel. The Python bridge uses row first for origins, shapes and steps, and X, Y, Z for output channels.
- The native `fullShape()` uses the reciprocal of a float32 scale, multiplies by the stored dimension and rounds half up. For example, seven stored columns at scale 0.4 give 17 output columns. Using a float64 scale throughout would give 18. Native `fullRaster()` uses the double-precision step and starts at `index × scale` on each axis.
- The archived pooled detector inputs on w016 and 46527 used `(index + 0.5) / 5` on both axes. The [six reader fields](results/reader/index.json) contain 632,437 finite XYZ references and 6,539 holes. With that explicit origin and step 0.2, native interpolation matched the support pattern exactly and the largest 3D difference was **0.001197 voxel or less**. Without the half-pixel shift the six median differences ranged from **0.724 to 0.733 voxel**. This comparison reads only the existing XYZ member of each field archive.
- The [native linear interpolator](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/points.hpp) requires four valid corners, even at an integer address. At an interior grid line it selects the cell toward increasing indices. At the final control row or column it uses the last cell. Beyond the final vertex it returns NaN, so the nominal full canvas can have a missing strip along its bottom and right edges.

## Replay and use locally

Use the CPU build and dependencies in [DEMO.md](DEMO.md#reproduce) at [Villa commit 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader). From this repository's root, with `villa` pointing to the checkout and `build` to the directory containing `libvc_reader_native.so`, compile the [bridge](pitch_villa.cpp).

```sh
g++ -std=c++20 -O1 -I"$villa/vc_reader/include" -I"$build/include" \
  pitch_villa.cpp -L"$build" -lvc_reader_native -Wl,-rpath,"$build" -o "$build/pitch-villa"
export PITCH_VILLA_BINARY="$build/pitch-villa"
python -m unittest -v test_pitch_villa
python pitch_villa.py "$PITCH_VILLA_BINARY" audit --verify
```

The replay checks archive members against the supplied digests, the metadata UUID and scale, native stored and full dimensions, all XYZ words and the entire validity mask. Native `measureSpacing` takes the upper middle positive edge length for even counts. The audit independently checks that convention. The calibration uses the ordinary midpoint median, so the two summaries can differ slightly. The largest adjusted discrepancy using Villa's upper middle edge was 0.000037 µm.

A sixth window at the lower-right corner tests the canvas boundary and is excluded from the pitch medians. Across all 2,708,328 requested pixel addresses, the original and adjusted rasters matched the independent bilinear implementation's missing masks. The maximum difference on valid XYZ samples was below 0.003645 voxel. The reference converts grid addresses to float32 as [Villa does](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/grid.cpp), then interpolates in float64. The verification command compares the complete numerical report. To inspect differences on another CPU or compiler, use `audit --output new-report.json` with an unused path. The tests run their portable subset when the bridge environment variable is unset.

For example, compare the first 128 × 128 pixels at pooled UV (3968, 3328) on the original w016 grid. These commands write separate NumPy arrays without reading scan pixels.

```sh
python -m zipfile -e results/cross/w016.zip example-w016
grid=example-w016/PHerc0139-w016-20261223220525.tifxyz
python pitch_villa.py "$PITCH_VILLA_BINARY" raster "$grid" 3968 3328 128 128 native.npy
python pitch_villa.py "$PITCH_VILLA_BINARY" raster "$grid" 793.7 665.7 128 128 centered.npy --step-rc 0.2 0.2
```

The [Python API](pitch_villa.py) is `raster(binary, grid_path, origin, steps, shape)`. Use `steps=None` for a window inside the full-resolution canvas. With explicit positive steps, both the fractional origin and step sizes are in stored-grid units. The result is a float32 array of shape `(height, width, 3)` in level-0 volume voxels. Missing points are NaN triples. The bridge limits each raster to 16,777,216 positions and reads the local grid into memory. The test covers native CPU library calls. The interactive VC3D application and GPU rendering were outside its scope.

[Vesuvius Challenge data](https://scrollprize.org/data) and derivatives are provided under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md) for attribution and provenance. OpenAI Codex agents performed these automated checks without independent human verification.
