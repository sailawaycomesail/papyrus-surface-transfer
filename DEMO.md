# Following a papyrus surface into a new CT reconstruction

The selected transfer preserves recognizable fiber patterns in three areas about 4–5 mm across. The strongest match to the surrounding layers occurs at **zero additional normal offset** in all six central cross sections. These are local checks. Repeated layers, damaged material and errors in the original segmentation can still make a match ambiguous.

![Source CT, December CT on the original coordinates and December CT on the selected grid, with a cross section below each image](results/demo/overview.png)

## Compare the four mappings

Open a plate at full resolution to see the source, unchanged coordinates, the axial baseline, the affine and the smooth model side by side. The numbers below are zero-mean normalized cross-correlations (NCC) between each surface image and its source. A score of 1 means perfect positive correlation. Bold marks the model selected from training landmarks alone by [leave-one-height-out validation](selection.py).

| Full plate | Centre row, column | Unchanged | Axial + shift | Affine | Smooth | Raw scores |
|---|---:|---:|---:|---:|---:|---|
| [PHerc0139](results/demo/PHerc0139/plate.png) | 186, 90 | 0.2060 | 0.8878 | 0.8253 | **0.9784** | [JSON](results/demo/PHerc0139/metrics.json) |
| [PHerc0814](results/demo/PHerc0814/plate.png) | 71, 971 | 0.0649 | 0.9310 | 0.9119 | **0.9808** | [JSON](results/demo/PHerc0814/metrics.json) |
| [PHerc0009B](results/demo/PHerc0009B/plate.png) | 185, 70 | 0.1630 | 0.9308 | **0.9385** | 0.9285 | [JSON](results/demo/PHerc0009B/metrics.json) |

The axial baseline uses constant X and Y shifts plus a linear scale and shift in Z. It beats the affine on these particular PHerc0139 and PHerc0814 patches. The smooth model improves both further. On PHerc0009B, the affine wins by a small margin. The three examples come from previously studied segments and do not form a fresh holdout.

**Inspect finer structure.** Subtracting a Gaussian blur with a three-pixel standard deviation before scoring gives selected-model NCCs of 0.954, 0.954 and 0.866, respectively. To see whether one bright inclusion dominates, the JSON also reports 36 disjoint 80 × 80 tiles per image, omitting the final row and column. In these examples the selected model beats both unchanged coordinates and the axial baseline in all 108 tiles. The lowest selected tile score is 0.885. Neighbouring tiles share structure and cannot be counted as independent trials.

## Read the cross sections

The orange marks sit outside the images. In the large surface view, the marks locate the centre row and column. In each narrow strip, they locate the grid itself, at zero normal offset. Follow the bright ridges and the dark gaps on both sides of that line. The first strip runs along the middle row, the second down the middle column. The last panel shows an ordinary XY slice through the central vertex, averaged over three Z positions. Each method places its own centre in the scanner frame.

| Sample | Selected model | Row NCC | Column NCC | XY NCC | Best offsets, row and column |
|---|---|---:|---:|---:|---:|
| PHerc0139 | Smooth | 0.9690 | 0.9681 | 0.9548 | 0, 0 |
| PHerc0814 | Smooth | 0.9496 | 0.9521 | 0.9652 | 0, 0 |
| PHerc0009B | Affine | 0.9326 | 0.9302 | 0.9482 | 0, 0 |

The row and column scores use the full 97-pixel strip. A separate offset check compares the middle 33 pixels of depth in the source strip against equally sized bands in the destination, shifted by every integer from −24 to +24 voxels. Each score pools the full width. The JSON stores the 49 scores in that order. The offset check never adjusts the rendered coordinates. A zero peak alone provides weak evidence. For example, unchanged PHerc0009B also peaks at zero, but its full strips correlate at only 0.233 and 0.195. These profiles help check layer correspondence locally. They do not establish a winding number, a correct recto or verso assignment, or ink recovery.

## How the regions and images were made

1. Start at the first [mesh probe](README_mesh.md#full-resolution-ct-checks) on each scroll. Find the nearest centre on the same source segment with a complete 25 × 25 neighbourhood, by squared row and column distance. Resolve ties in row-major order. The PHerc0814 centre moves from (86, 1023) to (71, 971). The other centres stay fixed. Selection uses no new CT scores.
2. Use 24 × 24 quads, 16 times the area in grid cells of the earlier 6 × 6 comparison. Map the original control points independently with each model. Interpolate each quad bilinearly with 20 intervals per axis, producing a 481 × 481 raster including both ends. The physical spans in the figures are arc lengths along the two central lines.
3. Derive normals from column and row tangents of the dense XYZ positions. For each surface pixel, trilinearly sample level-0 CT at normal offsets −1, 0 and +1 voxel and average. For each curved cross section, sample −48 through +48 voxels with increasing offsets down the image. The direction depends on mesh orientation. XY uses scanner X to the right and Y down.
4. Compute the scores before display conversion. Within each view on each sample, pool the five images and map the 0.5th and 99.5th percentiles to black and white. Individual PNGs are 8-bit grayscale. The overview resizes these images. The full plates preserve their original pixel dimensions.

## Native Villa compatibility

The [C++ bridge](demo_villa.cpp) uses the unmodified CPU library from [Villa at 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader). It calls [vcr::tifxyz::read and Surface::resample](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/include/vc_reader/tifxyz.hpp). The native reader supplied the XYZ rasters for these plates. The Python code loaded the scan chunks, sampled CT and drew the figures. This is a library-level integration. Interactive VC3D import and GPU rendering remain untested.

- [All five selected-model archives](results/demo/villa-selected.json) passed native readback for **94 grids and 7,496,586 valid vertices**. The audit verifies source pins, packed file digests, the model and destination for every grid, and equality with a fresh transfer from the source. Native XYZ and validity agree exactly with independent TIFF decoding. Scale, UUID, shape and retained counts also agree.
- The [separate affine audit](results/demo/villa-readback.json) covers 75 grids and 7,006,347 valid vertices on the three original samples. Those source grids overlap the selected set.
- For the plates, the bridge reads each full grid, then restricts interpolation to the complete 25 × 25 region. This keeps pixels on the last row or column from choosing a neighbouring quad with a hole. The largest difference between native and SciPy raster positions across all 15 panels was below 0.0013 voxel. This comparison checks implementation consistency. It does not measure anatomical accuracy.

## Reproduce

Run from this directory with the [project environment](README.md). The offline tests and plate layout need no CT downloads. The render commands overwrite corresponding files in `results/demo/`. Use a working copy to preserve the published figures.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_demo
python demo_plates.py

# Build the 75 affine grids and cache the original surfaces if needed.
python mesh.py
# Portable rendering via NumPy and SciPy, optionally with --sample PHerc0139
python demo.py --workers 4 --raw ../demo-arrays
python demo_plates.py
```

The optional `--raw` directory receives one compressed NumPy file per sample with float32 arrays such as `surface_smooth` and `row_source`. Each sample's `decoded-sha256.json` identifies every decoded 64³ block by volume ID and Z,Y,X chunk index. Digests cover contiguous uint8 bytes in ZYX order. The example uses 928 distinct blocks across six volumes. The code requests only the blocks and index ranges it needs.

For the upstream checks, use a separate Villa checkout at the pinned commit. Install the [native build dependencies](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/README.md#native-catalog) for your system. The tested platform was Linux x86-64 with GCC 15.2 and CMake 4.2. The CPU build also requires development headers for curl, SQLite, zlib, zstd, LZ4, TIFF, JPEG, PNG, nlohmann-json and xxHash. CMake obtains vc-delta3d v0.3.2 when absent. The bridge and library run locally.

```sh
villa=/absolute/path/to/villa
build="$PWD/../villa-cpu-build"
test "$(git -C "$villa" rev-parse HEAD)" = 54e1f07ad8097953035351f4b1db834ee1d59c99 || exit 1
cmake -S "$villa/vc_reader" -B "$build" -G Ninja \
  -DVC_READER_ENABLE_CUDA=OFF -DVC_READER_BUILD_PYTHON=OFF \
  -DVC_READER_BUILD_C_API=OFF -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O1 -DNDEBUG"
cmake --build "$build" --target vc_reader_native -j 2
g++ -std=c++20 -O1 -I"$villa/vc_reader/include" -I"$build/include" \
  demo_villa.cpp -L"$build" -lvc_reader_native -Wl,-rpath,"$build" -o "$build/demo-villa"

# Use the selected ZIP files in results/selected/ and the pinned source caches.
python bundle_sources.py
python demo_audit.py "$build/demo-villa" --selected
python demo_audit.py "$build/demo-villa"
python demo.py --villa "$build/demo-villa" --raw ../demo-arrays
python demo_plates.py
```

The full audit uses the five ZIP files and their matching JSON manifests. The audit also accepts `--root PATH --output REPORT.json` for a directory of local grids, which checks native decoding against the TIFF files without recomputing a transfer.

All CT, mesh data and derived research images come from the [Vesuvius Challenge](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md) for attribution, exact scan identities and changes.
