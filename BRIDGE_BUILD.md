# Sample a local CT crop with Villa’s CPU library

[bridge_villa.cpp](bridge_villa.cpp) calls the pinned [Villa grid sampler](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/include/vc_reader/grid.hpp). It exposes the floating-point stack, positions and signed unit normals before image conversion. It uses level 0 at scale 1 with an unrotated, single-piece TIFXYZ in local voxel coordinates. It requires no GPU or network connection at runtime.

## Build and run

Follow the [native build instructions](DEMO.md#reproduce) through the `vc_reader_native` target at Villa revision `54e1f07ad8097953035351f4b1db834ee1d59c99`. Retain the absolute `villa` and `build` paths. From this repository, link the bridge to that library.

```sh
g++ -std=c++20 -O1 -I"$villa/vc_reader/include" -I"$build/include" \
  bridge_villa.cpp -L"$build" -lvc_reader_native -Wl,-rpath,"$build" -o "$build/bridge-villa"
export BRIDGE_VILLA_BINARY="$build/bridge-villa"

# Set field to the unpacked example A directory containing crop.json.
field=./A
"$BRIDGE_VILLA_BINARY" "$field/crop.zarr/0" "$field/surface.tifxyz" \
  15 18 128 128 bicubic 82 0.25656630365150546 flip ./native-A
```

The arguments after the two paths are zero-based local row, column, height, width, `bicubic` or `linear`, slice count, positive step in donor voxels, `flip` or `keep`, and a new directory. Read `local_rc` from each example's `crop.json`. Supply the array directory itself. This small-crop reader accepts C-order ZYX Zarr v2 `|u1` arrays with dot keys, no compression or filters, and at most 65,536 chunks. Every chunk must exist at full padded size, including edge chunks. This prevents absent files from silently becoming fill. It rejects requests exceeding 4,194,304 pixels, 4,096 layers or 67,108,864 samples.

## Interpret the four files

`meta.json` records crop coordinates, grid and volume shape, the raster origin and step in control-grid units, orientation, both offset conventions and missing counts. The raw files are little-endian float32 in C order. Recover the requested 21 depths for this example as follows.

```python
import json
from pathlib import Path
import numpy as np

out = Path("native-A")
info = json.loads((out / "meta.json").read_bytes())
layers, height, width = info["shape_chw"]
ct = np.fromfile(out / "slices.f32", "<f4").reshape(layers, height, width)
xyz = np.fromfile(out / "xyz.f32", "<f4").reshape(height, width, 3)
normal = np.fromfile(out / "normal.f32", "<f4").reshape(height, width, 3)
target = ct[1:82:4]
support = np.isfinite(target)
image = np.rint(np.where(support, target, 0)).clip(0, 255).astype("u1")
```

The [renderer](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L229-L296) samples trilinearly in the volume for both surface modes. Bicubic uses Hermite patches. Linear uses interpolated vertex normals with patch fallback. The native normal points along the cross product of the column and row tangents. With `flip`, the bridge negates that normal for export and passes negated `request_offsets` to Villa's original surface. Use **xyz + offsets[k] × normal** for layer k, applying the sign once. XYZ is the unshifted surface. The 82-slice center is 40.5. Indices 1, 5, …, 81 give the target sampling phase, including the +1.2015 µm central offset in this example.

The bridge uses the [renderer’s canvas convention](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/src/QuadSurface.cpp#L359-L393). The CPU sampler [centers arithmetic on the requested raster](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/grid.cpp#L797-L825). For last-bit comparisons use matching raster extents. Floating-point rounding can differ when cropping an already rendered larger canvas.

Keep the support mask. The bridge warns and retains NaN for absent rays and excludes samples whose trilinear footprint uses fill beyond the local CT bounds. It checks individual layers on partial rays. Villa's byte conversion uses nearest-even rounding and zero for missing values. An out-of-volume interpolation in a standard render may blend fill with measured voxels. The bridge deliberately marks those samples missing. A zero inside the measured volume remains valid.

## Check the implementation offline

Run from the directory containing both Python files. They require NumPy and tifffile. Set `BRIDGE_VILLA_BINARY` as above. Point `--root` to the directory holding the three extracted example folders A, B and C.

```sh
python -m unittest -v test_bridge_villa
python bridge_edges.py --root . --out ../edge-report.json
```

Without the executable the two array and phase tests still run and the four native tests skip. With it, synthetic ramps check the sign, holes, partial rays, both interpolation modes and invalid requests. The second command needs the executable and checks 18 real rasters, including single columns, mesh corners and deliberately excessive depths. It independently reads the Zarr chunks and interpolates in float64 after modeling Villa’s float32 coordinate centering. The tested build matched the expected masks for all 85,589 finite and 75,403 missing samples. The maximum absolute error was 0.000042 CT units after rounding up, with identical nearest-even bytes. These checks cover local sampling and support only. Omit `--out` for a read-only summary.

See [DATA.md](DATA.md) for data credits and reuse terms.
