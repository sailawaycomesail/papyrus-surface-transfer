# Render PHerc0841 kit A with Villa

The [bridge guide](BRIDGE.md) covers the kits, depth plan and automatic extraction. This page gives the equivalent direct command for Villa’s `vc_render_tifxyz`. The [native bridge](BRIDGE_BUILD.md) also exports floating-point samples, XYZ and signed normals for comparison.

## One local command

Use the directory containing the extracted `A/` folder. It includes the cropped donor scan `A/crop.zarr`, local surface `A/surface.tifxyz` and `A/crop.json`. Set `VC_RENDER_TIFXYZ` to the executable if it is outside your search path. Choose a new output directory.

```sh
field=./A
out=./villa-A
renderer=${VC_RENDER_TIFXYZ:-vc_render_tifxyz}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$renderer" --volume "$field/crop.zarr" --group-idx 0 \
  --segmentation "$field/surface.tifxyz" --scale 1 --cache-gb 1 \
  --crop-y 15 --crop-x 18 --crop-height 128 --crop-width 128 \
  --surface-interpolation bicubic --flip-normals \
  --num-slices 82 --slice-step 0.25656630365150546 \
  --pyramid 0 --tif-output "$out"
```

The CLI takes the **Zarr group root** and selects level 0. The native bridge takes the array directory `crop.zarr/0`. Row 15 and column 18 are local raster coordinates in the cropped surface for segment `20260220213127`. Preserve its halo and the local XYZ origin. The normal sign here is specific to this example.

Expect **82 grayscale TIFFs**, `00.tif` through `81.tif`, each 128 × 128 pixels. This CLI build warns that it cannot infer the physical voxel size from the kit. The command already gives the slice step in donor voxels. Adding `--voxel-size 9.366 --voxel-unit micrometer` set TIFF resolution tags and left every decoded pixel unchanged in our A run. Such tags describe the nominal donor scale. Surface distortion can change the physical spacing of neighboring pixels.

## Keep the right 21 planes

Villa [centers 82 layers at index 40.5](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L280-L296). The requested step is 2.403 µm divided by 9.366 µm per donor voxel. Keep zero-based indices **1, 5, …, 81**, in order. With the sign already applied, layer `j` then sits at `(4j − 39.5) × 2.403` µm along the flipped normal. This gives +1.2015 µm at the middle layer. A directly centered 21-plane render would put that layer at zero. The physical arithmetic is nominal since the CLI stores the step and offsets in single precision.

From the project directory, with `villa-A/` in the current directory, use the same strict TIFF reader as the [comparison](bridge_parity.py).

```python
from pathlib import Path
import hashlib
from bridge_cli import numbered

stack = numbered(Path("villa-A"), 82, (128, 128))
target = stack[1::4]
assert target.shape == (21, 128, 128)
print(hashlib.sha256(target.tobytes(order="C")).hexdigest())
```

Our A run gave `9f387448a242377e0318c66068346330edbfc3a8fdf52da7c1278e4661ad83d2` for those decoded uint8 pixels. This fingerprint identifies one build and kit. Compiler and library differences can affect rounding. The kit’s `reference.tif` comes from a separate fine scan and serves as a comparison, so its hash differs. See [data credits and terms](DATA.md).

## Renderer provenance

We used [ScrollPrize/villa at `54e1f07ad8097953035351f4b1db834ee1d59c99`](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). Follow [Volume Cartographer’s installation instructions](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/README.md#installation-instructions) for a standard build. With its applications already configured in `build-vc`, the [upstream target](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/CMakeLists.txt#L62-L63) can be built separately.

```sh
cmake --build build-vc --target vc_render_tifxyz --parallel 2
export VC_RENDER_TIFXYZ="$PWD/build-vc/bin/vc_render_tifxyz"
"$VC_RENDER_TIFXYZ" --help
```

Our test used a **focused CPU build** on Ubuntu 26.04.1 x86-64 with GCC 15.2, CMake 4.2.3, Ninja 1.13.2, OpenCV 4.10, Boost.Program_options 1.90 and OpenMP. We checked the selected source files against their Git blobs. The [unmodified renderer source](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp) had SHA-256 `368c75c2b2fe723d95bf7525239d0743241eea35bd67c485228543010434e7dd`.

A local CMake project compiled that entry point, the required Volume Cartographer core sources and Villa object-store and geometry code. It used empty CMake interface targets for dependency discovery and supplied the actual headers and libraries explicitly, including the [pinned CPU reader build](DEMO.md#reproduce) with CUDA disabled. We used local header and library search paths, precompiled headers, GNU C++20 with `-O0 -g0 -DNDEBUG -fopenmp` and section garbage collection in the focused build. The standard Volume Cartographer project requests C++23. The local wrapper set library paths and one-thread limits and passed all CLI arguments through unchanged. No upstream implementation files or sampling routines were changed.

The local executable passed `--help` and Villa’s [linear normal-continuity regression](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/test/test_render_tifxyz_normals.py). Across A, B and C, [18 local Zarr-to-TIFF runs](results/bridge/cli.json) yielded 1,110 images. All 18,186,240 decoded pixels matched the rounded native bridge output. Both paths share Villa’s sampler, so this checks integration and image conversion. It cannot establish that the underlying registration is correct. The tests do not establish parity with other packaged builds, the VC3D GUI, CUDA or remote storage. This project does not distribute a Villa binary.
