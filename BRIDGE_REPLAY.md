# Replay the native rendering checks

[Practical workflow](BRIDGE.md) · [Direction test](BRIDGE_TRIAL.md) · [Pinned CLI build](BRIDGE_CLI.md) · [Native library build](BRIDGE_BUILD.md)

Use a fresh checkout and empty output paths. The [project environment](USAGE.md) pins the Python dependencies. For CT fetching, use the same VCD3D-capable environment as the [PHerc0841 study](EIGHT_METHODS.md). The two executables below are distinct. `VC_RENDER_TIFXYZ` is the official CPU command. `BRIDGE_VILLA_BINARY` is the small C++ program linked against the native library from the same revision. The release contains neither compiled binaries nor model weights.

## Before downloading any scans

```sh
python -m unittest test_bridge_depth test_bridge
python bridge_protocol.py
python bridge_pairs.py
python bridge_stress.py
python bridge_view.py --verify
python bridge_tool.py --verify
python bridge_trial_figure.py --verify
```

The figure scripts use the pinned DejaVu fonts. The browser pages are self-contained. [The matcher](BRIDGE_TOOL.md) processes local inputs and [the viewer](BRIDGE_VIEW.md) includes the six benchmark examples.

## Rebuild the three PHerc0841 fields

The following commands download selected public chunks into a cache outside the project. Omit `--fetch` to require already cached input.

```sh
export SCROLL_CACHE="$PWD/../bridge-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for site in A B C; do
  python bridge_crop.py "$site" "../examples/$site" --fetch
done
python bridge_audit.py --root ../examples --out ../source-check.json
cmp ../source-check.json results/bridge/source-check.json
python bridge_figure.py --root ../examples --verify
```

[Source audit](results/bridge/source-check.json). The reader decoded 184 distinct source chunk records, 130 already pinned in the earlier field ledgers. It checked all 19,157,121 donor bytes, 12,300,159 zero padding bytes and 1,032,192 pooled reference values. All 3,333 translated controls mapped back exactly. The 73,008 ideal bilinear checks include a 14-pixel halo and measure lattice arithmetic, separate from the native implementation’s float32 interpolation.

The cropped group is uncompressed OME-Zarr 0.4, one level, unsigned bytes in ZYX, with 64³ chunks. Its origin is local. Add `donor_origin_xyz` from `crop.json` to local XYZ to return to donor coordinates. The local TIFXYZ grid is cut from the [registered donor grids](results/eight/grids.zip), with the same integer translation subtracted from every control point. At scale 0.2 each control interval spans five raster pixels. Add five times `grid_start_rc` to recover global pixel addresses. The kit checks all supporting cells and the exact vertex round trip. The bundled crop covers the requested region and its interpolation halo. Edge crops elsewhere can be incomplete.

## Compare the two render paths

Set absolute paths for the two programs using the build guides above. To use the supplied data instead of fetching, extract each kit separately and place the `A`, `B` and `C` field folders under `../examples`.

```sh
python bridge_examples.py ../examples ../float-runs --binary "$BRIDGE_VILLA_BINARY"
python bridge_edges.py --root ../examples --out ../edge-check.json
python bridge_parity.py ../examples ../float-runs ../cli-runs --cli "$VC_RENDER_TIFXYZ"
python bridge_kit.py ../examples ../cli-runs
```

The native bridge records positions, signed normals and floating-point grid samples before image conversion. For each patch and each surface interpolation, the paths render both 82-plane signs and the 21-plane centered control. With the pinned CPU build, [all 18 runs](results/bridge/cli.json) matched after round-to-nearest-even conversion to unsigned bytes. That covers 1,110 images and 18,186,240 samples. Both paths share Villa’s sampler. The test checks the integration, flags and indexing. It does not independently measure geometric accuracy.

[Separate intensity check](results/bridge/native.json). A NumPy implementation evaluated trilinear weights in float64 at the exported native points. Maximum absolute error over all samples was below 0.00112 intensity unit. For the six sets of selected depths, 116 of 2,064,384 bytes differed from an independently sampled exact-depth target by one gray level. None differed by more. The target shares the native positions and normals. It is neither a human annotation nor the earlier guard stack. Different compiler flags, tile origins or volume backends can produce small rounding differences.

The edge test checks partial rays and missing positions explicitly. The floating-point bridge preserves unavailable samples as NaN. The public examples have complete support. A native TIFF alone cannot distinguish an unsupported zero from a genuinely black pixel.

## Rebuild the PHerc0009B test

Use the official CLI. The test does not require the native C++ bridge. The first invocation downloads the needed data and verifies the published sparse pattern. For an offline replay, omit `--fetch` and use a new output directory. To rescore a finished render folder without rendering again, run the second command.

```sh
python bridge_sparse.py ../direction-run --cli "$VC_RENDER_TIFXYZ" --fetch
python bridge_trial.py ../direction-run --reuse
python bridge_pairs.py --build ../direction-run --out ../new-pairs.npz
```

Here, `bridge_sparse.py` is the public entry point for a new render. The original strict loader in the [checkpoint](results/bridge/freeze.json) stops at an absent surface tile. The [sparse wrapper](bridge_sparse.py) only supplies a zero reference for a confirmed missing key under the pinned fill convention. It keeps those outcomes in the denominator. It leaves all other inputs, the geometry, scoring and assigned signs unchanged. See the [trial report](BRIDGE_TRIAL.md) for details.

## Data credit and scope

The original CT data, traced surfaces, transforms and derived images come from the [Vesuvius Challenge public data](https://scrollprize.org/data). Credit the contributors in [DATA.md](DATA.md) and retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). PHerc0841 uses [these scan and layer paths](results/eight/volumes.json) and [registered grid sources](results/eight/grid_sources.json). PHerc0009B uses [these scan and layer paths](results/nine/volumes.json) and [registration inputs](results/nine/sources.json). Changes include cropped and translated XYZ controls, a lossless local copy of donor CT, pooled fine reference pages, native renders, selected depths and visual comparisons. The original tools and data providers have not endorsed these results.

The project code is [MIT](LICENSE). Villa retains its own upstream licensing. OpenAI Codex agents implemented the research and ran the automated checks. No new papyrus text or independent human validation is claimed.
