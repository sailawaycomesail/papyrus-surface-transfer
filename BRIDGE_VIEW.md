# Check the direction and starting depth of a Villa render

Save [the standalone comparison](results/bridge/view.html) to disk and open it in a current browser with JavaScript and `DecompressionStream` support. The 7.9 MB HTML file contains all six examples. It works offline without a server or installation.

## Try two checks

1. **Direction.** Start at field A, plane 4. Follow the dark opening and the bright curved edge in the fine reference across the native panels. Use **Play** or the depth slider to follow the structure. The unflipped view samples the other side of the agreed surface at this depth. In these fields the flipped normal follows the order of the fine scan.
2. **Phase.** Switch to **Phase**, press **Mid**, then select **Native differences**. This compares both native renders with the study target. Centering a 21-plane render puts plane 10 at zero. The study places it at +1.2015 µm. That small mismatch changes the sampled intensities even with the correct direction.

**Next mismatch** jumps to the next byte where the flipped 82-layer selection differs from the independently sampled target. It cycles through plane, row and column in C order. Compare the CT numbers in the flipped and target panels. The native rendering uses finite-precision positions and increments. A difference of one grayscale level can result from rounding near a half-integer.

## Find the same point

Each example covers 128 × 128 positions on the pooled surface canvas. Coordinates and layer indices start at zero. Interpolation changes the surface and its normals. All donor CT samples use trilinear interpolation.

| Field | PHerc0841 segment | Top row | Left column |
| --- | --- | ---: | ---: |
| A | `20260220213127` | 640 | 3328 |
| B | `20260220214732` | 640 | 2048 |
| C | `20260221022814` | 256 | 2432 |

- Tap or click a large plane. All four 19 × 19 loupes follow the same point. Dark padding beyond the boundary is display-only.
- Tap or drag on a thin strip to change column and plane at the chosen row. Each strip runs from plane 0 at the top to 20 at the bottom. The vertical axis follows index order even when the normal changes sign.
- Use `[` and `]` to step through planes, `0` for plane 10, and arrows to move one pixel or Shift-arrows for eight. Use `1`–`3` for fields, `D` or `P` for direction or phase, and `B` or `L` for surface interpolation. A focused select or slider keeps its native controls.
- The initial display stretches bytes 15–200 to black and white. **Raw gray** uses 0–255 directly. **Native differences** overrides those settings for the two Villa views, showing 12 times the absolute byte difference from the study target, clipped at 255. **CT** always reports the original byte.
- **r** is Pearson correlation against the fine reference over all 344,064 bytes per stack. A constant stack gives an undefined value. **MAE** is the mean absolute byte difference from the study target over the same stack. The [receipt](results/bridge/view.json) includes changed counts and maximum differences.

## Depth and coordinate conventions

The fine reference comes from scan `20260319124803` at 2.403 µm. It uses the supplied level-2 UV layers and averages four depth slices per plane as in [the earlier study](EIGHT.md). For index `j = 0…20`, the contributing slices are `13 + 4j` through `16 + 4j` inclusive. Their mean index relative to layer 54 gives the nominal signed depth `d = (4j − 39.5) × 2.403 µm`.

The other views sample scan `20250821151531` at 9.366 µm. The geometry readout shows global donor surface position **P** in XYZ voxel coordinates, the flipped increasing unit normal **N**, and the target point **P + N × (d / 9.366)**, with d in µm. The underlying archives retain float64 positions and float32 normals. Readouts round for display.

| View | Donor depth along N | Construction |
| --- | --- | --- |
| Unflipped | −d | Native 82-layer render, original normal, select indices 1, 5, …, 81 |
| Flipped | d | Same native selection after the sign change |
| Centered | d − 1.2015 µm | Native 21-layer render with flipped normal, 9.612 µm step |
| Study target | d | Independent float64 trilinear sampler on the same native geometry |

The native depths above are nominal. The 82-layer render uses a step of 2.403 / 9.366 donor voxels, stored in single precision, and centers on 40.5. Selecting `1 + 4j` gives the required half-layer phase. Simply reversing the 21 unflipped frames changes the starting depth by 2.403 µm. See the [direct Villa command](BRIDGE_CLI.md), [native sampler](BRIDGE_BUILD.md) and [native checks](results/bridge/native.json).

These three retrospective examples test a rendering convention. The appropriate sign depends on the surface orientation. Differences in scan resolution, contrast and registration affect comparisons with the fine reference. Similarity alone cannot identify a sheet or establish the presence of ink. There are no ink annotations or detector predictions in this file.

## Rebuild offline

Run from the project directory with NumPy available. The builder uses the six pinned [local archives](results/bridge/view-data/), [template](bridge.html.in) and [JavaScript](bridge_app.js). It needs neither the native sampler nor the original scans. The output directory must be new and its parent must exist.

```sh
python -m unittest -v test_bridge_view
python bridge_view.py --verify
python bridge_view.py --output ./new-bridge-view
```

The builder checks archive hashes, exact array names, shapes and dtypes, ray norms, donor bounds and the shared fine reference. `--verify` compares both generated files byte for byte. The published build used Python 3.14.4, NumPy 2.5.5 and zlib 1.3.1. Different deflate implementations can change compressed bytes, packet offsets and the HTML hash. Compare decoded data using the per-array SHA-256 values in `view.json`, computed over contiguous C-order bytes.

The page embeds six independently compressed base64 substrings indexed by half-open character intervals. Decode each substring separately and inflate with zlib. The receipt lists array order and dtypes. For a bicubic packet add the flipped CT bytes to the target and centered residuals. For a linear packet add the entire decoded bicubic record for that field byte by byte. All additions are modulo 256, including the bytes of the floating-point geometry. This is lossless storage. The browser does no geometric interpolation.

The data and derivatives retain the [Vesuvius Challenge attribution and CC BY-NC 4.0 terms](DATA.md). The page includes the dataset citation, changes and OpenAI Codex assistance disclosure. Keep them with redistributed copies.
