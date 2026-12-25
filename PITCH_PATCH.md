# Export a registered PHerc0814 patch

Use [pitch_patch.py](pitch_patch.py) to save a 21-plane CT stack, its exact UV address, the surface coordinates and signed normals. The tool covers all seven matched PHerc0814 segments in the [pitch plan](results/pitch/plan.json). Each output covers one 128 × 128 square on the registered fine-layer canvas.

## Start offline

Use a full checkout of this release and the [core Python environment](USAGE.md#install). Run from the project root. Choose an unused folder in an existing directory for each export.

```sh
python pitch_patch.py --list
python pitch_patch.py 20250928235954 256 1792 ../example-patch --published
python pitch_patch.py 20260226000000 384 2944 ../example-control --published
```

`--list` gives the segment IDs, pyramid levels, control-grid increments, canvas sizes and all 21 published origins. `--published` reads the stored aligned stack and detector map, checks their array digests and reconstructs the geometry from the released grid. It needs no scan cache, checkpoint or network.

## Choose another origin

Enter the **zero-based upper-left row, then column** on that segment's canvas. Any integer origin can be checked, including one crossing a tile boundary. This command prints the registration and required CT chunk coordinates without reading CT or creating files.

```sh
python pitch_patch.py 20250928235954 257 1793 --check
```

The entire patch must fit inside the canvas and the interpolable grid. Every touched control cell must pass the [atlas checks](inspect_surface.py). The tool also checks for collapsed or reversing normals and tests the trilinear neighborhoods of every depth against the scan bounds. A blocked cell is reported in control-grid coordinates. Move the origin or start from one of the addresses in `--list`. A geometry check alone cannot establish available CT signal or correct sheet identity.

Set `SCROLL_CACHE` before launching Python. Only `--fetch` permits network access. It requests missing metadata, shard indices and compressed CT ranges for the December scan from the Vesuvius Challenge open data server. It uses two workers and retains the downloaded ranges. Once cached, the same location can be rendered offline into another folder.

```sh
export SCROLL_CACHE="$HOME/.cache/pherc0814-ct"
python pitch_patch.py 20250928235954 257 1793 ../new-patch --fetch
python pitch_patch.py 20250928235954 257 1793 ../repeat-patch --cache-only
```

`--cache-only` stops at a missing entry. A sparse chunk explicitly marked absent in the scan uses its declared zero fill. The tool rejects stacks with no signal anywhere in the central 17 detector planes. At a published origin, a new render must also reproduce the released aligned stack and decoded chunk hashes.

### Optional CPU detector

For a new render, install the [CPU environment](CONTINUOUS_METHODS.md#run-the-detector) and save the [pinned hybrid checkpoint](CROSS_MODEL.md#local-reproduction) outside the repository. Add both options to either render mode.

```sh
export INK_REFERENCE_CHECKPOINT=/absolute/path/to/step-075000.pth
python pitch_patch.py 20250928235954 257 1793 ../scored-patch --cache-only \
  --python "$PWD/.ink-env/bin/python" --checkpoint "$INK_REFERENCE_CHECKPOINT"
```

The model uses planes 2 through 18 inclusive, with one forward pass and no augmentation. The score is an uncalibrated sigmoid value. **Expect edge effects.** A patch has no external context, normalization depends on the crop and the outermost normals use one-sided differences. Shifting the patch can change overlapping scores. Avoid interpreting a bright mark as verified ink or stitching isolated predictions into a continuous reading.

## Interpret the files

All TIFFs use the same 128 rows and 128 columns. A multipage TIFF stores one grayscale image per page. Page numbers below start at zero.

| File | Contents |
|---|---|
| `stack.tif` | 21 uint8 depth planes in increasing signed offset order |
| `surface.tif` | A copy of plane 10, at +1.1995 µm from the interpolated surface |
| `xyz.tif` | Three float32 pages X, Y, Z at zero offset, in level-0 voxels of December volume `20261223201937` |
| `normal.tif` | Three float32 unit-vector pages X, Y, Z pointing toward increasing depth |
| `score.tif` | One float32 map for published exports and explicit CPU inference |
| `map.json` | Registration, depth offsets, grid identity, decoded chunk hashes, array axes and SHA-256 digests |
| `DATA.md` | Data attribution and terms to keep with the exported files |

For local pixel `(r, c)`, let `g = origin_rc + (r, c)` elementwise. Bilinearly interpolate the transferred control grid at `(g + 0.5) × aligned_step`. The step is 0.05 at pyramid level 0 on six grids and 0.20 at level 2 on segment `20260226000000` (46527). The latter uses the same 128-pixel output size. The level is chosen for a nominal target of 9.596 µm. Actual lateral spacing varies with geometry. The sidecar gives separate row and column pitch estimates from the grid-wide median positive edge lengths.

For comparison with the original native Villa full raster, divide each resulting control coordinate by the corresponding `native_step_rc`. These fractional native coordinates use Villa's zero-origin convention. The [standalone pitch utility](PITCH_TOOL.md) can propose a separate metadata scale for a grid. This patch export always uses the registered fine-layer coordinates and leaves source files intact.

Let `P` be the interpolated XYZ point and `N` the normalized cross product of the row tangent with the column tangent. Plane `k` samples the December CT at

```text
P + N × ((4k + 14.5 − 54) × 2.399 / 9.362)     k = 0 … 20
```

The offsets match the centers of four-layer groups starting at fine layer 13. Sampling uses float64 geometry and trilinear CT interpolation, followed by float32 conversion and nearest-integer rounding with ties to even. XYZ and normal TIFFs are float32 lookups. For bitwise replay use the original grid and UV origin. `ZYX` in the stack describes depth, local row and local column. In the chunk ledger, `zyx` means scan chunk coordinates.

Run `python -m unittest -v test_pitch_patch` to check all 21 exports, registration, cache handling and rejection cases offline. The [data terms](DATA.md) apply to the scan-derived files.
