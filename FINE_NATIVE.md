# Check the fine brush with Villa

The supplied PHerc0343P brush moved all 25 controls of a 5 × 5 field. With the **same 2.215 µm CT**, Villa returned identical images for the original TIFXYZ and the original surface store. The saved stroke changed **84,006 of 486,720** output bytes. Every change was exactly one gray level. This small signal checks that the renderer followed the saved geometry. It cannot show whether a layer is correct or whether there is ink.

## Replay the bundled example offline

Use an [installed checkout](USAGE.md#install) and the [verified Linux x86-64 VC3D AppImage](FIELD_DESKTOP.md#prepare-the-machine-once). It contains the stock renderer. No compilation, display or GPU is needed. This route uses `unsquashfs` and Bubblewrap on an unprivileged Linux account with user namespaces, merged `/usr` and roughly 1 GiB of free executable temporary storage. The [fine field ZIP](results/fine_field/PHerc0343P-fine.zip) includes the CT crop, surfaces and stroke. No full-volume download is required.

Set `image` to the local AppImage file. Choose fresh directories and run this check **before** opening the project.

```sh
python -m zipfile -e results/fine_field/PHerc0343P-fine.zip kit
image="$HOME/Downloads/VC3D-54e1f07-2026-12-25-linux-x86_64.AppImage"
python fine_native.py kit/PHerc0343P --appimage "$image" --output slices --verify
```

If you have a trusted [installed renderer](BRIDGE_CLI.md#renderer-provenance) supporting stores, replace `--appimage "$image"` with `--renderer vc_render_tifxyz`. The AppImage option verifies a private snapshot against the pinned digest, extracts it once and runs the bundled command with networking isolated. The installed option runs the executable you supply directly.

[The checker](fine_native.py) copies 162 named files, checks the SHA-256 manifest before loading them, and renders only the copies. It refuses a changed kit or store sidecars. If the project has been opened, use a new extraction and leave the original store and sidecars alone.

Open `slices/base.tif` and `slices/stroke.tif` as five-page grayscale stacks. The middle page follows the surface. In `slices/stroke-minus-base.tif`, use a signed display range of −1 to +1. The count on that middle page was 18,229 of 97,344 pixels. Across all pages, 36,703 increased and 47,303 decreased.

`--verify` requires the [reference result](results/fine_field/native.json), including hashes over decoded pixels in page, row, column order. Intensity images are uint8 and differences are little-endian int16. Omit `--verify` to inspect another build’s results. The ordinary check still requires both original renderings to agree exactly and the stroke to change at least one pixel. Builds can differ in rounding. The official AppImage and a separate CPU build matched exactly on this kit. The latter used the [unmodified renderer at Villa revision 54e1f07](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp) with the [focused build and dependencies](BRIDGE_CLI.md#renderer-provenance).

## Render directly

With an installed executable and a disposable copy, this command writes five separate planes, `00.tif` through `04.tif`. The store reader can create an ownership sidecar.

```sh
field=kit/PHerc0343P
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
vc_render_tifxyz --volume "$field/ct.zarr" --group-idx 0 --scale 1 --cache-gb 1 \
  --segmentation "$field/example-edit.tifxyz" \
  --strict-scale --surface-interpolation linear --crop-x 0 --crop-y 0 \
  --crop-width 312 --crop-height 312 --num-slices 5 --slice-step 11.702031602708805 \
  --voxel-size 2.215 --voxel-unit micrometer --pyramid 0 --tif-output saved-planes
```

For the original, change the segmentation path to `"$field/local.tifxyz"` and choose a new output path. For the store, replace the entire `--segmentation` line with the following two lines, again using a fresh output path.

```sh
  --store "$field/surfaces.vcobj" --volume-uuid ct-PHerc0343P-20260304131111-x7830-y4176-z9835-4c9c28438826 \
  --surface 2c77ae72-8770-530c-818a-fec8df4846e1 \
```

We also used [field_desktop.py](FIELD_DESKTOP.md) with the official Linux AppImage to regenerate a clean project from this field. Rendering its new store matched all 486,720 original bytes. Use the direct store command with `field` set to the regenerated folder. The checker above expects the exact distributed database and project, which have different file hashes from a newly built pair.

### Where the pixels land

The crop starts at XYZ (7830, 4176, 9835) on scan `20260304131111`. The 5 × 5 controls start at row 83, column 73 of segment `20250902170441`. The native 390 × 390 canvas includes an extra control interval. Taking indices 0 through 311 in both axes stays inside the four complete intervals.

The live geometry stores scale 0.012818287037037036 in each direction. Villa uses its nearest float32 value `s` in the renderer. For either axis, the local grid address is `(index + phase) × s`, where `phase = float32(2.5 / s) − 389 / 2 = 0.5338592529296875`. The [canvas](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L470-L480) and [surface center](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/core/src/QuadSurface.cpp#L102-L117) both contribute. The five offsets are −51.84, −25.92, 0, +25.92 and +51.84 µm along the interpolated unit normal. The column tangent crosses the row tangent. No flips or rotations were applied. Linear mode uses bilinear positions and interpolated vertex normals. The small field uses one-sided edge tangents. A larger surface can therefore sample other positions at the same nominal depth.

## Importing the full returned surfaces

The [December transfer](FINE_RETURN.md) produces six grids for the two saved strokes. To try the other direction on the bundled brush, use a different output folder for each placement.

```sh
for mode in axial profile; do
  python fine_back.py kit/PHerc0343P kit/PHerc0343P/example-edit.tifxyz \
    --cache kit/geometry --placement "$mode" --include-rim --output "returned-$mode"
done
```

These are **full-scan coordinates**. Import each TIFXYZ into a writable project with the matching level-zero volume. Use `20250521134555` for historical, `20261223151716` for December or `20260304131111` for fine. The small cropped project has a different origin and volume ID. Under **Stores → Import from Folder**, use the individual TIFXYZ and keep one stored unit per source voxel. Preserve the canonical object UUID and its separate human-readable name. The older descriptive IDs from the two-field handoff worked as direct TIFXYZ inputs, but VC3D’s [import job](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/VC3D/agent_bridge/SPEC.md#L427-L473) rejected all four legacy PHerc0343P grids without a UUID namespace. A completed job can still report zero imports. Check the imported count and the problems list.

For a separate integration check we used the [pinned Linux desktop](FIELD_DESKTOP.md) under an isolated virtual display. We tested all 12 returned grids in disposable projects using local, full-coordinate Zarr subsets. Each imported object was bound and writable. We exported every grid untrimmed, closed and reopened its project, then exported it again. Every XYZ triple, missing marker, bounding box, name, UUID, binding and live scale survived. The ingestion summary narrows the scale to float32.

For those grids we compared the input, store and both export renderings at five depths over a central 6 × 6 cell footprint. All four routes matched at each of 4,956,480 sampled bytes. The tested 8.64 µm crops started at raster row 1640, column 1440, with side 120 and depth step 3 voxels. The full fine crops started at row 6397, column 5617, with side 468 and the fine step above. All contributing trilinear stencils fit cached CT. This larger check needs data beyond the small ZIP and covers only this region. It does not test the rest of a volume or select a registration method.

CT and geometry by Vesuvius Challenge contributors under [CC BY-NC 4.0](DATA.md). Original checker code is [MIT licensed](LICENSE). OpenAI Codex agents ran the demonstrations and comparisons. No independent human assessment is claimed.
