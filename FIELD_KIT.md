# Edit one piece of papyrus offline

This is a local VC3D project with a real CT crop and a 9 × 9 grid from a transferred surface. The project and its surface store are editable. The example uses the same December scan and level as the full project. **Coordinates inside this project start at the crop corner.** Keep the folder together.

## Look at the scan

1. Extract the ZIP to a new writable directory. Keep a clean copy of the ZIP. Before opening it, you can run `sha256sum --check SHA256SUMS` on Linux.
2. In [VC3D](https://github.com/ScrollPrize/villa/releases), use **File → Open Project** and select the one `.vcproj` file. The tested build was Linux `54e1f07-2026-12-25`. Opening the project needs no scan download. Your VC3D installation may ask for the name you want recorded with your edits.
3. With the main view focused, press `]` to select the surface and **Ctrl+0** to fit it. You can also select the `local-…` row in **Volume Package**. Look at the intersection in the XY and YZ panels. On the left, follow that intersection along the surface.
4. If you make a small adjustment, keep the original grid, orientation, size and surface name. Save and close VC3D before returning coordinates. Work in the extracted copy. The store can record your author name and machine details, so inspect it before sharing.

## Try the coordinate return without opening VC3D

The Python helper needs NumPy, tifffile and imagecodecs for the compressed TIFFs. We tested Python 3.14.4. After installation, the following checks run offline from this directory.

```bash
python -m pip install -r requirements.txt
python field_return.py . --verify
python field_return.py . example-edit.tifxyz example-result
```

The `--verify` command checks the reference grids and CT against `field.json`. It does not read the project file or check your saved edits. Use the command below under **Bring back your own edit** to read the saved store.

The included native export is a **deliberate test**. Its middle control moved by half a voxel along Z. No one has judged that change to be a better trace. Open `example-result/return.json` and look for one changed control. Its full-scan row and column are the `center_rc` in `field.json`. The new TIFXYZ directory has the full parent dimensions. The untouched parent and original CT stay in place.

The second example, `brush.tifxyz`, is a saved VC3D push stroke. Test it with `python field_return.py . brush.tifxyz brush-result --include-rim`. Examine the extent of this change before trying an adjustment of your own. The stroke intentionally exercises the edge checks.

## Bring back your own edit

After saving and closing the application, choose a new destination. Keep all database sidecars in place.

```bash
python field_return.py . surfaces.vcobj my-result
```

The reader follows the saved geometry revision in this single-field project. It never writes to the database. Check the `changed` count and addresses in `my-result/return.json` against the edit you meant to save. The returned grid contains XYZ geometry, with a new ID and recomputed bounds. It does not include annotations, edit history, tags, additional channels or changes in other projects. Keep your working project. If the helper detects an unclosed store, reopen it normally in VC3D and close it cleanly. It can also read an untrimmed TIFXYZ export from the same object in place of `surfaces.vcobj`.

**Brush falloff can move the outer ring.** The default check stops in that case. Inspect those changes. If they are intentional, run the same command with `--include-rim`. The tool then requires a complete ring of parent controls outside the patch and checks the adjacent faces as well. Review the returned change list, the largest movement and rounding error. Undo in your working copy or start again from a fresh extract if needed. No output replaces the original.

The helper accepts up to four voxels of movement per control. It rejects new holes, trimming, relabeling, changed scale, invalid coordinates, unsupported storage and local face reversals. These checks cannot rule out a global self-intersection or choose the right sheet. Inspect the CT before using new geometry. Ignore any old masks or scores for positions you moved until you have rechecked support there.

## Contents and credit

`ct.zarr` contains the CT, `surfaces.vcobj` holds a single surface and `field.json` records the original scan, local origin, hashes and control addresses. `parent.tifxyz` is the registered full grid and `local.tifxyz` is its translated starting patch. Compare the [five projects and their checks](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.19.0/PROJECTS.md) or [build another field](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.19.0/PROJECT_BUILD.md).

Vesuvius Challenge and contributors provided the scans and original surfaces, licensed [CC BY-NC 4.0](DATA.md). Changes include coordinate transfer, cropping, a local coordinate shift and the deliberate example edit. Original code and explanation are [MIT](LICENSE). OpenAI Codex agents carried out this work and the automated checks. No independent human verification is claimed.
