# Compare and edit a real CT patch offline

Each download contains **two small VC3D projects with the same December CT crop**. Open them separately to compare how the same surface falls on the papyrus. The axial project moves the surface along Z. The profile project applies a smooth, fitted XYZ correction to an affine placement. Both store editable 7 × 7 control grids. No scan download or Python installation is needed to look around.

| Download | Historical segment | Center in parent (row, column) | CT crop (Z, Y, X) |
|---|---|---|---|
| [PHerc0343](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343-offline.zip) | 20261007213123 | (53, 149) | 226 × 187 × 150 |
| [PHerc0343P](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343P-offline.zip) | 20250902170441 | (85, 75) | 202 × 140 × 168 |

## Find the same point in both projects

1. Extract one ZIP into a new writable folder. Keep the original ZIP. You can check the files on Linux by running `sha256sum --check --quiet SHA256SUMS` before opening VC3D.
2. In [VC3D](https://github.com/ScrollPrize/villa/releases), choose **File → Open Project**. Start in the sample's `axial` folder and open the `.vcproj`. Keep the volume, store and other files together.
3. Focus the main view. Press `]` to select the surface, or select its row in **Volume Package**. Press **Ctrl+0** to fit. Inspect the CT at the center and toward the edges in the orthogonal views. Repeat with the project in `profile`.
4. Compare the center **control** at local row 3, column 3. The indices start at zero. Both methods use the same CT origin and volume ID within a sample. To convert local voxel coordinates to full December XYZ, add `origin_xyz` from that project's `field.json`. Each voxel spans 8.64 µm. The editable grid has at least 16 voxels of CT on each side.

These examples were chosen from the **fitting regions** to illustrate the two possible outcomes. On the surrounding 9 × 9 neighborhoods, correlation with historical surface texture was higher for profile on PHerc0343 (0.982 vs 0.947) and higher for axial on PHerc0343P (0.960 vs 0.947). See the [surface comparison](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/LOCAL_VIEW.md) for the sampling and selection details. These are descriptive measurements. Neither a favorable correlation nor a successful edit establishes sheet identity or improves a reading by itself.

## Replay a saved brush stroke

Work from the extracted ZIP root. The helper needs Python with NumPy, tifffile and imagecodecs. We tested CPython 3.14 on Linux. Installing packages can require network access. All checks and returns run locally. For PHerc0343, try the profile project.

```sh
python -m pip install -r requirements.txt
python field_return.py PHerc0343/profile --verify
python field_return.py PHerc0343/profile PHerc0343/profile/example-edit.tifxyz example-result --include-rim
```

For the fragment ZIP, try its axial project.

```sh
python field_return.py PHerc0343P/axial --verify
python field_return.py PHerc0343P/axial PHerc0343P/axial/example-edit.tifxyz example-result --include-rim
```

Choose a new output folder each time. `--verify` checks the CT and original local and parent grids against `field.json`. It does not check saved edits. The return command reads the untrimmed export, verifies its placement, then writes a new full-size **clipped December grid** and `return.json`. Look for 49 changed controls and a maximum local movement of about 0.20 voxel (1.73 µm). The output retains holes and the original spacing. Review the per-control addresses and rounding errors before using it.

The project stores start unedited. All four `example-edit.tifxyz` folders across the two kits capture deliberate test strokes in disposable copies. A stock Linux VC3D `54e1f07-2026-12-25` session using software rendering opened the projects, activated the surfaces and pushed along the normal at the center. After saving and reopening, each untrimmed XYZ export agreed exactly with the corresponding closed store. The center moved most, but all 49 controls moved. These are software checks. The strokes are not expert corrections.

**Why retain a border?** The first 9 × 9 trials moved all 81 controls. Each clipped parent lacked a complete ring outside that patch, so the helper rejected all four returns even with `--include-rim`. Both editions here keep the same CT and center and expose only the inner 7 × 7. The surrounding 9 × 9 in the parent provides the complete neighboring faces needed to check motion along the rim.

## Return your own changes

Edit a writable copy. Keep the original surface name, scale, orientation, grid dimensions and volume. Save and close VC3D cleanly. Leave all database sidecars in place. The working store may contain your author name and machine details. Check the metadata before sharing.

```sh
python field_return.py PHerc0343/profile PHerc0343/profile/surfaces.vcobj my-result
```

Use the matching sample and method in both paths. You may substitute an untrimmed XYZ-only TIFXYZ export of the same object for `surfaces.vcobj`. An unchanged store should give zero edits. When a stroke reaches the edge the default return stops. Inspect the edge first, then append `--include-rim` if the motion was intentional. This checks adjoining parent faces too. The helper rejects motion over four voxels, new holes, changed identity, out-of-bounds controls and local face reversals. It cannot rule out distant intersections. The output carries geometry only. Retain your original project for annotations and history, and recheck any masks or scores at moved positions.

## Verify or rebuild in a full repository checkout

With the repository dependencies installed, run `python demo_region.py --verify` and `python -m unittest test_demo_region`. These checks need no VC3D installation. They compare the published ZIPs against the [release ledger](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/results/region/offline.json), the two clipped parent grids, every local coordinate, both decoded CT copies, their Zarr chunks and all four saved strokes.

For independent CT comparison, use the populated `slice-ct/cache-large` directory from the [slice replay](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/LOCAL_VIEW.md#how-to-reconstruct-the-views). To open the volumes with Villa's native reader, supply `field_store` built using the [project build instructions](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.22.0/PROJECT_BUILD.md#build-the-cpu-tools). Set `tools` to that build directory.

```sh
python demo_region.py --verify --cache slice-ct/cache-large --binary "$tools/field_store"
python demo_region.py --build ../new-demo --cache slice-ct/cache-large --binary "$tools/field_store"
```

Rebuilding uses the two original local transfer kits, the cached level-zero December boxes and the recorded exports pinned in the published offline kits. It does not simulate a brush stroke. New native databases may have different identifiers and timestamps. Compare decoded CT and XYZ, as ZIP and database hashes may change. The builder never downloads data.

## Sources and credit

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the scans and historical segmentations. The PHerc0343 [mesh](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/segments/20261007213123-concat_w047-w048_R5B2_z9500-11000/mesh/20261007213123-on-20250521140437-8.64um.tifxyz/meta.json) was transferred to [scan 20261223155043](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20261223155043-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json). The PHerc0343P [mesh](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250902170441--4_b2/mesh/20250902170441-on-20250521134555-8.64um.tifxyz/meta.json) was transferred to [scan 20261223151716](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json).

Retain these credits and the [collection attribution](DATA.md). CT crops, clipped and translated surfaces and edited examples are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) derivatives. Original code and documentation are [MIT licensed](LICENSE). OpenAI Codex agents performed the transfers, desktop tests and verification. No independent human review is implied.
