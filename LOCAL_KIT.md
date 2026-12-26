# Inspect a local surface transfer in VC3D

Each ZIP covers one sample. Extract it into its own writable directory and keep a clean copy. **The scan is streamed.** This kit contains surface positions, masks and a native project. Viewing CT requires access to the Vesuvius Challenge scan or a suitable cache. The coordinate checks work offline.

## Start with a complete patch

1. Before opening the project, run `sha256sum --check --quiet SHA256SUMS` on Linux or `python region_point.py --verify` with the Python dependencies below.
2. In [VC3D](https://github.com/ScrollPrize/villa/releases), choose **File → Open Project**. Open the `.vcproj` in the extracted folder. Keep `surfaces.vcobj` beside it. The project links two identifiers for the same scan. Preserve the volume URL.
3. In **Volume Package**, choose an `affine-clipped` surface for an initial view. Focus the main view and press **Ctrl+0** to fit. Switch to the same segment’s `axial-clipped` or `profile-clipped` surface to compare. The selector `]` advances to the next surface. Allow time for initial CT reads.
4. Inspect the CT through depth before tracing. Start around a center below. The two samples come from different acquisitions. Keep their projects separate. A working store can record your name and machine details after edits. Review the metadata before sharing it.

| Kit | Segment | Example control (row, column) | December volume |
|---|---|---|---|
| PHerc0343 | 20261007213123 | (53, 149) | 20261223155043 |
| PHerc0343P | 20250511003658 | (85, 51) | 20261223151716 |

The addresses are **zero-based controls**. To locate one in the scan, read its XYZ coordinates using the command below. Each example is surrounded by a complete 9 × 9 block in the clipped grid. This is a geometry check. Signal strength, sheet identity and reading quality remain unverified.

## Look up a position offline

Run in the extracted folder with Python 3.10 or later, NumPy and tifffile. Run `python region_point.py --list` to find the example center for each segment.

For PHerc0343, try the example on segment `20261007213123`.

```bash
python region_point.py 20261007213123 53 149
```

For PHerc0343P, try the example on segment `20250511003658`.

```bash
python region_point.py 20250511003658 85 51
```

The report gives each placement in level-zero XYZ voxels, pairwise separations in µm, clipping and boundary status, and the nearest complete clipped 9 × 9 center by distance in row and column. A separation measures disagreement between predictions. Estimating registration error requires a separate reference. A hole returns null coordinates. These values come from the archived TIFFs under `input/`. The command does not read later edits in the object store.

## Choose a version

Each historical grid has three placements in the December scan. **Axial** shifts Z by the median reliable training displacement. **Affine** applies a fitted three-dimensional affine map. **Profile** is an experimental Gaussian kernel ridge correction to an affine fit, with a wider length scale across XY than along Z. All three use the same local training landmarks in this release. None has a guarantee of better placement at a given address.

- **Full** keeps every valid source control, including extrapolated positions. Use it to review uncertain edges.
- **Clipped** keeps only controls inside the fit hull, excludes known unlisted historical fragment objects, then removes controls that do not belong to a complete eligible quad. Coordinates at surviving addresses are identical to that method’s full grid. All versions keep the original dimensions, scale and holes.
- **Masks** live in `masks/SEGMENT/` as uint8 TIFFs. `clipped.tif` is 1 for kept controls and 0 elsewhere. In `support.tif`, 0 is a hole, 1 outside the hull, 2 inside. Add 4 if the control falls on an unlisted historical fragment object. `topology.tif` records the boundaries, complete cells, removed points and 9 × 9 centers. See `manifest.json` for the bit definitions. VC3D does not automatically color these support categories.

To use an individual TIFXYZ in your own workflow, take the entire folder under `input/` whose name ends in the correct target volume. The transform is already applied. Never shift the positions twice or apply the identity link to another reconstruction. Recheck dependent annotations. Avoid treating holes or absent data as negative observations.

## Evidence and credits

The native project and object store were checked with Villa revision [54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) under deferred volume resolution. Both IDs returned identical XYZ, scale and hole masks. An unrelated ID was rejected for every surface. See `native.json` for the counts. This offline check did not launch a desktop or fetch a live scan.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the original scans and surface meshes. The following links identify each scan by its level-zero header. Exact mesh paths and original file hashes appear under `segments` in `manifest.json`.

| Sample | Historical source | December target | Acquisition |
|---|---|---|---|
| PHerc0343 | [20250521140437](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | [20261223155043](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343/volumes/20261223155043-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 20250509220833 |
| PHerc0343P | [20250521134555](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray) | [20261223151716](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) | 20250510090703 |

These additional local registrations, clipped grids, masks and project files are derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain this notice and the collection-wide [data credits](DATA.md). Original software and text use the [MIT license](LICENSE). OpenAI Codex agents computed the transfers and performed the checks. No independent human approval is implied.
