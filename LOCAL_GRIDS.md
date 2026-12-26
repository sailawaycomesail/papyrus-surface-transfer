# Compare near-surface placements on PHerc0343 and PHerc0343P

Use the kit for your scan. **For a first inspection, start with a clipped surface.** Each download has a ready-made VC3D project, the corresponding TIFXYZ folders, support masks and an offline coordinate lookup. The two samples are separate physical acquisitions. Keep their grids and volumes together.

| Sample | Local transfer kit | December volume | Historical meshes | Surfaces in project |
|---|---|---|---:|---:|
| PHerc0343 | [Download scroll grids](results/region/PHerc0343-local.zip) | 20261223155043 | 1 | 6 |
| PHerc0343P | [Download fragment grids](results/region/PHerc0343P-local.zip) | 20261223151716 | 8 | 48 |

The projects point to the public December scans. **Viewing CT requires streaming or a suitable cache.** For two small, fully offline CT comparisons, use the [offline demonstrations](LOCAL_DEMO.md). See the [kit guide](LOCAL_KIT.md) for the desktop steps, scan links and credits. Use a new writable folder for each download. Verify `SHA256SUMS` before opening the project.

## Find a complete neighborhood

For example, run these commands in the extracted PHerc0343 kit with NumPy and tifffile installed.

```bash
python region_point.py --verify
python region_point.py --list
python region_point.py 20261007213123 66 169
python region_point.py 20261007213123 53 149
```

The first address, at the middle of the grid, is outside the training hull. The nearest complete clipped 9 × 9 neighborhood centers at **row 53, column 149**. The helper returns the three predicted positions and pairwise distances there. It uses the unmodified TIFFs. Editing the object store does not change this lookup.

The filenames read `SEGMENT-METHOD-VERSION-on-VOLUME.tifxyz`. Every grid keeps its historical row and column dimensions. Each stored position is already transformed into the destination’s level-zero XYZ voxel frame. The metadata retains the original control step of 0.05 in each UV direction. Do not apply the transformation a second time.

| Method | Meaning |
|---|---|
| `axial` | Median reliable training Z displacement, approximately −21.9271 voxels on PHerc0343 and −7.5041 on PHerc0343P. X and Y stay fixed. |
| `affine` | Joint three-dimensional linear map and translation fitted separately for each acquisition. |
| `profile` | Experimental Gaussian kernel ridge correction to a local affine fit. Its horizontal length scale is four times the vertical one. See [the implementation](shift_profile.py). |

Keep the placement choice separate from the support choice. A smaller disagreement does not establish accuracy. All three methods use the same address masks. These transfers cover the listed surface material only, especially the narrow historical Z range on PHerc0343. They cannot establish scan-wide accuracy, a sheet assignment or a reading.

## What clipping removes

For each original valid XYZ, test containment in the three-dimensional convex hull of the retained training centers in **source coordinates**. The maximum signed distance to any outward hull plane must be at most 10⁻⁸ voxel. On the fragment, look up the historical 128³ object by flooring the original ZYX position divided by 128. An unlisted object is a known fill. Listed objects with unexpected sizes would stop generation. No valid source control hits one of those objects. The historical scroll has no equivalent v2 inventory check. Neither sample has an exhaustive destination-signal check.

The support TIFF retains the original classification. Code 0 means an original hole, 1 outside the hull and 2 inside. Add 4 for a known unlisted historical fragment object. Of 1,395 such fragment controls, 1,188 are already outside the hull and 207 are inside. The separate clipped mask keeps the union of all 2 × 2 squares whose four controls have status 2. A status-2 control in no such square becomes a hole, including points on thin spurs. This keeps every eligible complete quad, preserves the coordinates at its corners and adds no edges across holes.

| Per placement, counting each segment address once | PHerc0343 | PHerc0343P |
|---|---:|---:|
| Original holes | 18,197 | 49,170 |
| Full valid controls | 26,890 | 111,650 |
| Outside training hull | 14,036 | 26,896 |
| Inside with known historical fill | 0 | 207 |
| Status 2 | 12,854 | 84,547 |
| Removed for having no complete eligible quad | 60 | 67 |
| **Clipped controls** | **12,794** | **84,480** |
| Complete clipped quads | 11,689 | 81,617 |
| Complete clipped 9 × 9 centers | 5,757 | 63,406 |

The centers overlap and several segment grids can cover the same physical material. Counts of stored positions repeat across placements. The native projects make the full and clipped versions available side by side. VC3D does not display the independent masks as confidence colors.

Each `masks/SEGMENT/` directory contains three single-channel uint8 TIFFs. `support.tif` holds the codes above. `clipped.tif` is 1 for retained controls. `topology.tif` is a bit mask. Evaluate a flag with `(value & bit) != 0`.

| Bit | Meaning |
|---:|---|
| 1 | Retained in the clipped grid |
| 2 | Status 2, removed for having no complete eligible quad |
| 4 / 8 | Full / clipped boundary vertex, touching fewer than four complete quads |
| 16 / 32 | Upper left of a complete full / clipped quad |
| 64 / 128 | Center of a complete full / clipped 9 × 9 control block |

The [index](results/region/index.json) contains the legend, per-segment counts, source hashes, review addresses and kit checksums. The example center minimizes squared distance to the array center among all eligible 9 × 9 centers, with ties broken by row then column. Each kit’s `manifest.json` also records all grid names, bounds, matrices or model parameters, edge changes and triangle checks. The native kit files preserve original holes as `(-1, -1, -1)`. Position hashes cover all XYZ triples in row-major little-endian float32 order.

## Replay without downloading CT

From the checkout root with [the Python dependencies](requirements.txt) installed, the following commands verify both published archives, test clipping and coordinates, and create a fresh geometry-only directory.

```bash
python region_kit.py --verify
python -m unittest test_region_grids test_region_kit
python region_grids.py PHerc0343 ../scroll-geometry
```

Use a new output path. The last command creates `input/`, `masks/` and `manifest.json`. It needs no native compiler, scan cache or GPU. The verifier rebuilds the grids from [the original mesh pins](results/local/source.json), [frozen training records](results/local/training.json), [scan descriptors](results/local/scans.json) and [fragment inventory](results/local/inventory.json). It checks the exact archived files and reconstructs every point tile from the closed SQLite store. Exact file replay targets the pinned environment. Different numerical libraries or TIFF writers may give different bytes.

For native checks build `remote_store` as in [the project build instructions](PROJECT_BUILD.md). Set `tools` to its absolute directory, then run the following from the checkout root.

```bash
python region_kit.py --verify --binary "$tools/remote_store"
python region_kit.py --build ../new-local-kits --binary "$tools/remote_store"
```

Creation uses the native comparison mode. Before linking, the original catalog ID resolves every surface and the URL-based ID resolves none. The stored identity transform connects these two names of the **same** level-zero volume. After linking, both return identical XYZ, scales and validity, and a third unrelated ID fails for every grid. The native checker reopened disposable extracted copies with remote resolution deferred. No live download or GUI launch was part of this check. Rebuilding creates fresh database identifiers and timestamps, so new archive and store hashes can differ.

The binding receipts identify the central 64³ cubes of two previously measured December training windows at zero-based indices 0 for PHerc0343 and 1 for PHerc0343P. To verify the recorded cube hashes, full window hashes and nonzero counts from an existing training cache add `--witness-cache PATH` to either kit command. This optional check reads only cached training bytes.

The Vesuvius Challenge and contributors supplied the source data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain the [acquisition-specific credits](LOCAL_KIT.md#evidence-and-credits) with the [collection credits](DATA.md). The transfers, derived masks and project geometries are CC BY-NC 4.0 derivatives. Original software and text are [MIT licensed](LICENSE). OpenAI Codex agents produced and tested these materials.
