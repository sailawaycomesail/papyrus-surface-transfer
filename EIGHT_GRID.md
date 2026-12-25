# PHerc0841 · three fine surface grids on a second scan

[Download the TIFXYZ grids](results/eight/grids.zip) · [Inspect three CT examples](results/eight/examples.zip) · [Geometry checks](results/eight/geometry.json) · [Source hashes](results/eight/grid_sources.json)

Use these grids to look up the same surface addresses in the 9.366 µm donor volume `20250821151531`. Each folder in the archive corresponds to one segment of PHerc0841. Its scalar TIFFs store level-zero donor X, Y and Z in voxels. The three segments share one physical scroll.

| Segment | Control rows × columns | Level-2 canvas | Donor points | Holes | Outside fine CT |
|---|---:|---:|---:|---:|---:|
| `20260220213127` | 823 × 928 | 4115 × 4640 | 552,561 | 211,183 | 6,789 |
| `20260220214732` | 904 × 920 | 4520 × 4600 | 554,486 | 277,194 | 7,231 |
| `20260221022814` | 733 × 955 | 3665 × 4775 | 522,534 | 177,481 | 0 |

## Inspect a field without downloading a volume

Unzip [examples.zip](results/eight/examples.zip) and open a segment's `stack.tif` with its `valid.tif`. The examples use the first field in each segment's [study roster](results/eight/plan.json). Origins are zero-based (row, column) on the level-2 canvas.

| Segment | Origin | Guarded centers retained out of 16,384 |
|---|---:|---:|
| `20260220213127` | (384, 3328) | 16,295 |
| `20260220214732` | (640, 2048) | 16,384 |
| `20260221022814` | (256, 2432) | 16,324 |

From the project root with the [pinned dependencies](requirements.txt), the first command verifies the archive and reproduces its geometry and exports offline using the bundled CT stacks. The second checks a proposed footprint from the grids alone. Neither requires a populated CT cache.

```sh
python eight_patch.py --verify-examples
python eight_patch.py 20260220213127 384 3328 --check
```

To sample the donor CT directly, choose a new output folder under an existing directory. The [exporter](eight_patch.py) always uses the authenticated grid archive. Only `--fetch` permits retrieval of missing CT data. Use `--cache-only` for an offline render once the required donor chunks are in `SCROLL_CACHE`.

```sh
python eight_patch.py 20260220213127 384 3328 guarded-field --method guard --fetch
python eight_patch.py --examples-out regenerated.zip --fetch
```

The method choices are `native` for one-pixel tangents, `wide` for four-pixel tangents, `smooth` for Gaussian smoothing of directions, and `guard` for [local repair with a displacement cap](RAY_GUARD.md). Each applies its own geometric mask. All methods use the same centered surface positions. A field need not be tile-aligned. A missing control anywhere in its 14-pixel interpolation halo blocks export. The checker also reports how many controls are outside the fine scan. For such fields, donor inspection requires the additional flag `--allow-extrapolated`.

At these three origins all four geometric methods reproduced the study stacks and their ray masks exactly. The native reader retained every guarded vertex in the export. Its linear interpolation requires all four corners, so re-querying the grid at integer positions lost another 42, 0 and 22 positions respectively. Use the stored coordinates with the masks for direct pixel lookup. Across the three examples, reconstructing all 21 sample positions from the exported float32 vectors changed a location by at most 0.000599 donor voxel.

### Interpreting the files

- **`stack.tif`** has 21 uint8 CT pages, each 128 × 128. `plane10.tif` is zero-based page 10. Plane spacing is 9.612 µm. The offset of page `k` is `(4*k - 39.5) * 2.403` µm, matching the centers of four-layer groups from source layers 13–96. **Page 10 lies +1.2015 µm along the signed direction.**
- **`xyz.tif`** and **`normal.tif`** each contain three float32 pages in X, Y, Z order. The dense local TIFXYZ grid has unit scale and stores zero-offset positions with the phase already applied. Reconstruct the sample location as `XYZ + depth_voxels[k] * normal`. Use the saved directions to preserve any repairs.
- **`valid.tif`** marks retained rays with 1. Every retained center needs four passing incident cells, including the exterior ring. `quad_ok.tif` records only the 127 × 127 interior cells. An omitted ray has XYZ (−1, −1, −1), zero direction and zero CT. Zero CT is also possible on a valid ray. Villa's [linear interpolation](RAY_VILLA.md) requires four corners even for a query at a stored vertex.
- **`map.json`** records the global origin, signed depths, geometry and array hashes, and decoded chunk hashes for the closed CT box, including unused corners. Keep it with the TIFFs and credits. The optional native check validates the exported grid and sampling conventions. It cannot establish which physical sheet was sampled.

## Position and missing-data conventions

The original fine volume `20260319124803` has 2.403 µm voxels. The independent fine mesh spans 20 full-resolution pixels per control interval. Level 2 groups four pixels along each image axis. To keep its pixel addresses on the donor, use scale `[0.2,0.2]` and evaluate each global level-2 index `i` at **`(i + 0.5) / 5`** on the control lattice. Villa's default full raster starts at `i / 5`. Use the explicit centered origin for comparison.

This convention gives a nominal pitch of 9.612 µm. The native reader's median adjacent control lengths, multiplied by 0.2 and the donor voxel pitch, give local spacing estimates from 9.539 to 9.595 µm across the six segment axes. Neither the nominal pitch nor a positive direction check establishes local sheet identity.

**An off-volume control differs from a hole.** Exactly 665,858 triplets are (−1, −1, −1). Those holes are preserved. Another 14,020 source points have positive X and Y and negative Z. The pinned Villa reader excludes these points on the source scan. The raw TIFF values permit algebraic projection into the donor, where all are in bounds. These positions are extrapolations. Each `flags/<segment>-outside-fine.tif` marks them with 255 on the control lattice. To restrict comparison to the fine scan, exclude cells touching a flagged corner and check the full depth stencil against the source bounds.

## Rebuild and verify the transfer

[The calibration code](eight_grid.py) checks 48 source objects totaling about 30 MiB, comprising geometry, calibration and array headers. `grids(fetch=False)` returns donor arrays keyed by segment ID. `fine_grids(fetch=False)` returns separate source-safe arrays with off-volume points masked for sampling. The source-safe arrays cannot reproduce the whole transfer because they discard signed coordinates.

```sh
python eight_grid.py --fetch --verify
python eight_grid.py --out rebuilt-grids
python -m unittest -v test_eight_grid test_eight_patch
```

The first command can populate an empty geometry cache. The second rebuilds `grids.zip` and `geometry.json` from cached inputs into a new directory. For optional native verification, set `PITCH_VILLA_BINARY` to the [Villa bridge](PITCH_VILLA.md#replay-and-use-locally) before running the commands.

The [revision 2 fit](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json) maps the moving fine XYZ into the fixed donor with an affine and a thin-plate spline residual evaluated at the original coordinates. The affine includes the scale conversion. On a separate, smaller lattice the published inverse reproduces all 108,731 stored fine `-t2` vertices after float32 rounding, with identical hole patterns. That smaller mesh has different UV addresses.

For all 1,629,581 transferred points, the largest round-trip difference after storing donor XYZ as float32 was below 0.00993 fine voxel. All 1,624,076 complete cell centers retained the sign of the row-tangent cross column-tangent direction. The pinned native reader reproduced every donor coordinate and hole. Across 79,233 interpolation queries in 33 windows, the largest discrepancy on supported positions was below 0.00198 donor voxel. These checks measure numerical agreement and file compatibility. They do not independently measure physical registration accuracy.

## Optional offline audit of all 323 fields

Use the complete output directory from [eight_study.py](eight_study.py) and the same populated CT cache. If you have already rendered the study into `study-output`, run only the second command. Otherwise the first command creates that directory and permits downloads of missing study inputs. The [audit](eight_audit.py) itself reads local files only.

```sh
python eight_study.py study-output --fetch
python eight_audit.py study-output --verify
```

To use a different cache path for the audit, add `--cache /path/to/cache`. To record a fresh result, replace `--verify` with `--out new-audit.json`. The default mode reproduces the [shipped receipt](results/eight/audit.json). A partial render lacks the inputs required for this check.

The audit verifies the source and donor array headers, the three study ledgers, the field hashes and 4,562 unique decoded donor chunks. It checks cached VCD3D shard indices directly and uses the same Delta3D codec as the renderer. Reference pooling is recomputed with integer division and explicit ties-to-even rounding. All 111,132,672 pooled values matched, including 27,780,679 half ties.

An independent calculation uses exact tenths of a control interval for the surface addresses, [quadratic bounds](ray_check.py) and [alternative direction and taper calculations](ray_verify.py). It reproduced all 21,168,128 geometric validity bits. The audit also checks every masked fill and the full native stack against the raw stack gated by the native mask.

For donor intensities, the audit takes the Cartesian product of row and column indices `[0, 1, 16, 32, 63, 64, 95, 110, 126, 127]` in each field. It adds **every center where native and guarded validity differ**, including 91,367 restored and 2,665 lost across the complete field footprints. These coverage counts include centers outside the evaluation regions. The union contains 125,742 field locations.

At each location the audit evaluates all 21 depths for each available donor view. It interpolates along X, Y, then Z from eight neighbors, casts to float32 and rounds to uint8. All 11,073,615 checked donor values matched exactly. Reversing the page order changed 10,447,678 comparisons. This checks the recorded sign and ordering. The independent intensity check is sparse and shares the underlying grids and scans.

The two ZIPs include `manifest.json` with SHA-256 hashes in `sha256` for every other member. The complete archive hashes are as follows.

| Archive | SHA-256 |
|---|---|
| `grids.zip` | `c92d9332f63556fb0891ac642a9a3425b428c92cec5a13b67f0f4a3c88ef1417` |
| `examples.zip` | `a98fbbbe955e6840525153924afd0911609e711f5334913ee680f7cfb0a98641` |

The source scans, segmentations and registration are from the [Vesuvius Challenge](https://scrollprize.org/data) and its contributors. Preserve the included [attribution and CC BY-NC 4.0 terms](DATA.md) with derived research data.
