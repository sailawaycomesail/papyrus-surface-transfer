# PHerc0009B · the independent fine surface in December CT

[Download the TIFXYZ grid](results/nine/grid.zip) · [Geometry receipt](results/nine/geometry.json) · [Input hashes](results/nine/sources.json) · [Transfer code](nine_grid.py)

The archive contains a full 1,268 × 1,026 control lattice for segment `20250919125754` on December reconstruction `20261223152530`. Its 1,132,176 valid points are level-zero XYZ in 8.64 µm voxels. All 168,792 holes retain the sentinel `(−1, −1, −1)`. The smooth December correction is included in these coordinates. The archive also contains checksums, a change notice and credits.

## Choose the right canvas

The original fine TIFXYZ comes from the 2.401 µm scan `20250820154339`. Each control interval spans 20 pixels in the 25,360 × 20,520 full fine raster. Its level-2 raster groups four pixels along each image axis, giving a **6,340 × 5,130** canvas, nominally 9.604 µm per pixel. Every original control position is retained in the December grid. Metadata scale `[0.2, 0.2]` assigns five output pixels per control interval.

Treat pixel coordinates as zero-based row and column indices. For each index `i`, the comparison evaluates **`(i + 0.5) / 5`** in the stored control lattice. Villa's default full raster starts at `i / 5`. To reproduce the comparison, supply the centered origin explicitly. The half-pixel difference is a sampling convention. It is independent of the registration.

A geometric scale sets the UV address, while physical spacing depends on local stretching. Villa's upper-median adjacent control lengths multiplied by 0.2 and the December voxel pitch give 9.61485 µm along rows and 9.61110 µm along columns. Mask incomplete interpolation cells. A nominal canvas extent does not guarantee that every pixel is usable.

## Which direction does the calibration run?

The 352 × 285 historical mesh on scan `20250521125136` and the publisher's fine-scan `-t2` mesh share a lattice. The independent fine surface in this download has a different UV layout. Replacing it with the smaller `-t2` mesh would change the pixel addresses.

1. Check the 14 public mesh and calibration objects against [their SHA-256 pins](results/nine/sources.json). The published revision 2 **forward** calibration maps the historical 8.64 µm moving scan to the 2.401 µm fixed scan. It reproduces all 87,961 stored `-t2` vertices after float32 rounding and the entire hole mask.
2. Apply the separately fitted **inverse** residual and inverse affine to each valid independent fine point. The calibration already includes scaling. Store the historical result as float32. Applying this inverse to the check mesh gives a median discrepancy of 0.000319 and maximum 0.002172 historical voxel relative to the original coarse grid. These figures measure numerical consistency of the published mapping.
3. Apply either the axial or the [smooth correction](refine.py) from the historical scan to December using the training points in [the registration](results/PHerc0009B.json). The axial model fits a constant X,Y shift and a linear Z map. The smooth model uses a thin-plate spline with an affine tail. Each step rejects nonfinite or out-of-volume destination coordinates, including points rounding out of range at float32 precision.

Across 1,129,823 complete corresponding cells, the row tangent crossed with the column tangent at the cell center retained a positive dot product in both transfers. The smallest unit-normal cosine was 0.998811 from fine to historical and 0.999997 from historical to December. This tests orientation at those centers only. It cannot establish alignment to fibers, support at every depth, or the absence of sheet overlaps.

**Source extent matters.** A valid control vertex describes geometry. With the [listed scan dimensions](results/nine/volumes.json), 9,251 non-hole fine vertices have Z at or beyond the fine volume's 29,112-slice extent. The published `-t2` also has 786 such vertices. The transfer retains those source coordinates wherever the historical and December destinations are in bounds. Check the scan boundaries and every intended trilinear neighbor when querying raw voxels. The 78 planned fields and their interpolation halos lie within the listed fine extent. Treat a blank or unsupported source region separately from a geometric hole.

## Rebuild and verify

Use the repository's Python dependencies. The first command allows retrieval of the missing pinned geometry into `SCROLL_CACHE`. Subsequent checks run offline. No CT, rendered layers, class rasters or model weights are needed to build the grid.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python nine_grid.py --fetch
python nine_grid.py
python nine_grid.py --out rebuilt-nine
python -m unittest -v test_nine_grid
```

With `PITCH_VILLA_BINARY` set to the [compiled CPU bridge](PITCH_VILLA.md#replay-and-use-locally), the same commands also check native interpretation. The [receipt](results/nine/geometry.json) uses [Villa commit 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader). Native reads matched every stored XYZ word, validity flag, scale, UUID and both raster dimensions. Five 49 × 49 windows at each of the two phases and one lower-right boundary window tested 26,411 queries. The expected 2,401 gaps agreed. The largest 3D difference on valid addresses was below 0.001031 voxel. The native check exercises file and interpolation behavior.

Python callers can use `nine_grid.grids(fetch=False)`. It returns four float32 XYZ arrays keyed by `fine`, `previous`, `axial` and `smooth`. Each uses the same 1,268 × 1,026 UV lattice. The first contains the unchanged published independent surface.

## A small offline example

[Download the guarded field at row 5632, column 2304](results/nine/example.zip) (678 KiB). This field was chosen after measuring geometric exclusions. The native tangent rule retained 16,130 rays. The local guard retained all 16,384, restoring 254. Use the complete set of fields for comparisons. This example illustrates recovery of geometric support and makes no claim about image interpretation.

The ZIP contains the complete export described below, plus `manifest.json` with SHA-256 hashes under `files`. Rebuild or verify offline, using a new name for the output.

```sh
python nine_export.py --verify-example
python nine_export.py --example rebuilt-example.zip
```

Both commands verify the pinned archive hash and every member. With the optional [Villa bridge](PITCH_VILLA.md#replay-and-use-locally), they also check native readback of every stored point and every integer and half-cell query. All 16,384 vertices and 16,129 cell centers in the example were available. The largest discrepancy at a cell center was below 0.000635 voxel. Computing all 21 sample locations from the float32 exports differed from float64 geometry by at most 0.000424 voxel. These are geometry checks. The offline export reuses the published CT array.

## Export a complete field offline

The [field exporter](nine_export.py) reconstructs local geometry from [historical control patches](results/nine/controls.npz) and the pinned registration. No raw-volume cache, external account or detector is required for the distributed fields. Run these commands in Bash from the repository root. Use a new output directory with an existing parent.

```sh
python nine_export.py --list
python nine_export.py 5632 2304 field-guard --method guard
```

All 78 compressed field archives and their CT and validity array hashes were verified offline. Rebuilding the local controls reproduced all seven geometric masks at each origin, covering 546 method and field combinations.

The coordinates are the top-left row and column on the 6,340 × 5,130 pooled canvas. Each export contains one 128 × 128 field. The [study receipt](results/nine/study.json) identifies the compressed source file and array hashes. Before selecting the requested stack, the exporter checks both array hashes and reconstructs the geometric masks at the original global UV phase, using a 14-pixel halo. The seven choices below provide masks from the same geometry tests. The nine-view archive also contains the published source layers and an unmasked diagnostic, which lack this combination of a checked ray grid and source volume.

| Method | Surface controls | CT reconstruction | Direction |
| --- | --- | --- | --- |
| `previous` | Historical | Historical | One-pixel tangent |
| `unchanged` | Historical | December | One-pixel tangent |
| `axial` | Axial correction | December | One-pixel tangent |
| `native` | Smooth correction | December | One-pixel tangent |
| `wide` | Smooth correction | December | Four-pixel tangent |
| `smooth` | Smooth correction | December | Globally smoothed directions |
| `guard` | Smooth correction | December | [Local ray guard](RAY_GUARD.md) |

For another fully supported origin, [nine_render.py](nine_render.py) can inspect geometry or sample raw CT. With the geometry cache prepared, use `python nine_render.py ROW COLUMN --check` to see the planned scan box. Use `python nine_render.py ROW COLUMN NEW_FOLDER --cache-only` to render from cached data or `--fetch` to permit retrieval of missing public inputs. The method choices are the same.

### Reading the output

* `stack.tif` is a 21-plane uint8 image in depth, row, column order. `plane10.tif` is zero-based page 10.
* `xyz.tif` and `normal.tif` each store three float32 pages ordered X, Y, Z. The dense local TIFXYZ grid uses scale 1 and stores the same **zero-offset** positions. The original phase is already included.
* Reconstruct a position with `XYZ + depth_voxels[k] × normal`. Use the signed directions in the export. **Plane 10 is +1.2005 µm from the surface.** Plane spacing is 9.604 µm. The offsets use the centers of consecutive four-layer groups beginning at layer 13 of the 109-layer source. The historical and December views sample at those centers.
* `valid.tif` marks usable pixels. `quad_ok.tif` gives the 127 × 127 interior cell mask. Every retained vertex needs four passing incident cells, including the exterior ring. Excluded pixels have XYZ equal to (−1, −1, −1), with zero directions and intensities. A zero CT value alone cannot identify an invalid pixel. Villa’s linear interpolator can [drop additional positions near holes](RAY_VILLA.md).
* `map.json` records the geometry method, volume, global origin, raster phase, signed offsets, hashes of all TIFF arrays, full-precision geometry hashes and decoded source chunk hashes. The chunk list covers the closed rectangular scan box, including unused corners. Keep the masks, metadata, directions and `DATA.md` together with the images.

To regenerate the compact historical control patches from the cached original geometry, use `python nine_export.py --controls NEW.npz`. The command checks the locally reconstructed axial and smooth controls against the full transferred grids before saving. Run `python -m unittest -v test_nine_export` for offline tests of both the direct export interface and all seven published methods.

Original scan and surface data are from the [Vesuvius Challenge](https://scrollprize.org/data) and its contributors. Preserve the [attribution and CC BY-NC 4.0 terms](DATA.md) with derived data. The geometry and readback checks do not establish the presence of writing.
