# Reproduce the large surface and section comparisons

Open the [scroll](results/atlas/scroll.html) or [fragment](results/atlas/fragment.html) locally to compare the same surface addresses. Try **scroll row 104, column 323**. There the historical texture agrees more closely with the affine placement than with the profile, with correlations of 0.8005 and 0.6291. At **row 37, column 115** the ordering reverses, with 0.2266 and 0.8834. These are the two extreme paired changes at zero depth. Both pass the strict nonzero screen.

**These are descriptive maps of familiar tissue.** The two reconstructions of each sample share one acquisition. The regions overlap prior fitting and test locations and the cells are spatially dependent. A misplaced surface can still match nearby texture. A higher correlation cannot establish which sheet is correct or identify ink. For a separate evaluation with a fixed test roster see the [224-site study](SHIFT.md).

## What enters the comparison

The [native source controls](results/local/source.json) retain their original row and column addresses. We used the [clipped grids](results/region/index.json) with no refitting. We first chose the largest four-connected component of complete cells per sample. After seeing that result we expanded the scroll to include all 20 components, including the small desktop example. Its original 5,738 cells are already counted in the larger area. The fragment retains the largest component across its eight meshes.

| Sample and segment | Historical area | Complete cells | Variable in all five views at zero depth | Median cell r, affine → profile | Profile wins / losses | Strict wins / strict cells |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0343 · 20261007213123 | 336.69 mm² | 11,689 | 11,689 | 0.9370 → 0.9541 | 9,194 / 2,495 | 9,193 / 11,687 |
| PHerc0343P · 20250904233748 | 386.04 mm² | 12,893 | 12,850 | 0.9356 → 0.9481 | 9,998 / 2,852 | 9,963 / 12,783 |

Each cell spans four neighboring controls. Split it from northwest to southeast and sample 20 × 20 centers, with fractions `(i + 0.5) / 20` along each axis. The column tangent crossed with the row tangent gives the unit normal. Points on the diagonal use the triangle containing the southwest control. The renderer samples unsharpened level-zero CT by trilinear interpolation at −6, −3, 0, +3 and +6 voxels along each placement's own normal. It records float32 results. We sum both historical triangle areas with the 8.64 µm pitch. This geometric area can include overlapping sheets.

The five views in order are historical source, December at unchanged XYZ, Z shift, affine and profile. Within a cell and depth we calculate Pearson correlation against the source using all 400 unrounded values. **Variable** requires all five views to vary. At zero depth the historical fragment is constant in 37 cells. The union of failures across views excludes 43. **Strict nonzero** additionally excludes a whole cell if any of its 2,000 samples equals zero. Mask fill and real zero intensity can both cause this exclusion. A missing pinned input stops the replay.

The median paired differences in the variable sets are +0.00919 on the scroll and +0.00654 on the fragment. The table shows separate medians, which answer a different question. Wins and losses follow the exact float64 ordering, even at differences too small to interpret. The fragment at row 149, column 75 is a nominal loss of about 3 × 10⁻¹⁷ and displays as a tie at ordinary precision. [All depths and failure counts](results/atlas/scores.json) include the other comparisons and pooled correlations.

## Check the release without a CT cache

Run from a checkout with the [project requirements](requirements.txt).

```sh
python atlas_verify.py
python -m unittest test_atlas_render
python atlas_page.py --verify
```

The first command checks file digests, all cell addresses and masks, rankings, saved centers, section geometry and zero-depth raster values against the [replay receipt](results/atlas/proof.json). The third checks the separate browser pages. To regrade a paired result directly from [cells.npz](results/atlas/cells.npz), use NumPy only.

```python
import numpy as np

with np.load("results/atlas/cells.npz", allow_pickle=False) as table:
    for sample in ("PHerc0343", "PHerc0343P"):
        r = table[sample + "_r"][2]
        for key in ("variable", "strict_nonzero"):
            keep = table[sample + "_" + key][2]
            diff = r[4, keep] - r[3, keep]
            print(sample, key, len(diff), (diff > 0).sum(), (diff < 0).sum(),
                  np.median(diff), table[sample + "_rc"][keep][diff.argmin()])
```

The `_rc` array holds absolute zero-based upper-left control addresses. The `_r` and `_zero_count` arrays have axes depth, view, cell. NaN records undefined correlation. The two masks have axes depth, cell. The [browser index](results/atlas/index.json) uses offsets from `origin_rc`, float32 display correlations with −2 for unavailable values, and signed byte `outcome` for the original profile versus affine ordering. Apply the common mask before tallying. The stored XYZ centers are the midpoint of each diagonal, halfway between four raster samples. The PNGs use raw intensity rounded to the nearest integer, ties to even. A black pixel inside `valid.png` support can be genuine zero or a rounded positive value. Use `_zero_count` for the strict screen.

## Rebuild from pinned CT

The [input manifest](results/atlas/inputs.json) identifies 8,253 distinct S3 objects or ranges totaling 2,360,136,448 bytes across both surfaces and their sections. This is the referenced payload size. Existing cache entries can reduce traffic. Use a dedicated cache and a new output directory. Allow roughly 5 GB of free space including the cache, temporary data and optional full outputs. Only `--fetch` enables public requests. The examples use one CPU thread for reproducible floating-point reductions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python atlas_render.py --cache atlas-cache --fetch --verify
python atlas_render.py --cache atlas-cache --output rebuilt --all-depths --keep-arrays
python atlas_verify.py --folder rebuilt
```

Omit `--fetch` when reusing a populated cache. The renderer authenticates the scan and geometry inputs, checks each decoded surface cube and all ten float32 array digests, and verifies that the ledger covers exactly the observed object and range keys. The full replay also checks **1,229,100** samples by a second calculation using barycentric coordinates and eight individual voxel weights. Its largest absolute discrepancy was below 0.00000763 intensity unit. These checks use the pinned software stack. A different numeric library or file encoder may change exact hashes.

The default output includes all five depths of measurements and just the five zero-depth PNGs per sample. `--all-depths` saves all 50 intensity PNGs. Suffixes 0 through 4 follow the depth order above. `--keep-arrays` retains each placement's `.npy` file with axes cell, depth, row, column. The full scroll canvas is 2,140 × 6,720 pixels and the fragment is 3,160 × 2,280, height first.

## Paired XY sections

The 38 scroll and 24 fragment locations include one scroll demo, the largest paired gain and loss on each surface and the nearest retained cell to each populated 28 × 32 cell bin center. Duplicates keep their first title. Each pair shares a 148 × 148 XY window centered at pixel (74, 74) on the rounded historical midpoint. Historical Z uses the historical midpoint. All four December views use the rounded **profile** midpoint Z. This choice favors seeing the profile in frame. It does not affect surface scores.

An overlay is the intersection of complete triangles with that integer plane, including the NW–SE split. Each endpoint stores cropped fractional column, row, then local X, Y in voxel-center coordinates. The atlas rounds these four numbers to four decimal places. Some lines extend outside the visible XY box. The replay independently checked 2,716,096 native plane pixels and back-projected both endpoints of 5,817 segments, with a maximum residual below 0.00139 voxel per coordinate. A complete native read can contain zero fill.

For other supported cells, `atlas_sections.footprints(sample, rows)` accepts triples of global row, column and title. It returns required old and new 64³ cube indices in ZYX order without reading CT. `atlas_sections.stations(sample, rows, cache)` returns the paired records. A new location can require additional pinned inputs. Pass a verified mapping from relative key to `[byte_count, sha256]` as `pins=`. Existing pins cannot be replaced.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the scans and meshes. The resampled surfaces, native section crops, measurements, masks and projected geometry retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. Keep the [full data attribution](DATA.md). Original code uses the [MIT license](LICENSE). OpenAI Codex agents performed the automated analysis and checks. No human reading or source-provider endorsement is implied.
