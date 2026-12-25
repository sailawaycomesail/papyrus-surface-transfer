# Depth sampling on transferred papyrus surfaces

[Open the examples](RAYS.md) · [Fixed protocol](results/rays/protocol.json) · [Location plan](results/rays/plan.json) · [Field measurements](results/rays/fields.json) · [March CT measurements](results/rays/fine.json)

## What was fixed

We used the [earlier 21 PHerc0814 fields](PITCH.md) and a dense March pilot to develop the method. The [local protocol commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/1c5db127aac234e9c4193fb53068b440a650a769) fixed the algorithm, data selection, outcomes and measurement code before assessing new ray fields or requesting their March CT. Its [127 file hashes](results/rays/freeze.json) are included. We published it alongside the results. This was an internal freeze without a public preregistration or external observer.

The [roster builder](ray_plan.py) considered all 94 transferred grids. It ordered candidate 128 × 128 December patches on a 32-pixel lattice by a fixed hash. It retained up to three per grid with disjoint closed control footprints, including the halo. Prior development footprints and the reserved fine field on the same grid were excluded. All required support cells had to pass the [earlier screen](INSPECTION.md). The grid geometry and support had already been examined. The ray outcomes were new.

We obtained 279 fields on 93 grids. **PHerc1447 / 20250502180708 had no eligible field.** The sample overrepresents well-supported areas, weights each qualifying grid equally and contains only three patches on PHerc0211. Disjoint indices on separate grids do not imply disjoint physical tissue. Pixels and patches are correlated. We report descriptive counts without treating millions of cells as independent observations.

## What counts as a reversal

Let `P` be a bilinear surface position and `N` a bilinearly interpolated field of vertex directions. The sampled volume is `P + d N`. We test the signed Jacobian with axes ordered row, column, depth. For a fixed corner the determinant is quadratic in `d`. We check both endpoints and every interior quadratic minimum. A **reversed cell** here means at least one corner attains a value at or below zero. Each cell counts once. The primary outcome includes every interior cell before any masking, even when the ray is later discarded. A positive result at all four corners cannot certify the interior.

To decide which cells to keep, the [guard](RAY_GUARD.md) bounds the determinant throughout each bilinear cell using all 16 corner-area and direction pairings, including an allowance for floating point error. It requires a positive surface margin, a depth bound over 10% of the surface bound and an absolute floor. Failed bounds include uncertain cases. Every vertex incident to any rejected cell is excluded, including the outside ring. The correction changes directions near failures using a tapered Gaussian average and caps movement at the most distant plane. It then retests the geometry against both the current and original surface margins.

All methods use identical zero-offset positions and 21 signed physical offsets from −94.7605 to +97.1595 µm. Original tangents use centered differences at ±1 pixel, wider tangents at ±4. Global smoothing uses a Gaussian with standard deviation 2 and radius 6 on the original unit directions, followed by normalization. The local guard uses the same smoothing as a proposal within nine pixels of affected vertices. Original here describes the one-pixel baseline in this study. It is not a claim about every native Villa rendering mode.

## December results

There were **4,499,991 internal cells and 4,571,136 rays per method**. Movement uses local level-zero voxel units at the farthest plane and includes masked positions. One voxel is 8.640 or 9.362 µm, depending on the scan.

| Direction | Reversed at recorded planes | Reversed over interval | Fields affected | Rejected cells | Masked rays | Newly masked | Restored | RMS movement | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 39,629 | 39,638 | 167 | 52,464 | 89,541 | 0 | 0 | 0 | 0 |
| Local guard | 4,372 | 4,372 | 37 | 5,716 | 8,938 | 34 | 80,637 | 0.114 | 1.000 |
| Global smoothing | 2,699 | 2,699 | 20 | 4,309 | 6,378 | 855 | 84,018 | 0.158 | 3.887 |
| Wider tangents | 1,028 | 1,029 | 9 | 2,172 | 2,792 | 1,332 | 88,081 | 0.207 | 4.857 |

The local guard reduced reversed cells from **0.881% to 0.097%** of those examined, an 89.0% relative reduction. The total fell on all 167 affected fields and stayed zero on the rest. It newly rejected 26 individual cells and masked 34 previously usable rays. Rejecting even one affected neighbor matters. The exterior ring alone excludes 45 guard rays that a crop-only check would miss. The [independent geometry replay](RAY_CHECK.md) recovered every mask and count in all four methods. No accepted cell had a nonpositive corner.

| Scroll | Fields | Original reversed | Guard reversed | Original masked | Guard masked | Newly masked |
|---|---:|---:|---:|---:|---:|---:|
| PHerc0009B | 54 | 6,105 | 144 | 14,550 | 427 | 0 |
| PHerc0139 | 114 | 23,477 | 3,543 | 50,852 | 7,173 | 32 |
| PHerc0211 | 3 | 326 | 0 | 764 | 0 | 0 |
| PHerc0814 | 57 | 6,741 | 134 | 16,311 | 295 | 0 |
| PHerc1447 | 51 | 2,989 | 551 | 7,064 | 1,043 | 2 |

These are local bounds for the specified interpolation. They cannot exclude overlap between distant patches, validate a source segmentation, guarantee CT signal or prove that a ray stays within a single sheet. Reducing a reversal count alone does not establish an improvement in text detection.

## Five engineering examples selected after measurement

For each scroll, the [example builder](ray_examples.py) took the field with the largest absolute reduction in reversed cells under the guard. We used these to test export, interpolation and practical tradeoffs. They cannot support population estimates.

The [image plate and its data](results/rays/sections.json) use three renderings per field and a 192 × 192 scanner XY slice centered on the rounded XYZ at row 64, column 64. Each green segment intersects one triangle of the split surface quad with the scanner's integer Z plane. The fixed NW–SE split is only for drawing. The local geometry test uses the full bilinear patch. CT windows are fixed to gray values 0–220.

In these examples **75,135 rays** passed all three masks. Averaged over 21 planes on that intersection, the mean absolute difference from the one-pixel baseline was 0.27–0.45 gray levels for the local guard and 0.64–0.87 for wider tangents. The 99th percentile at the two outermost depths was 8–12 and 13–17 gray levels, respectively. These changes measure departure from the original sampling rule. There is no truth image for these rays. The excluded and newly restored pixels do not enter those comparisons.

An independent SciPy interpolation over local CT boxes reproduced all 1,698,963 valid uint8 samples in the guarded exports. It shares the scan decoder and geometry. [Native Villa tests](RAY_VILLA.md) recovered all stored vertices and documented 393 additional exclusions when querying the grid through linear interpolation.

## Seven separate high-resolution regions

For each earlier PHerc0814 segment we reserved a new March field before selecting the December fields. We excluded previous layer addresses, the earlier same-grid footprints, [52 known pilot CT chunks](results/rays/history.json) and other reserved 3D chunk boxes. There are ten new level-zero layer objects. The six coarser fields each use a 64 × 64 layer crop. The ordinary-spacing control already uses 256 × 256. We rendered all seven at 256 × 256 on the 2.399 µm March acquisition. The 21 depths span ±23.99 µm. This is distinct from the December physical spacing.

The [original-center replay](RAY_ANCHOR.md) checks phase and sign by resampling the raw volume at the original layer positions. On the dense canvas we compare the guarded stack with bilinearly enlarged layers, or the unchanged control. We exclude two border pixels and compare the intersection of the three direction masks. The RMS columns use horizontal first differences over common adjacent pixels. An increase can reflect noise as well as extra texture.

| PHerc0814 segment | Original-center r | Dense vs supplied r | RMS supplied | RMS dense | Original masked | Guard directions changed |
|---|---:|---:|---:|---:|---:|---:|
| 20250928235954 | 0.99976 | 0.99526 | 4.06 | 5.23 | 0 | 0 |
| 20260225160055 | 0.99975 | 0.99388 | 4.04 | 5.35 | 0 | 0 |
| 20260226000000, control | 0.99985 | 0.99985 | 4.41 | 4.41 | 0 | 0 |
| 20260226110425 | 0.99696 | 0.99310 | 4.30 | 5.39 | 616 | 5,956 |
| 20260226113324 | 0.99979 | 0.99334 | 4.88 | 6.23 | 0 | 0 |
| 20260226121302 | 0.99821 | 0.98992 | 4.70 | 6.10 | 42 | 621 |
| 20260226123353 | 0.99844 | 0.98972 | 4.20 | 6.22 | 16 | 376 |

All 217 reversed cells occurred on **one field**, `20260226110425`. Across the seven fields the guard and wider tangents both cleared all 674 original exclusions. They moved 6,953 and 117,344 rays respectively. Four guarded stacks were byte-identical to their one-pixel baselines. The [image comparison](results/rays/comparison.png) uses the first two coarse IDs as specified before measurement. Neither required correction. They illustrate sampling density only. These checks share one acquisition and have no independent ink labels.

## Reproduce

[Install the pinned requirements](USAGE.md#install). From the repository root, the following verify the released arrays and figures, regenerate the geometry results and exercise both offline tools. No scan access is needed for these steps.

```sh
python -m unittest discover -p 'test_ray*.py'
python ray_fields.py
python ray_verify.py
python ray_study.py
python ray_figure.py --verify
python ray_sections.py --verify
python ray_atlas.py --verify
python ray_view.py --verify
```

Compare the printed independent geometry receipt to [verification.json](results/rays/verification.json). To regenerate from anonymous source data, use new directories and the same cache for each step.

```sh
export SCROLL_CACHE="$PWD/../scan-cache"
python ray_plan.py --fetch
python ray_study.py --replay ../march-raw --compare --fetch
python ray_examples.py ../five-exports --verify --fetch
python ray_sections.py --replay ../five-sections --verify --fetch
```

Repeat without `--fetch` and choose unused output paths for a cache-only replay. To check the native reader, follow [the Villa build and verification steps](RAY_VILLA.md). PNG regeneration uses DejaVu Sans and DejaVu Sans Bold. Byte comparisons can depend on the pinned Python packages, platform, compression and font builds.

The December [volume headers](results/rays/volumes.json), [March inputs](results/pitch/sources.json), ZIP manifest and per-field receipts record source versions and derived hashes. Rendered CT, masks, coordinates, figures and embedded study arrays retain [Vesuvius Challenge attribution and CC BY-NC 4.0 terms](DATA.md). The code is [MIT licensed](LICENSE). OpenAI Codex agents conducted the research and checks. There was no independent human adjudication.
