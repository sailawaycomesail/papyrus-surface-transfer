# How far does a shift move across the surface?

On PHerc0343P segment `20250904233748`, the axial and profile placements move corresponding centers **18.744963 and 18.745613 µm apart** at two locations. Yet the median gap along the axial surface normals is **10.776 µm at one site and 0.471 µm at the other**. The lower row shows how a large change at a fixed grid address can come mostly from sliding along a surface.

![Two matched shifts on PHerc0343P. In the top row, following the axial normal leaves a strong CT difference. In the bottom row, it nearly vanishes.](results/paired/normals/same-shift.png)

Read each row from left to right. One native XY slice near the midpoint shows both surface traces. The axial surface image is followed by two signed differences, profile minus axial. The first holds row and column fixed. The second follows a perpendicular line from the axial surface to the profile surface. Gray levels use 32–160 and differences saturate at ±32. Each XY slice spans 55 × 55 voxels at 8.64 µm. The surface panels cover the central 2 × 2 grid cells at a different scale.

**Keep the fixed address when checking where an annotation lands.** Resampling can hide a consequential slide. Nearby points naturally share CT signal. Neither comparison establishes the correct placement, sheet identity or ink visibility.

## All five matched pairs

“High” and “low” refer to the [geometric bounds](PAIRED_GAP.md) used for selection. Shift is the center-to-center distance in µm. Gap is median absolute travel along the local normal in µm. The last two columns show mean absolute CT difference in raw gray levels. A slash separates axial-reference and profile-reference results. The equal-address difference is symmetric.

| Segment | Group | Row, col | Shift | Gap | Equal address | Normal line |
|---|---|---:|---:|---:|---:|---:|
| 20250904233748 | high | 37, 16 | 18.745 | 10.78 / 10.99 | 25.76 | **26.14 / 27.01** |
| 20250904233748 | low | 42, 34 | 18.746 | 0.47 / 0.46 | 19.57 | 1.15 / 1.11 |
| 20250902170447 | high | 112, 46 | 16.333 | 12.55 / 12.73 | 18.66 | 16.09 / 16.13 |
| 20250902170447 | low | 106, 79 | 16.335 | 0.37 / 0.37 | 12.05 | 0.74 / 0.77 |
| 20250902171202 | high | 108, 36 | 16.449 | 12.36 / 12.36 | 19.71 | 18.47 / 18.53 |
| 20250902171202 | low | 102, 67 | 16.453 | 0.44 / 0.44 | 11.25 | 2.36 / 2.28 |
| 20250902171204 | high | 99, 39 | 16.074 | 11.91 / 11.38 | 20.19 | 18.81 / 18.93 |
| 20250902171204 | low | 38, 86 | 16.081 | 1.16 / 0.81 | 23.14 | 4.11 / 3.83 |
| 20250905172054 | high | 103, 26 | 15.190 | 11.82 / 11.81 | 19.92 | 18.46 / 18.58 |
| 20250905172054 | low | 38, 71 | 15.167 | 1.19 / 1.11 | 15.31 | 2.56 / 2.48 |

The first high-gap site got **less similar in both directions**. The other eight high-gap and all ten low-gap directional comparisons had smaller mean absolute differences. Directions share data, nearby fields can overlap and samples use interpolation. These are descriptive counts on familiar tissue. [All results](results/paired/normals/measurements.json) include Pearson correlations, support counts and per-segment candidate counts.

## Selection and checks

This post hoc exercise used previous geometry and scans. The pairing rule was fixed before measuring these comparisons.

1. Start with eligible fields without planner cautions. At all 25 controls, require either a lower bound above 8.86 µm (high) or an upper bound below 2.215 µm with corresponding control distances above 8.86 µm (low). Require the box enclosing both 5 × 5 grids plus a three-voxel margin to fit in at most 64 previously recorded, nonempty December blocks. That retained 383 of 1,576 high and 525 of 1,562 low candidates.
2. Within each segment minimize the difference in center shift magnitude, requiring separation by at least six rows or six columns. Break ties in row-major order, high site first. Five segments supplied pairs. The other three lacked a complete high site. The illustration uses the closest match.
3. Sample 80 × 80 half-step centers on each bilinear reference patch. Interpolate and renormalize unit normals from centered differences. Solve for the opposite surface address and signed travel with up to eight Newton steps. Stay within half a cell per coordinate and ten voxels of travel, require residual below 10⁻⁸ voxel and use all eight trilinear CT neighbors. All 128,000 directional samples passed. The tests independently solve the line intersections on all 16 local cells and sum the eight CT corners. Each line had one hit within the tested patch and travel limits.

## Offline replay

Use the full checkout with [project dependencies](requirements.txt) and the [pinned DejaVu fonts](shift_figure.py) for the figure.

```sh
python paired_normals.py --verify
python -m unittest test_paired_normals
python paired_normals.py --output new-comparison
```

Verification recomputes selection, measurements and every RGB pixel. The last command requires a new directory. It also writes `pairs.npz` with a 6,400 × 18 array per segment, group and reference. Columns in order are local row and column, reference XYZ, hit XYZ, unit normal XYZ, signed travel in voxels, hit row and column, support flag and three gray levels (reference, equal address, normal hit).

[Crop receipts](results/paired/normals/sources.json) pin the [decoded crops](results/paired/normals/ct.npz), global XYZ origins and source ranges. The archive contains ten ZYX boxes, two XY slices and 19 shard indices. Five prior receipts identify 3,236 available 64³ blocks. To also compare each crop directly with the 77 original cached ranges, run `python paired_normals.py --verify --cache DIR`. This optional check uses the [local CT](local_ct.py) cache layout under `DIR`, with the receipt prefix followed by each range key. No command downloads data.

[December CT](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) and [source geometry](results/fieldmap/return_sources.json) by Vesuvius Challenge contributors under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md). OpenAI Codex agents selected, cropped, resampled and compared the material and generated the figure. [Code under MIT](LICENSE).
