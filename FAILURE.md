# Two PHerc1447 matches followed the boundary of a blank region

**Treat grid `20250502180708` as unverified in the affected region.** Two automatic matches lay 52.30 and 48.19 voxels from the selected affine prediction. Both passed the original correlation threshold even after every positive voxel was replaced with one. On the small region where all three crops had signal, the original intensity texture agreed much better with the affine position. The evidence strongly favors a match to a mask edge. It provides little support for a jump to another papyrus layer.

Keep these two observations in the [original validation](VALIDATION.md#a-failure-worth-inspecting). This is a retrospective diagnosis of its four accepted sites on one grid. The other 36 sites failed the original check. We did not search for replacement centres, fit a new transform or change the published scores.

![Source, search peak and predicted CT slices for the four accepted sites](results/failure/comparison.png)

## What the search saw

The original test used the central 40³ voxels of a 64³ source block to search a 192 × 64 × 64 target window. It filtered both volumes by subtracting Gaussian smoothings at widths 0.75 and 4 voxels. An interior maximum of normalized cross-correlation (NCC) of at least 0.60 passed. The reported distance compares the refined match with the transformed **block centre**, which can differ from the actual mesh vertex.

We replayed that search on the archived inputs, checked the SHA-256 digests of all eight decoded windows, then froze the resulting integer peak for each site. To test how much the mask alone could explain, we converted the full source and target windows to binary arrays using `value > 0`, repeated the filtering and scored the **same location**. This preserves the surrounding edges seen by the Gaussian filters while discarding intensity texture. Exact zero is a proxy for blank support in these masked CT volumes. An isolated zero need not be a masked voxel.

| Site | UV row, column | Distance (voxels) | Nonzero source voxels / 64,000 | Original filtered NCC | Binary filtered NCC |
|---|---|---:|---:|---:|---:|
| 14 | 41, 133 | 52.30 | 1,920 (3.0%) | 0.635 | 0.639 |
| 35 | 37, 119 | 48.19 | 1,600 (2.5%) | 0.697 | 0.748 |
| 1 | 35, 131 | 0.57 | 64,000 | 0.951 | Undefined |
| 4 | 24, 95 | 0.66 | 63,997 | 0.776 | Undefined |

Sites 1 and 4 provide a comparison from the same grid. The binary target crop was constant after filtering at those locations, so it had no measurable correlation. At sites 14 and 35 the few nonzero source voxels occupy a stepped corner of the cube. The two distant target peaks have nearly the same pattern of zeros.

## Is there a matching texture underneath?

For each site we compared three 40³ crops on identical local indices. The two destination crops are centred at the original integer search peak and at the nearest available integer-window position to the affine prediction. We calculated **unfiltered** NCC first with every voxel, then only at positions nonzero in all three crops. Using the same positions for both alternatives avoids giving either a different sample of source texture.

| Site | Peak NCC including zeros | Shared voxels | Peak NCC on shared voxels | Affine NCC on shared voxels |
|---|---:|---:|---:|---:|
| 14 | 0.834 | 1,760 | 0.010 | 0.743 |
| 35 | 0.885 | 1,360 | −0.010 | 0.529 |
| 1 | 0.931 | 64,000 | 0.931 | 0.901 |
| 4 | 0.792 | 63,997 | 0.792 | 0.792 |

As a sensitivity check we eroded the shared mask by one voxel using its six face neighbours, treating the crop boundary as outside. Site 14 retained 722 voxels, with NCC 0.082 at the search peak and 0.744 at the affine prediction. Site 35 retained 494, with NCC 0.011 and 0.506 respectively. These small, spatially correlated subsets cannot certify a correct layer or provide a precise displacement.

The [original direct texture test](VALIDATION.md#how-to-read-the-evidence) sampled a different region, a 19³ interpolated cube centred on each **vertex**. At site 14, just 608 of 6,859 source samples were nonzero. At site 35 all were zero, so the vertex comparison was undefined. Neither site supports a claim that the central sheet is accurately registered. Inspect surrounding CT if available. The [coverage filter](COVERAGE.md#known-failure-and-retrospective-coverage) excludes all 40 sampled sites on this grid and retains only 137 of its 11,037 mapped vertices. Do not infer that those remaining vertices have been validated.

## Reproduce the diagnosis

Use the [project environment](USAGE.md#install) and run from the project directory. The default uses the included [intensity crops and packed occupancy arrays](results/failure/crops.npz), the original [plan](results/validation/PHerc1447-plan.json), [CT records](results/validation/PHerc1447-ct.json) and the selected map. It checks [the measurements](results/failure/measurements.json) offline. The compressed evidence contains the three 40³ crops per site and the complete binary windows used by the filters. Replaying the original intensity search requires the full windows.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_failure_case
python failure_case.py
python failure_case.py --out ../failure-copy
```

Use a new directory for `--out`. Without that option the program only checks the report. To re-run the full original search from cached CT, or explicitly allow a public fetch of missing blocks, choose the appropriate command.

```sh
# Cache only. A missing object fails immediately.
SCROLL_CACHE=../work/expand-cache python failure_case.py --from-cache

# Public access. Only four source blocks and four three-block target windows,
# plus the volume metadata and shard indices needed to decode them.
python failure_case.py --fetch-public
```

The two reconstructions are `20250521151220` and `20261223155235`, both from PHerc1447 at 8.64 µm. [Source paths](results/expansion/sources.json) are pinned. In the plate, slices use X index 20 of each cube with Z down and Y right. Positive intensities share a fixed grayscale mapping clipped at 180. Zero voxels are dark blue. Original CT and these derived research artifacts use [Vesuvius Challenge data](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md) for attribution.
