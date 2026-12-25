# Reuse 75 papyrus surfaces on three December CT reconstructions

> This page documents the initial three-pair experiment. See the [current downloads](USAGE.md), [subsequent validation](VALIDATION.md) and [native reader checks](DEMO.md#native-villa-compatibility).

A surface traced in one reconstruction of a scan can land tens of voxels away if the same coordinates are used in a different reconstruction. This project supplies [six forward and inverse transforms](results/transforms/) and transfers 75 existing TIFXYZ grids onto the 23 December 2026 reconstructions of PHerc0139, PHerc0814 and PHerc0009B. The transferred grids preserve the original UV layout so users can sample the new CT at corresponding surface locations.

**On 60 held-out CT patches, median distance to automatically matched CT landmarks fell from 18.17 voxels with unchanged coordinates to 0.70 with the affine transforms.** A simpler fitted axial rescaling reached 0.95. A separate check at real mesh vertices found improved CT texture agreement at all 20 measurable sites. Seven more sites had constant intensities in one or both scans.

![Original and December reconstructions at matched grid vertices](results/mesh-comparison.png)

## Use the transfers

Choose the row matching both volume IDs. The first link in each row opens the complete registration record, including the original and measured positions. Use the old-to-new transform for geometry on the original reconstruction. The reverse files contain the exact affine inverses, up to floating-point precision.

| Registration | Source volume | December volume | Matrix files | Transferred grids |
|---|---|---|---|---|
| [PHerc0139](results/PHerc0139.json) | 20250728140407 | 20261223220525 | [Forward](results/transforms/PHerc0139-20250728140407-to-20261223220525.json) · [Reverse](results/transforms/PHerc0139-20261223220525-to-20250728140407.json) | [38 grids](results/mesh-PHerc0139.json) |
| [PHerc0814](results/PHerc0814.json) | 20250804134230 | 20261223201937 | [Forward](results/transforms/PHerc0814-20250804134230-to-20261223201937.json) · [Reverse](results/transforms/PHerc0814-20261223201937-to-20250804134230.json) | [19 grids](results/mesh-PHerc0814.json) |
| [PHerc0009B](results/PHerc0009B.json) | 20250521125136 | 20261223152530 | [Forward](results/transforms/PHerc0009B-20250521125136-to-20261223152530.json) · [Reverse](results/transforms/PHerc0009B-20261223152530-to-20250521125136.json) | [18 grids](results/mesh-PHerc0009B.json) |

The XYZ matrices act on level-0 voxel coordinates. Each file's `fixed_volume` is the destination. A NumPy array storing voxels usually has axis order ZYX, so reverse the coordinate order before array indexing. The following maps one source point and requires only NumPy and the JSON file.

```python
from pathlib import Path
import json
import numpy as np

path = Path("results/transforms/PHerc0139-20250728140407-to-20261223220525.json")
M = np.array(json.loads(path.read_text())["transformation_matrix"])
p_new = M @ np.array([3050.24975586, 3068.47412109, 5413.07373047, 1.0])
print(p_new.round(3))  # [3050.434 3070.660 5425.721]
```

For the full grids, run `python mesh.py` in the environment below. It downloads the pinned source geometry, verifies hashes, applies the registered matrices and writes `results/meshes/<sample>/<segment>-on-<volume>.tifxyz/`. The [mesh guide](README_mesh.md) describes how to limit the job to one scroll, interpret masks and inspect the comparison probes. Users who already have the transferred grids can read them directly without rerunning the pipeline.

To avoid extrapolation, use the [optional vertex masks](README_mesh.md#optional-masks-for-selecting-vertices) and `screen.py`. The default keeps 6.19 million vertices inside the training region with nonzero coarse CT bins in both reconstructions. This filter runs offline on the included data.

## How accurate is the transfer?

The reference position for each held-out patch is the best local three-dimensional correlation match, estimated without the fitted mapping. All errors below are Euclidean distances in native voxel units. Each scroll contributes four patches per height at five heights omitted from the fit. The first four error columns report medians. The last two describe the affine error distribution. The contact sheets show every test location, including the largest errors.

| All test images | Identity | Translation | Axial scale + translation | Affine | Affine p95 | Affine max |
|---|---:|---:|---:|---:|---:|---:|
| [PHerc0139](results/holdout-PHerc0139.png) | 27.325 | 9.533 | 0.956 | 0.728 | 1.608 | 1.746 |
| [PHerc0814](results/holdout-PHerc0814.png) | 24.410 | 8.840 | 0.778 | 0.362 | 0.788 | 0.877 |
| [PHerc0009B](results/holdout-PHerc0009B.png) | 12.904 | 4.440 | 1.027 | 0.941 | 1.350 | 1.474 |
| [Pooled, 60 points](results/baselines.json) | 18.165 | 8.568 | 0.949 | 0.704 | 1.475 | 1.746 |

All fitted baselines use training points alone. Translation uses the coordinate-wise median displacement. The four-parameter axial model fits a constant X and Y shift and a linear relationship between old and new Z. It accounts for much of the discrepancy. The full affine model lowered error against that baseline on 44 of 60 points, against translation on 57 and against identity on all 60. These comparisons measure local geometric agreement. They do not establish ink detection accuracy.

The [optional smooth correction](REFINEMENT.md) was tested on 216 additional locations. It improves the median on PHerc0139 and PHerc0814, and worsens it on PHerc0009B. The original exports remain affine for compatibility. The [selected archives](USAGE.md) apply the model chosen on each scan.

## What happens on actual mesh geometry?

The [surface comparison](results/mesh-surfaces.json) samples three 6 × 6 groups of quads, one per scroll, from files written to disk and read back. Texture correlation on the mapped grids rose from 0.112 to 0.681, from 0.055 to 0.936 and from 0.110 to 0.934, respectively. These examples use the first predetermined mesh probe per sample. The mesh guide reports the wider probe set, including the seven undefined comparisons.

![CT texture sampled on original and transferred TIFXYZ surfaces](results/mesh-surfaces.png)

The transfer retained 7,006,347 of 7,006,401 source vertices. The other 54 were outside the source CT bounds on a single PHerc0009B mesh. The existing holes remain holes. For each grid, the linked reports also give the number of retained vertices outside the training height range and outside the 3-D convex hull of the fitted landmarks. These are indicators of extrapolation risk.

| Sample | Training Z range | Outside Z range | Outside training hull |
|---|---:|---:|---:|
| PHerc0139 | 2,207.5–19,679.5 | 3.79% | 6.21% |
| PHerc0814 | 1,759.5–18,399.5 | 3.88% | 5.04% |
| PHerc0009B | 2,335.5–7,711.5 | 11.04% | 38.91% |

**Check local alignment before annotating**, particularly on PHerc0009B. The tested sites favor bright material and some spatial regions are poorly sampled. A strong correlation can lock onto a nearby repeated layer. Masked areas can have no signal. The project's automatic landmark measurements and image comparisons have not received independent human review or the Vesuvius team's production sign-off.

## Reproduce the experiment

Run the following in the project directory on a CPU machine. The tested environment was Linux x86-64 with CPython 3.14.4. The scripts read anonymous public HTTP objects and need no GPU, AWS account or credentials. Allow around 2 GB of free space for downloaded blocks, grids and the local environment. Reproduction writes files in `results/`. Keep a separate copy if you need to preserve a prior run.

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# Offline checks using the included results
python -m unittest discover -v
python baselines.py

# Recompute all 252 correspondences and check the decoded CT data
python register.py
python verify_inputs.py
python export.py
python holdouts.py

# Transfer geometry and reproduce both sets of mesh comparisons
python mesh.py
python probes.py
python surface_check.py
python support.py
```

For one fit use `python register.py PHerc0814`. The default CT cache is `../work/scroll-cache`, configurable with `SCROLL_CACHE`. Mesh downloads are cached in `../work/mesh-cache`. [DATA.md](DATA.md) lists the exact inputs and hash coverage. On a second run against the same cached CT data, the three report files, six transforms and three contact sheets reproduced byte for byte. Floating-point details may vary on a different platform.

The six exports were validated against the [Villa transform schema at commit 54e1f07](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores/transform_schema.json). To repeat this optional check with a local copy of that schema, install `jsonschema==4.26.0` in the same environment and run `python export.py --schema /path/to/transform_schema.json`.

## Method

1. Read the level-5 previews and identify the longest contiguous source interval in which more than 4% of voxels exceed an intensity of 60. Trim the ends. At each of 21 evenly spaced heights, pick four bright source blocks spread across the XY plane. Reserve all blocks at heights 3, 7, 11, 15 and 19 for testing, numbering from one.
2. Estimate a coarse axial offset by comparing low-resolution training planes to candidate destination planes. Use the median offset rounded to the nearest whole 64-voxel chunk. All three pairs center on the same chunk index after rounding. Read full-resolution 64³ source blocks and 192 × 64 × 64 destination windows with HTTP byte ranges. The reader in [ct.py](ct.py) is specific to these sharded uint8 Zarr v3 arrays.
3. Apply a difference of Gaussians with widths 0.75 and 4 voxels. Correlate a central 40³ template over every valid destination position with per-window normalization. Refine a local maximum with the gradient and Hessian of a quadratic peak. Reject boundary maxima and integer peak correlations below 0.60. One PHerc0009B training match failed. All 60 test matches passed.
4. Fit a 12-parameter affine by least squares on reliable training matches. Iteratively exclude training residuals above the larger of 1.5 voxels and three times the current training median. This retained all 191 reliable training matches. Score each held-out match without residual-based filtering. Write both the fitted transform and its exact inverse in Villa schema version 1.1.0. Only training landmarks appear in those exports.

## Credit and scope

[campbelltron1 reported axial stretch in ten other December reconstruction pairs](https://github.com/ScrollPrize/villa/issues/3139). The [prior release](https://github.com/campbelltron1/villa/tree/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223) lists those ten pairs. That observation motivated this work on three additional pairs. All coordinates here were measured independently on the public scans. This implementation adds transferred TIFXYZ geometry, surface readback checks and a separate smooth-fit comparison. The [Villa registration pipeline](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline) documents the upstream transform conventions and human review process.

OpenAI Codex agents performed the independent research, implementation, computation and automated checks. No human verification is claimed. The original code uses the [MIT license](LICENSE). Vesuvius Challenge CT scans, source geometry, extracted metadata and derived data are covered separately by [CC BY-NC 4.0 and the source attribution](DATA.md).
