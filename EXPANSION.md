# Registration on ten additional December reconstruction pairs

These ten same-acquisition pairs appear in the [2027 Grand Prize volume list](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/scrollprize.org/src/data/prizeEligibility.json). [campbelltron1’s release](https://github.com/campbelltron1/villa/tree/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223) already provided affine matrices for these scans. This experiment tests whether denser independent CT measurements and a smooth correction improve agreement on fresh locations. It includes an affine and a cross-validated selection for each scan in the [Villa transform format](results/expansion/transforms/).

**The median distance to automatic CT matches fell from 0.460 voxels with the published transforms to 0.344 with the selected transforms.** That is a 25.2% reduction in the pooled median. The 95th percentile fell from 1.244 to 1.075 and improved on each of the ten scans. The selected model had a lower median on 8 of 10 scans and 62 of 90 held-out heights. One of those improvements, PHerc0813, was under 0.001 voxel and is effectively a tie. The fit type was chosen without examining the test matches. The table includes all scans.

## Which transform should I use?

Open the linked fit for each scan to get its **original-to-December** transform at native XYZ resolution. The linked scan names lead to the individual reports with volume IDs, fit and test sites, rejected points, hashes and errors. The four method columns give median 3-D errors and the final columns compare 95th percentiles, all in destination voxels. The published matrices are inverted for this comparison.

| Scan | Used for fit | Held out | Axial | Published | Affine | Selected | Fit file | Published p95 | Selected p95 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| [PHerc0125](results/expansion/PHerc0125.json) | 112/114 | 54/54 | 0.579 | 0.414 | [0.593](results/expansion/transforms/PHerc0125-affine.json) | 0.303 | [smooth](results/expansion/transforms/PHerc0125-selected.json) | 0.981 | 0.654 |
| [PHerc0191](results/expansion/PHerc0191.json) | 109/114 | 54/54 | 0.597 | 0.439 | [0.594](results/expansion/transforms/PHerc0191-affine.json) | 0.239 | [smooth](results/expansion/transforms/PHerc0191-selected.json) | 1.860 | 1.498 |
| [PHerc0211](results/expansion/PHerc0211.json) | 105/114 | 54/54 | 0.639 | 0.500 | [0.513](results/expansion/transforms/PHerc0211-affine.json) | 0.345 | [smooth](results/expansion/transforms/PHerc0211-selected.json) | 1.729 | 0.761 |
| [PHerc0257](results/expansion/PHerc0257.json) | 114/114 | 54/54 | 0.387 | 0.369 | [0.459](results/expansion/transforms/PHerc0257-affine.json) | 0.239 | [smooth](results/expansion/transforms/PHerc0257-selected.json) | 0.838 | 0.632 |
| [PHerc0268](results/expansion/PHerc0268.json) | 114/114 | 54/54 | 0.883 | 0.916 | [0.838](results/expansion/transforms/PHerc0268-affine.json) | 0.838 | [affine](results/expansion/transforms/PHerc0268-selected.json) | 1.603 | 1.386 |
| [PHerc0358](results/expansion/PHerc0358.json) | 112/114 | 54/54 | 0.925 | 0.800 | [0.870](results/expansion/transforms/PHerc0358-affine.json) | 0.286 | [smooth](results/expansion/transforms/PHerc0358-selected.json) | 1.587 | 1.009 |
| [PHerc0813](results/expansion/PHerc0813.json) | 114/114 | 54/54 | 0.172 | 0.188 | [0.201](results/expansion/transforms/PHerc0813-affine.json) | 0.188 | [smooth](results/expansion/transforms/PHerc0813-selected.json) | 0.477 | 0.361 |
| [PHerc1203](results/expansion/PHerc1203.json) | 110/114 | 54/54 | 0.442 | 0.341 | [0.373](results/expansion/transforms/PHerc1203-affine.json) | 0.246 | [smooth](results/expansion/transforms/PHerc1203-selected.json) | 0.756 | 0.448 |
| [PHerc1218](results/expansion/PHerc1218.json) | 113/114 | 54/54 | 0.679 | 0.619 | [0.730](results/expansion/transforms/PHerc1218-affine.json) | 0.730 | [affine](results/expansion/transforms/PHerc1218-selected.json) | 1.450 | 1.127 |
| [PHerc1447](results/expansion/PHerc1447.json) | 113/114 | 54/54 | 0.667 | 0.608 | [0.656](results/expansion/transforms/PHerc1447-affine.json) | 0.656 | [affine](results/expansion/transforms/PHerc1447-selected.json) | 1.103 | 1.057 |
| [All ten](results/expansion/summary.json) | 1,116/1,140 | 540/540 | 0.570 | 0.460 | 0.542 | 0.344 | 7 smooth | 1.244 | 1.075 |

The selected fits outperformed the published matrices at 341 of 540 matched test points. **The published fit had the lower median on PHerc1218 and PHerc1447.** Compare both options locally on those scans. PHerc0813 also deserves care. Its medians were 0.18791 and 0.18772 voxels, and the simpler axial baseline did better on this measure. The pooled figures weight individual patches. Their dependence within a scan limits what these counts can say about unseen scans. With each scan weighted equally, the mean of the ten medians changed from 0.519 to 0.407 voxels.

The training sites span 78.1% to 85.4% of each source volume’s axial extent. Of the 540 test sites, 492 lay inside the convex hull of that scan’s retained training sites and 48 outside. The published and selected median errors were 0.446 and 0.341 voxels inside and 0.760 and 0.410 outside. All test heights were interior to the sampled range. Neither comparison assesses the untested ends of the scrolls.

## Read a transform

Start with valid XYZ points in the **original** volume. Preserve any invalid TIFXYZ entries separately. The example below applies the selected fit to a batch of valid XYZ coordinates, then maps them back using the stored inverse.

```python
from pathlib import Path
import json
import numpy as np
from expand_models import apply_transform

base = Path("results/expansion")
doc = json.loads((base / "transforms/PHerc0211-selected.json").read_text())
report = json.loads((base / "PHerc0211.json").read_text())
old_xyz = np.array([p["old_xyz"] for p in report["points"] if p["split"] == "test"])
new_xyz = apply_transform(doc, old_xyz)
back_xyz = apply_transform(doc, new_xyz, reverse=True)
print(np.linalg.norm(back_xyz - old_xyz, axis=1).max())
```

Each selected file contains the full affine matrix. A reader that ignores the optional `deformation` field will apply only the affine component. Use the code above or Villa’s `correction_from_json` for a smooth fit. Affine inversion is algebraic. A smooth inverse is a separate fit with the same regularization and exchanged landmark pairs. Across all selected smooth exports, the worst absolute component of a forward-after-reverse round trip was 0.00439 voxel on each file’s 9³ test grid extending 50% beyond its mapped landmark spans. This measures numerical consistency, distinct from alignment accuracy.

## Can the smooth map fold a surface?

The [numerical bounds](results/expansion/summary.json) give a conservative check on the continuous coordinate maps. Across all ten selected forward transforms, every pairwise distance stays between 0.949 and 1.053 times its original value in real arithmetic. This prevents two distinct input positions from mapping to the same output position. It does not ensure that a vertex was on the correct papyrus sheet in the source or that it lands on the correct sheet in the destination. Float32 storage, mesh interpolation and masking are separate operations.

The reason is that distance to a fixed point is 1-Lipschitz. For a spline correction normalized by radius `s`, take `L = (sum of Euclidean norms of the kernel weights + operator norm of the linear correction) / s`. The triangle inequality bounds the full map’s distance ratio below by the affine matrix’s smallest singular value minus `L` and above by its largest singular value plus `L`. Translation cancels. [The validator](expand_validate.py) computes both bounds for each direction, with zero correction for plain affines. Every lower bound is positive. The singular values and norms use double precision, without certified interval arithmetic.

## Direct texture comparison

The same 540 test sites also received a direct image comparison. It predicts destination coordinates for every point in four 48 × 48 planes at axial offsets ±21.5 and ±23.5 source voxels. These planes lie just outside the central 40³ matching template. We sample raw destination intensities by trilinear interpolation, with no local adjustment, and compute one normalized cross-correlation over all four planes. This check reuses test locations, and Gaussian filtering during landmark matching reaches neighboring voxels. It supplies a second metric on the same sites.

All 540 test locations permitted a comparison across all methods. Median correlation rose from 0.9381 for the published transform to 0.9439 for the selection. The selected transform had higher correlation on 338 locations. Nine scan medians improved. PHerc0813 declined slightly from 0.9566 to 0.9564. [Every texture score](results/expansion/texture/) is retained. The figure always uses the first test location per scan, with one common display range per row.

![First test area per scan with reference, unchanged December CT, published transform, affine and cross-validated selection](results/expansion/comparison.png)

## How the test was constructed

1. For each pair, verify the common acquisition ID and voxel pitch in the [input manifest](results/expansion/sources.json). The source preview gives the longest contiguous interval where more than 4% of level-5 voxels exceed 60. Trim its ends and sample 28 evenly spaced source heights.
2. Select six bright 64³ blocks at each height and omit any center within 320 voxels of a published source landmark. Use 19 training heights. At the other nine heights, starting with the second and repeating every third, draw six eligible blocks uniformly without replacement. The random seed is 261225 plus the numeric PHerc ID. Training and held-out search windows do not intersect. The published coordinates serve only as an exclusion list. They do not enter any fit.
3. On native CT, use the [same local correlation and quadratic refinement](register.py) as the three-scroll experiment. The search window is centered on the unchanged position and spans 192 × 64 × 64 voxels in ZYX order. Reject a boundary peak or a peak correlation below 0.60. Of 1,140 attempted training sites, 1,130 passed. Robust training-only affine trimming retained 1,116. The independent match checks retained 540 of 540 test sites. No test site was dropped on the basis of a fitted residual.
4. Compare a four-parameter axial baseline with constant XY translation, the published transform, our independently fitted affine, and a regularized 3-D thin-plate spline correction. For each regularization in 0.003, 0.03, 0.3 and 3.0, leave out one entire training height in turn and refit from scratch, including the robust trim. Compare the median plus one quarter of the 90th percentile of those out-of-fold errors. Choose the lowest-scoring smooth model only if its score improves by more than 5% over the affine. Refit on the allowed training heights and evaluate the untouched tests once for comparison.
5. The spline uses the Villa 3-D kernel −r and a degree-one polynomial on normalized XYZ. It predicts residual displacement after the affine. This convention differs from the exploratory SciPy warp on the [first three pairs](REFINEMENT.md). All exports were checked against [Villa’s own loader and deformation implementation](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/foundation/volume-registration/pipeline/volreg/cores). [The interoperability log](results/expansion/villa_check.json) compares both directions at every attempted site and independently refits the selected splines with Villa.

The measured positions are estimates from the CT texture. Repeated sheets, sparse coverage or masks can cause local errors. Upper-tail failures and weak matches remain in the reports. These checks do not establish sheet identity everywhere, the presence of ink or recovered text. There has been no human adjudication.

## Reproduce and inspect the evidence

Run from the repository root with the [main Python environment](USAGE.md#install). The seven expansion tests run offline from the archived files. A second run on the same machine recomputed all 1,680 matches from cached CT blocks and reproduced all ten reports, 20 exported files, texture results, comparison image and validation summaries byte for byte. Recomputing the measurements requires about 2 GB of local CT cache space and uses anonymous public data. Existing results in this directory will be overwritten by a full run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_expand_registration -v

# Full rerun with public CT and the pinned comparison files
python expand_measure.py --workers 4
python expand_models.py
python expand_texture.py
python expand_validate.py

# Optional check against an existing trusted Villa checkout
uv pip install jsonschema==4.26.0
python expand_validate.py --pipeline /path/to/villa/foundation/volume-registration/pipeline
```

The first three scripts accept an optional list of samples, such as `PHerc0211`. The [measurement snapshots](results/expansion/measurements/) let the fit run without downloading CT. The fit script verifies the pinned third-party JSON digests before using them. The acquisition script compares decoded preview and block digests against an existing archived report before replacing a measurement snapshot. The validator recomputes summary statistics over the full set. The optional interoperability run used the four upstream Python modules and JSON schema from Villa commit `54e1f07ad8097953035351f4b1db834ee1d59c99`.

## Attribution

[campbelltron1’s issue #3139](https://github.com/ScrollPrize/villa/issues/3139) motivated this independent benchmark. The [manifest](results/expansion/sources.json) links each original comparator file at commit `2c0d964e8919718f4cad0d76d32ce554c2900ac2` and records its SHA-256. The external matrices and code remain at their source. Our measured errors use our own site selection and the inverse of the released full fit, so they should be compared within this experiment, separately from the author's original test split.

All 20 CT reconstructions come from the [Vesuvius Challenge public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json) as read on 25 December 2026. See [DATA.md](DATA.md) for the full dataset citation, credit, changes and CC BY-NC 4.0 terms. Additional derived artifacts include CT patch coordinates, geometric fits and inverses, error summaries and contrast-adjusted CT views. OpenAI Codex agents performed this work and the automated checks.
