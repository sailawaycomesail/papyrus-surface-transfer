# When does a smooth warp improve the transfer?

> This page documents the initial three-pair experiment. See the [current downloads](USAGE.md), [subsequent validation](VALIDATION.md) and [native reader checks](DEMO.md#native-villa-compatibility).

Use the affine matrices for interoperability. On **PHerc0139 and PHerc0814** a smooth warp using the same training points roughly halves median landmark error in a second evaluation. **Keep the affine for PHerc0009B**. A more flexible fit made its median error worse. All grids in `results/meshes/` use the affine so that readers can reproduce the geometry exactly from the six matrix files.

## Independent check on 216 additional patches

Distances are in level-0 voxels between the predicted position and the peak of normalized cross-correlation in the second reconstruction. No field was trained on these 216 patches. All 216 passed the prespecified match checks. These are automatically located correspondences, so image-dependent matching error also enters the residual.

| Scroll | Unmoved median | Affine median | Smooth median | Affine p95 | Smooth p95 | Lower error with smooth |
|---|---:|---:|---:|---:|---:|---:|
| [PHerc0139](results/refinement-PHerc0139.json) | 27.384 | 0.648 | 0.314 | 1.725 | 0.959 | 67/72 |
| [PHerc0814](results/refinement-PHerc0814.json) | 24.667 | 0.320 | 0.172 | 0.640 | 0.348 | 58/72 |
| [PHerc0009B](results/refinement-PHerc0009B.json) | 13.078 | 0.532 | 0.619 | 0.942 | 1.026 | 32/72 |

The original 60-point test measures spatially separated landmarks at five heights per scroll. Here we used seed 481516 to sample six distinct bright source blocks at each of 12 intervening heights per scroll. The new heights are at least 128 voxels from the original centers. This selects a different mixture of central and peripheral material. Compare methods within a split. Nearby patches are correlated, so the win counts describe this sample and have no assumed statistical independence.

## Method and reproduction

The original affine residuals suggested spatially varying distortion. In an exploratory check on the **training data** for PHerc0139 and PHerc0814, we left out one training height at a time and compared linear, quadratic and smooth fits. We fixed smoothing at 0.5 before measuring the new sites on any scroll. The SciPy thin-plate spline fits the three old-to-new displacement components using a degree-one polynomial tail, with each old XYZ coordinate standardized by its training mean and standard deviation. It uses only the affine fit's accepted training points. All scripts use the same XYZ convention and the matching criteria in [register.py](register.py).

Run from the project directory with the same Python environment as the main method.

```sh
# Reproduce all 216 new observations from public CT blocks
OPENBLAS_NUM_THREADS=1 python refine.py

# Fetch one original mesh and write a smooth version to results/smooth/
OPENBLAS_NUM_THREADS=1 python refine.py --sample PHerc0139 --segment 20260311000000
```

The warp operates directly on the original source geometry. Applying it to an already transferred mesh would move the surface twice. It preserves the UV lattice, invalidates out-of-volume vertices, writes a separate TIFXYZ grid and checks readback. In Python, call `refine.fit(registration_report)(xyz)` on an array whose last axis is XYZ.

The smooth field has no certified inverse, and its behavior near masks, voids and outside the training hull has limited evidence. Check the local CT before using any transferred region for annotation. Distances here measure geometric agreement only. A [subsequent ink test](INK.md) did not show an improvement in detection.
