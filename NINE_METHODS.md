# PHerc0009B · study design and replay

[Results](NINE.md) · [Frozen protocol](results/nine/protocol.json) · [Field plan](results/nine/plan.json) · [Scoring definitions](NINE_METRICS.md) · [Surface mapping](NINE_GRID.md)

## What was fixed and when

The study asks whether a detector ranks published ink marks more highly than unmarked validation pixels after a surface is moved from the May reconstruction to the December reconstruction. The detector, smooth transfer, axial fit and local ray correction already existed. This project had explored geometry and some scan data on PHerc0009B. It had evaluated ink on other scrolls. The ink classes for this segment were new to the project.

1. Read the source grids, registration, header metadata and [validation and supervision masks](NINE_LABELS.md). Use every aligned field containing validation support. Check orientation on [three separate fields](results/nine/pilot.json) outside the study. The pilot shares no 64-cube scan chunk with the 78 evaluation fields on either 8.64 µm volume.
2. Save the roster, sampling, predictor, class reader, analysis and [source pins](results/nine/freeze.json) in the [first local commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/0e1e32f3f8d00213876e2128e521d100a2643302) before extracting the study stacks. The two targets of particular interest are the combined transfer versus unchanged coordinates and the extra effect of guarding the registered rays.
3. Save the [78 fields](results/nine/study.json), [probabilities](results/nine/scores.json) and [pins](results/nine/predictions.json) in the [second local commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/66247e80d250f122d9a626a941de4366c13934b7) before fetching the class shards. Check the [annotation pyramid](NINE_CLASSES.md), compute every contrast and report all fields.

The commits were made locally and published together after verification. The sequence documents the project's procedure. It supplies no independent timestamp, outside supervision or guarantee of model independence.

## Coordinate conventions and controls

Use the independent fine grid of segment `20250919125754`, the published revision-2 inverse to May and the existing axial or smooth correction to December. The [grid notes](NINE_GRID.md) distinguish the historical `-t2` check mesh from the actual evaluation lattice. A centered level-2 pixel `i` maps to control index `(i + 0.5) / 5`. The minimum clearance from a fine volume boundary across the interpolated study positions including halos exceeds 430 fine voxels. Some vertices elsewhere in the full source grid lie outside that scan.

The published reference uses level 2 in XY and averages layers 13 through 96 in nonoverlapping groups of four with nearest-even rounding. Centered on layer 54, the 21 plane offsets are `(4j + 13 + 1.5 − 54) × 2.401 µm`. Plane 10 therefore samples **+1.2005 µm** along the signed row-cross-column direction from the stored zero surface. Each coarse volume uses the same physical offsets divided by 8.64. Trilinear point samples on those volumes differ from the fine scan's acquisition and area averaging.

In the pilot the middle 16 × 16 pixels of each pooled reference were also sampled directly at full 2.401 µm resolution, then averaged in 4 × 4 × 4 bins. Correlations were 0.99989, 0.99929 and 0.99650 with forward depth, and −0.111, −0.038 and −0.130 with reversed depth. This checks the sign and approximate spatial convention. It does not validate cross-scan registration or prove exact voxel correspondence.

Each geometric method considers all four incident cells, including across the output border. See [the local determinant test](RAY_GUARD.md). A failed ray contributes zeros to its stack and no center to its metric. The separate `raw` render uses every registered one-pixel direction before any such masking. Compare it with `guard` on all guard-accepted centers to retain the effect of changes to detector context. The second comparison against masked `native` uses only centers retained by both.

## What the annotations can establish

Use the supplied level-2 validation mask and [ink marks](results/nine/classes.json) at the same array addresses. The header's earlier offsets are treated as provenance of the republished raster. Applying a second translation would change these addresses. The downsampled support is point-selected at phase zero. A fine-layer intensity represents an area, so a residual subpixel discrepancy is possible. The ±8 pixel controls test coarse alignment sensitivity only. None of the offsets is used to correct predictions.

The [9 µm dataset description](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md) lists four training scrolls and does not list PHerc0009B. The complete lineage of pretraining, teachers, checkpoint selection and annotation generation cannot be certified from that list. No measured-only subset was assumed. Treat the reported values as agreement with the publisher's raster on **one segment**. Nearby fields share structure. Pixels, fields and the twelve larger spatial blocks are not independent replicates.

## Replay without accepting predictions on trust

Use the [project environment](USAGE.md) and run from the repository root. Set `SCROLL_CACHE` to a writable folder outside the checkout. Supply new output directories. All network use below is explicit through `--fetch`. The CLI uses cached objects by default. Data access remains subject to the [source credits, noncommercial terms and AI disclosure](DATA.md).

```sh
export SCROLL_CACHE="$PWD/../nine-scans"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python nine_study.py
python nine_labels.py --cache ../nine-labels --fetch
python nine_grid.py --fetch
python nine_pilot.py --fetch --verify
python nine_plan.py --cache ../nine-labels
python nine_study.py --replay ../nine-renders --fetch --workers 3
python nine_check.py
```

[nine_check.py](nine_check.py) recomputes the reference using integer sums and tie parity, reconstructs every initial surface position with rational weights and checks trilinear interpolation by explicitly summing eight voxel contributions on a fixed 10 × 10 probe lattice plus every center excluded by any method. It shares the underlying volume decoder and direction code. See the [exact check counts](results/nine/checks.json).

For inference, use the [separately downloaded checkpoint and CPU environment](CROSS_MODEL.md). Set `INK_REFERENCE_CHECKPOINT` to its absolute path. The score check reads the bundled fields after the previous step verifies their numeric equality to the replay. The reference run used NumPy 2.5.5 and PyTorch 2.6.0+cpu on one thread. Float32 outputs may vary on another CPU or runtime. Each view gets a single forward pass on planes 2 through 18 without augmentation or outside context. Byte-identical inputs within a field reuse a prediction. The model's sigmoid output is a ranking score, with no calibration claim.

```sh
python nine_score.py --replay ../nine-predictions
```

Return to the project environment for the class audit and scoring. These steps also work directly with the bundled predictions without downloading the checkpoint or the raw CT.

```sh
python nine_classes.py --cache ../nine-labels --fetch
python nine_eval.py --cache ../nine-labels
python nine_oracle.py --cache ../nine-labels
python nine_view.py --cache ../nine-labels --verify
```

[Every paired result](results/nine/metrics.json) · [Unmasked comparisons](results/nine/ablation.json) · [Spatial blocks and risk strata](results/nine/blocks.json) · [Numerical cross-check](nine_oracle.py)
