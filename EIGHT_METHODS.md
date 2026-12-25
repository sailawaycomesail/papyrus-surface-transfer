# Reproduce the PHerc0841 comparison

[Main results](EIGHT.md) · [Geometry](EIGHT_GRID.md) · [Labels](EIGHT_LABELS.md) · [Metric definitions](EIGHT_METRICS.md) · [Offline viewer](EIGHT_VIEW.md)

## What was fixed, and when

An [earlier exploratory result on PHerc0009B](NINE.md) suggested that looking beyond the edges of an isolated detector tile might improve agreement with published marks. We took the same detector, the same guarded sampling rule and the same existing overlap procedure to **another physical scroll**. Its support masks and geometry were already known from a feasibility check. Its CT intensities and ink classes were unopened in that check.

1. We [fixed the protocol, code and field list](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/64b7120e7f7e0768978a70fba6e4b0f3c431ace2) locally before accessing PHerc0841 CT or class payloads. See [the question and decision rules](results/eight/protocol.json), [every field, gate and chunk range](results/eight/plan.json) and [186 frozen file hashes](results/eight/freeze.json). The three direction checks occupied separate tiles.
2. We [saved the predictions](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/b41afaf3de1b73e922af0ce114d7db06380736a8) for all six views before requesting any PHerc0841 class shards. The [second receipt](results/eight/predictions.json) identifies both contexts, masks, sources and window digests.
3. We then recorded [the class checks](results/eight/classes.json), evaluated [the planned comparisons](results/eight/metrics.json) and made the figures. The blur and uniform controls, tile-level harm counts and four-scroll illustration came after the results. They reuse the same data.

These are local checkpoints published together, with no external timestamp or independent preregistration. The [public 9 µm training dataset](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md) describes PHerc0139, PHerc1667, PHercParis4 and PHerc0814. It does not list PHerc0841. Teacher models, checkpoint selection, pretraining and the history of these transferred annotations are incompletely known. No independent human holdout is implied.

## Fast path to the reported numbers

Use [the project environment](USAGE.md) in the full checkout. These commands require the public annotation objects, about 1.3 MB in this replay. The raw scans and PyTorch are unnecessary for this path. Use a fresh cache path outside the repository.

```sh
python eight_labels.py --cache ../eight-labels --fetch
python eight_classes.py --cache ../eight-labels --fetch
python eight_eval.py --cache ../eight-labels
python eight_controls.py --cache ../eight-labels
python eight_figure.py --cache ../eight-labels
python eight_view.py --cache ../eight-labels --verify
python eight_maps.py
python eight_kit.py
```

Only the first two commands can fetch data. Drop `--fetch` for subsequent runs. The evaluator verifies the frozen files before loading maps. Run the [second calculation](EIGHT_METRICS.md) to compare the rankings and area assignments with a separate implementation.

Every study NPZ is numeric and can be opened with `allow_pickle=False`. Within a segment the first axis follows `plan.json`. The next axis follows `reference, raw, native, wide, smooth, guard`. The last two axes are row and column. Read `valid` from the corresponding `-valid.npz` before interpreting any value. Isolated model outputs may be finite outside their geometry. The blend writes zeros there. The `count` array counts available complete windows **before** method masking. Uniform scores have one array per segment for the guard alone.

## Rebuild the CT inputs

Use `SCROLL_CACHE` for raw geometry, 109-plane historical layers and compressed donor blocks. The first replay used roughly 1.2 GB of fresh cache and 0.9 GB of rendered fields and predictions. Allow additional space for the checkout, environment, model and exports. The commands below keep each field in a separate array outside the project.

```sh
export SCROLL_CACHE="$PWD/../eight-scan"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python eight_grid.py --fetch --verify
python eight_plan.py --cache ../eight-labels
python eight_pilot.py --fetch
python eight_study.py ../eight-study --fetch --workers 3
python eight_audit.py ../eight-study --verify
```

Three separate [direction checks](results/eight/pilot.json) compared the same 21-plane stacks in the specified order and with donor depth reversed. The correlations were **0.931, 0.934 and 0.939**, versus **0.075, 0.116 and 0.046**. The procedure would have stopped on a tie or reversal. This checks direction at those sites. It cannot prove that every ray stayed on the intended sheet.

- Use the original 2.403 µm surfaces and layer volumes on `20260319124803`. The later t2 products have different canvas dimensions. Keep the original zero-based level-2 addresses. Apply the published revision 2 transform **forward** to the 9.366 µm donor `20250821151531`. [The grid guide](EIGHT_GRID.md) describes holes, off-volume controls and native Villa verification.
- Use centered control indices `(global index + 0.5) / 5` with a 14-pixel halo. The fine input averages slices 13 through 96 in groups of four with ties rounded to even. On the donor use offsets `(4k − 39.5) × 2.403 µm`, for `k = 0…20`, along the signed unit normal. The middle plane lies 1.2015 µm from the zero surface. Sample by trilinear interpolation and round to uint8.
- The [local check](RAY_GUARD.md) tests orientation across the full sampled interval. Each accepted center needs all four surrounding quads to pass. At risky locations the guard moves the farthest endpoint at most one donor voxel. The unmasked control uses the ordinary one-pixel tangent. The native view uses that same tangent with rejected input rays set to zero. Thus identical output centers can have different CT neighborhoods.
- The [independent sampling audit](results/eight/audit.json) checks all 111,132,672 pooled reference values, all four geometric mask arrays, and 11,073,615 donor values at selected sites across all 21 depths. The checks include every difference between guard and native validity within the full fields. Reported ranking coverage instead uses the smaller supervised intersection.

## Reproduce the detector

Use a separate CPU environment as in [the quick start](EIGHT_QUICKSTART.md). Set `INK_REFERENCE_CHECKPOINT` to the pinned local [model file](CROSS_MODEL.md). In the commands below `.cpu/bin/python` is Python 3.12 with PyTorch 2.6.0+cpu and NumPy 2.5.5. The other commands use project Python.

```sh
.cpu/bin/python eight_cpu.py ../eight-study --workers 2
.cpu/bin/python eight_controls_cpu.py ../eight-study ../eight-extra --workers 2
python - <<'PY'
from pathlib import Path
from eight_data import ROOT, pin, read
for seg in read(ROOT / "plan.json")["segments"]:
    for suffix in ("study.json", "valid.npz", "fixed.npz", "overlap.npz", "scores.json"):
        name = seg + "-" + suffix
        assert pin(Path("../eight-study") / name) == pin(ROOT / name), name
for name in ("uniform.json", "uniform.npz"):
    assert pin(Path("../eight-extra") / name) == pin(ROOT / name), name
print("Matched the released data files")
PY
```

One orientation, batch size one, no fine tuning. The checkpoint consumes planes 2–18 of each 21-plane stack. The same window prediction supplies both settings when the origins coincide. Inference runs on each distinct input within a window once. Tiny floating-point differences are possible on other processors or library versions. The receipts include numeric digests as well as file digests.

A window enters the blend only when all four 64-square quadrants exist in the same segment's original field roster. No padding crosses a missing field. Each accepted center receives one to four sigmoid responses weighted by the outer product of a symmetric Hann window normalized to unit peak and floored at 0.001. Normalize by the available weight. This is an application of [an existing inference convention](CONTINUOUS_REFERENCE.md). It does not require retraining.

## Rebuild the worked example

```sh
python eight_region.py 20260220213127 640 3328 128 256 ../my-crop --cache-only --python .cpu/bin/python
python eight_figure.py --example ../my-crop
```

This is the first complete three-by-four block of parent fields on the first segment. The two central fields get all four windows at every accepted center. Both the isolated and blended scores match the study values at all 32,768 locations. The figure uses only the CT and detector responses.

For other areas, [try the crop tool](EIGHT_QUICKSTART.md) or open the [three TIFF sets](EIGHT.md). Keep the accompanying data terms, source credits and masks. OpenAI Codex agents performed the research, implementation and automated checks. See [attribution and disclosure](DATA.md).

## Follow-up controls and local failures

The [control code](eight_controls.py) applies the [earlier blur control](continuous_metrics.py) to a mosaic of the unmasked portions of the isolated model output. A Gaussian with standard deviation 3 pixels and radius 12 acts across tile boundaries. The numerator filters scores times geometry support. The denominator filters geometry support. No ink marks, validation masks or supervision weights enter this operation.

[Uniform replay](eight_controls_cpu.py) re-evaluates every guarded window and first requires exact agreement with isolated scores, Hann scores and coverage. It gives the same windows equal weight. A separate float64 accumulation matched the float32 arithmetic mean to within 0.00000008. [The control report](results/eight/controls.json) also records every local AP and AUROC, including undefined ranks. The follow-up checks do not change the [primary result](results/eight/metrics.json).

A seam is a boundary between two adjacent 128-square parents. Take the absolute score difference across that boundary and across parallel lines 16 pixels to either side. Retain a comparison only if all six pixels are supervised and guard-valid. Pool both axes and all segments and divide the mean at the boundary by the mean over both offset lines. A ratio near one means a typical change at that scale. The ratio alone cannot establish detector quality.

For the [failure panel](results/eight/controls.png), the top example uses the first segment at row 640, column 3328, as in [the four-scroll illustration](EIGHT_COMPARISON.md). For the bottom rows, take the largest decrease in AP from isolated to Hann on each segment among fields containing both classes. Break ties by row then column. These are deliberately adverse examples. Recreate the panel after checking the control report.

```sh
python eight_followup.py --cache ../eight-labels
```
