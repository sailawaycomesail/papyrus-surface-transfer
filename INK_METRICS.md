# Evaluate held-out ink predictions offline

[ink_metrics.py](ink_metrics.py) scores fixed predictions with NumPy. SciPy is used only by the independent tests. The evaluator does no training, tuning, CT reading or network I/O.

## Python API

For each segment, supply an int8 truth array of shape `[tiles,128,128]` with −1 ignored, 0 background and 1 ink. Each method supplies float32 scores of the same shape and tile order. Higher values rank as more likely ink. Scores may be arbitrary logits.

```python
from ink_metrics import binary_metrics, evaluate, report_bytes

report = evaluate(
    truth,                       # {segment: array}
    predictions,                 # {method: {segment: array}}
    baseline="identity",
    tile_ids=tile_ids,            # {segment: [(row, col), ...]}
    expected_segments=segments,   # roster fixed before evaluation
    training_segments=folds,      # optional {held_out: [training_segment, ...]}
)
macro = report["methods"]["candidate"]["macro"]
print(macro["ap"], macro["auroc"], macro["within_tile_auroc"])
delta = report["comparisons"]["candidate"]["macro"]
print(delta["ap"], delta["available_only"]["ap"]["leave_one_segment_out"])
print(binary_metrics(truth[segments[0]][0], predictions["candidate"][segments[0]][0]))
with open("heldout.json", "xb") as output:
    output.write(report_bytes(report))
```

The baseline defaults to the first method. Set it explicitly for comparisons. Use public string IDs for methods and segments. Tile IDs can be nonnegative integers, integer coordinate pairs or short strings. The evaluator rejects duplicate tile IDs within a segment. If omitted, tile IDs default to zero-based row positions in the stack.

## Interpret the measurements

- **AP** averages precision over positives at their own score thresholds. A threshold includes all tied observations. This is the sum of precision times recall gain over the exact observed thresholds.
- **AUROC** counts positive versus negative pairs. Correct order earns one, a tie earns half. Each row includes the cross-class tie fraction.
- **Segment macro** gives each expected held-out segment one vote. Within each segment, AP and AUROC use all supervised pixels. Scores from different folds are never ranked against each other. Tile and segment rows give class counts, ignored pixels and prevalence. Compare AP on the same labels because prevalence affects AP.
- **Within-tile AUROC** averages two-class tile AUROCs equally within a segment, then averages segment means equally. A separate additive offset for each tile leaves this statistic unchanged. This helps distinguish local discrimination from between-tile differences in prevalence.
- **Differences** are method minus baseline on matched segments and tiles. `available_only` lists the complete pairs, exclusions, mean, median, range, win/tie/loss counts and the mean after omitting each segment. The omission calculation keeps the fitted predictions fixed and describes how strongly one segment affects the result.

Each strict macro is null if any expected segment lacks that metric. An omitted score array or a nonfinite score on any supervised pixel invalidates the affected tile and segment. Nonfinite scores at ignored pixels do not affect the measurement. Empty, unsupervised or single-class panels have no AP or AUROC. A segment can contain both classes while none of its tiles do. In that case only the within-tile measure is undefined. Missing truth appears in `missing_truth_segments` when the expected roster is supplied. The `available_only` summaries disclose all exclusions and can have different denominators.

## Replay a local archive

Use a trusted NPZ with 1D Unicode arrays `segment` per tile and `method` per predictor, integer `tile_rc` of shape `[tiles,2]`, int8 `truth`, and one float32 score stack named for each method. Segment membership can be interleaved. Loading uses `allow_pickle=False`. Pass `--expected-segment ID` once for every planned segment to detect omitted folds.

```sh
python ink_metrics.py predictions.npz report.json --baseline identity
python ink_metrics.py predictions.npz report.json --baseline identity --verify
python -m unittest -v test_ink_metrics
```

The first command creates a fresh file exclusively. Verification compares the full recomputed report byte for byte. Exit code 3 indicates that at least one primary AP macro is unavailable. Invalid input, an existing output path or a verification mismatch produces exit code 2. Verification is exact for a pinned environment.

The new [PHerc0139 experiment](INK_TRANSFER.md) uses the Python API with one file per segment. The CLI above accepts a different, consolidated layout. Its legacy flag accepts the earlier uint8 label convention with code 255 ignored. The independent regression tests include exhaustive tied rankings and comparisons with SciPy.

**Fix the evaluation roster and preprocessing before comparing methods.** This evaluator checks supplied IDs and fold declarations. It cannot establish that a network was actually trained on those segments, detect prior access to CT or rule out overlapping tissue.
