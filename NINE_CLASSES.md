# PHerc0009B class audit

The support census and field selection are independent of the ink marks. [nine_labels.py](nine_labels.py) only accepts six mask shards and 12 metadata objects. [nine_classes.py](nine_classes.py) is a separate evaluation step that reads the three published ink rasters, verifies their relationship to both masks and compares all pairs of pyramid levels. Running it exposes the class values. For a prospective experiment, finish and preserve the predictions before that step.

## Replay the audit

Use the project environment and keep the cache outside the checkout. Start with the [support census](NINE_LABELS.md). The class reader also reruns that census before it opens the class shards.

```sh
python nine_labels.py --cache ../nine-support --fetch
python nine_classes.py --cache ../nine-support --fetch
python nine_classes.py --cache ../nine-support
python -m unittest test_nine_classes
```

The second command downloads missing pinned objects from the Vesuvius Challenge public bucket. The third runs offline. Both require exact agreement with the archived report in `results/nine/classes.json`. The tests use synthetic bytes, including sparse chunks, nonbinary values and deliberately corrupted files.

```python
from nine_classes import classes
from nine_labels import masks

validation, supervision = masks("../nine-support")
marked = classes("../nine-support")
evaluate_here = validation & supervision
target = marked[evaluate_here]
```

The returned Boolean array has shape 6,340 × 5,130 in zero-based row, column order. A positive value denotes an annotation mark. The binary convention is the [Villa flat-target rule](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/training/train.py#L170-L178) applied to a single published 2D raster, with `uint8 > 0` defining a mark. The reader returns the marks unchanged by support. Pixels outside supervision are excluded from evaluation, including any marks there. Unmarked pixels outside the evaluation mask do not become negative examples. Validation must lie entirely inside supervision at every level.

## Read the report

- `sources` records the byte length and SHA-256 of each class object, keyed by its full path relative to `source_base`. The reader checks these before decompression. `support_sha256` binds the [support report](results/nine/support.json) and its separate list of source hashes.
- `levels` follows the publisher's level order 0, 1, 2. Each entry gives the canvas shape, exact histogram including implicit zeros, total marks, marks outside supervision, and positive and negative counts within validation and supervision separately. These are full-canvas counts. A later paired experiment can have smaller denominators due to field selection and shared geometric support.
- `mismatches_by_stride_and_phase_rc` counts disagreements over the entire coarser raster. For example, in level 0 the stride-4 entry at row 1, column 2 compares `level0[1::4, 2::4]` with level 2. The two stride-2 entries compare 0 with 1 and 1 with 2. Each comparison includes both the original byte values (`raw`) and Boolean marks (`binary`). Missing chunks contribute zero, and padding outside the canvas is excluded. These checks diagnose alignment. They never choose a phase or move the labels to optimize scores.
- `level2_raw_sha256` and `level2_bool_sha256` cover the decoded level-2 raster and mark array, respectively, as contiguous row-major bytes. The mark array uses one byte per pixel, 0 or 1.

The initial capture uses `--record NEW.json` after the prediction freeze. When no bundled class report exists, that operation records the observed object hashes for the first time. Once the report exists, even a new `--record` output must satisfy its pins and all recomputed counts. Existing reports are never overwritten.

## Credit and scope

The [annotation collection](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918/inklabels.zarr/zarr.json) is from the Vesuvius Challenge. The audit derives counts, checksums and sampling comparisons. Scores measure agreement with published annotations. They cannot establish new writing, independent palaeographic confirmation or exclusion from all model training.

For noncommercial research figures and aggregate results, retain the [dataset credit and research disclosure](DATA.md), identify the transformations, cite the [source terms](https://scrollprize.org/data#licenses) and link [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Avoid implying endorsement. Raw annotation caches remain local.
