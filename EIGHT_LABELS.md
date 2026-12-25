# PHerc0841 validation and supervision

**Use the intersection of the two published masks.** The [support census](results/eight/support.json) found 3,669,681 supervised validation addresses in 323 complete fields. At every checked level, validation contains the entire supervision mask on all three segments. Validation alone includes large regions where there is no supervision. Treating their blank pixels as negatives would change the evaluation.

| Segment ID | Level 2, rows × columns | Validation | Validation ∩ supervision | Nonempty fields | Entirely covered fields | Connected areas |
|---|---:|---:|---:|---:|---:|---:|
| [20260220213127](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/ink-labels/2.403um-volume-20260319124803/20260918/validation.zarr/zarr.json) | 4,115 × 4,640 | 13,599,900 | 1,520,879 | 132 | 62 | 2 |
| [20260220214732](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220214732-auto_grown_20260220144552896/ink-labels/2.403um-volume-20260319124803/20260918/validation.zarr/zarr.json) | 4,520 × 4,600 | 13,634,675 | 933,802 | 86 | 30 | 3 |
| [20260221022814](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260221022814-auto_grown_20260220174252405/ink-labels/2.403um-volume-20260319124803/20260918/validation.zarr/zarr.json) | 3,665 × 4,775 | 13,018,875 | 1,215,000 | 105 | 40 | 2 |

Fields are disjoint 128 × 128 squares with both origins divisible by 128, counted on the intersection before geometry checks. No intersection pixels lie in the partial edge strips. The seven areas use four-neighbor connectivity within each segment. Counts refer to addresses on one scroll. Different segments could cover related material, and these masks alone establish neither a training exclusion nor an independent test split.

## What the published marks cover

The [class audit](results/eight/classes.json) found **51,910 marked level-2 pixels inside validation but outside supervision**. The intersection rule excludes those pixels, along with every unmarked pixel outside supervision. The reason for each exclusion is unknown. An excluded mark contributes neither a positive nor a negative.

| Segment ID | Marked in intersection | Unmarked in intersection | Marked share | Marks outside supervision |
|---|---:|---:|---:|---:|
| 20260220213127 | 337,527 | 1,183,352 | 22.19% | 47,733 |
| 20260220214732 | 301,993 | 631,809 | 32.34% | 559 |
| 20260221022814 | 275,423 | 939,577 | 22.67% | 3,618 |
| **All addresses** | **914,943** | **2,754,738** | **24.93%** | **51,910** |

These totals precede geometry and prediction validity checks. All seven connected areas contain both classes. Of the 323 fields, 184 contain both classes (70, 57 and 57 by segment) and 139 contain only unmarked evaluation pixels. Pooled rankings can use the unmarked pixels from those 139 fields, but a within-field comparison requires both classes.

The totals count raster addresses, so overlapping physical material could appear more than once. The [data catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json) describes all three annotation sets as transferred and lists the original annotation target as unknown. The measurements assess agreement with those published marks. Transfer error, label selection and the differences in marked share across segments can all affect a pooled comparison.

## Reproduce support without class values

From the project root, use the project Python environment and a separate local cache.

```sh
python eight_labels.py --cache ../eight-cache --fetch
python eight_labels.py --cache ../eight-cache
EIGHT_LABEL_CACHE=../eight-cache python -m unittest test_eight_labels test_eight_classes
```

Only the first command downloads missing files. [The fixed source list](results/eight/label_sources.json) permits 36 JSON headers and 18 support shards. It contains no ink class payloads. The commands check SHA-256 before decoding, check the Zarr v3 index and chunk extents using [nine_labels.py](nine_labels.py), and compare the census with the published report. Use `--output NEW.json` to write a new census instead. Class tests use synthetic arrays and simulated downloads.

```python
from eight_labels import masks

segment = "20260220213127"
validation, supervision = masks("../eight-cache", segment)
evaluate_here = validation & supervision
```

The arrays have Boolean dtype and zero-based row, column coordinates. Both masks contain only zero and 255. The count named `evaluation` at each field in `level2_tiling.sites` is the intersection. Per-mask values there keep their original meaning.

## Canvas and phase

The 20260918 annotations use the historical 2.403 µm volume 20260319124803. Their YX dimensions agree with the unsuffixed surface volume. The catalog lists newer `-t2` layers whose dimensions differ. Substituting those layers by index would require a separate correspondence check. The reader preserves the republished canvas and records the original offset without applying it again.

Both level-2 masks match level 0 at `[::4, ::4]` and level 1 at `[::2, ::2]`. Only supervision singles out phase (0, 0). Every tested phase ties for validation. The [census](results/eight/support.json) gives full-canvas discrepancies for every phase, including implicit zeros. These checks concern mask sampling. Ray orientation and CT sampling need their own checks.

## Verify annotation values after predictions are fixed

This study fixed the [prediction hashes](results/eight/predictions.json) before reading class values. Complete and preserve any prospective predictions before running the following commands. They reproduce the [archived class audit](results/eight/classes.json) using the same cache.

```sh
python eight_classes.py --cache ../eight-cache --fetch
python eight_classes.py --cache ../eight-cache
```

```python
from eight_classes import classes

marked = classes("../eight-cache", segment)
target = marked[evaluate_here]
```

The reader first recomputes that segment's support census. It checks all three class shards against the recorded byte lengths and SHA-256 values, then checks the decoded level-2 raster, Boolean marks and all reported counts. The positive rule follows [Villa's flat annotation target](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/training/train.py#L170-L178) applied to the 2D array, with `uint8 > 0` identifying a mark. The returned canvas includes all marks. Only the intersection supplies positive and negative examples for scoring.

The three class pyramids contain only 0 and 255 at every checked level. For all nine comparisons across pairs of levels and segments, only phase (0, 0) matched exactly. Level 2 reproduced level 0 sampled at `[::4, ::4]` and level 1 at `[::2, ::2]`. The closest alternative phase between levels 0 and 2 differed at 1,821, 1,548 and 1,387 pixels in the table's segment order. This establishes correspondence within the annotation pyramids. It cannot establish where the marks lie relative to the physical ink.

For each pair of pyramid levels the audit compares every sampling phase. For stride 4 and phase (i, j), the comparison is between `level0[i::4, j::4]` and level 2. It reports unequal bytes, unequal Boolean values and both directions of the latter disagreement. `fine_only` counts marked fine samples paired with an unmarked coarse sample, and `coarse_only` counts the reverse. The audit never selects a shift or changes the published level-2 values. During initial capture, `--record NEW.json` records the observed class hashes if no release report exists. Once the report exists the same pins are enforced even with `--record`.

The Vesuvius Challenge supplied the masks and annotations. See [DATA.md](DATA.md) for attribution, research disclosure and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. These reports summarize the data through counts, phase comparisons and checksums. The raw arrays remain in the local cache.
