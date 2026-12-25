# PHerc0009B · paired scoring protocol

The main comparison asks how predictions from the registered grid with native or guarded directions rank ink relative to the unchanged and axial baselines. The **common** panel fixes the same supervised pixels for all eight methods. Read its scores together with coverage, the guard–native comparison and the raw-render check. A method can reject difficult pixels.

## Inputs and replay

From the repository root, run the synthetic tests without any scans, weights, labels or network access.

```sh
python -m unittest -v test_nine_metrics test_ink_metrics
```

[The scoring module](nine_metrics.py) uses NumPy and the existing [ranking routine](ink_metrics.py). The tests also use SciPy. Given aligned arrays in memory, both calls return ordinary Python dictionaries.

```python
import json
from nine_metrics import ablation, evaluate

report = evaluate(scores, valid, labels, mask, origins)
raw_report = ablation(raw_scores, scores, valid, labels, mask, origins)
pooled = report["common"]["pooled"]
print(pooled["methods"]["guard"])
print(pooled["differences"]["guard_minus_axial"])
print(raw_report["guard_restored"]["pooled"])
text = json.dumps(report, sort_keys=True, allow_nan=False)
```

Use disjoint 128 × 128 fields from **one** canvas. Each row of `origins` gives the zero-based global top-left row and column as nonnegative integers. The study roster has 78 fields. Both functions also accept smaller nonempty rosters for verification.

- `scores` and `valid` use exactly the eight keys below. Each value has shape `(N, 128, 128)` in roster, row, column order. Scores are float32 probabilities. Every location declared valid must have a finite value in [0, 1]. Validity is boolean. Values outside validity are ignored.
- `labels` and `mask` are boolean arrays of that shape. True in `labels` means ink. Only `mask` declares supervision. The code never turns an unlabeled point into a negative.
- The caller must match the same ordered origins across inputs before calling. Shape and overlap checks cannot detect reordered predictions or mislabeled axes.

| Key | Prediction source |
|---|---|
| `reference` | Published fine render, a comparator for the detector |
| `previous` | Earlier 8.64 µm reconstruction |
| `unchanged` | Earlier coordinates used as-is in December |
| `axial` | Axial baseline in December |
| `native` | Registered December grid with native one-pixel directions and validity checks |
| `wide` | Same registered grid with a wider tangent stencil |
| `smooth` | Same registered grid with globally smoothed directions |
| `guard` | Same registered grid with locally guarded directions |

The final four share the smooth registration transform. The key `smooth` specifically identifies the direction rule. Supervision always comes from the supplied annotations, including when scoring `reference`.

## Denominators and ranking

`coverage.pooled` and each item of `coverage.fields` give counts before method exclusions. For each method or intersection, `by_support` reports all valid pixels (`n_valid`), retained supervised counts and prevalence, and omitted supervised counts including positive omissions. Multiple methods can omit the same point.

| Panel | Retained supervision |
|---|---|
| `common` | The mask intersected with every method's validity |
| `native_guard` | The mask intersected with native and guard validity only |
| `shift` | A common interior subset shared by all offsets and methods |

Each panel or offset reports `pooled` rankings across pixels, `fields` in roster order and a `macro` mean giving each two-class field equal weight. The macro includes the number of qualifying fields. Pooled metrics include supervised pixels in single-class fields, so pooled ranks can reflect differences *between* fields. Inspect the within-field summaries too.

Higher scores predict ink. Average precision (`ap`) gives each positive the precision among **all** pixels at or above its score and averages those values. Exact float32 ties enter together. AUROC (`auroc`) counts a positive ranked above a negative as one and a tie as half. Both metrics and their differences are JSON `null` for `no_supervision` or `single_class`. A macro with no two-class field is also undefined. Prevalence is the retained positive fraction and is undefined on an empty set.

Differences are signed candidate minus baseline, in metric units and always within the same panel. For both unshifted panels, `leave_one_out` reranks all remaining pixels after removing each whole field. The implementation subtracts the field's positive and negative counts at pooled score thresholds. Its entries identify `omitted_rc`. This measures sensitivity to individual fields. Neighboring fields may share texture and context, and all belong to one segment. These deletions give no independent-sample confidence interval. Report modest precision and show field heterogeneity, denominators and direction changes.

## Alignment sensitivity

For each field keep label coordinates in `[8,120)` along both axes. A center is eligible only if supervised there and all eight score maps are valid at the center and at all four displacements. For `offset_rc = [dr, dc]`, compare the fixed label at `(r,c)` with the score at `(r+dr,c+dc)`. Probe ±8 rows and ±8 columns separately. No wrap, padding, inter-field lookup or requirement for labels at displaced score positions. `pooled_minus_center` compares each shift with the zero-offset result on that same reduced set. Report every direction. These probes describe local alignment sensitivity without selecting a correction.

## Unmasked-render check

`raw_scores` is a separate float32 map from the registered December native one-pixel render **without local safety masking before inference**. A mask can change detector context even where both scores are valid. The comparison therefore measures the combined pipeline effect.

`ablation` intersects supervision with each region below and requires a finite raw score for every comparison. Finite raw values must lie in [0, 1]. The coverage section gives whole-array and per-field nonfinite counts, plus eligible supervision and nonfinite exclusions by region, including positive omissions. A blank field remains in the report. Each region reports the pooled result, all fields and the mixed-field mean.

| Region | Eligibility before raw finiteness | Methods |
|---|---|---|
| `raw_all` | All supervision | raw |
| `guard_rejected` | Guard invalid | raw |
| `guard_accepted` | Guard valid | raw, guard |
| `guard_restored` | Guard valid and native invalid | raw, guard |
| `triple` | Native and guard both valid | raw, guard, native |
| `common` | All eight valid | raw, guard, native |

The restored subset is selected by geometry and may contain very few positives. Compare methods within rows. Contrasting raw on all pixels with guard on accepted pixels would mix changes in ranking and coverage. None of these panels establishes the unseen performance of a new scroll or recovery of a specific character.
