# PHerc0841 · paired scoring protocol

Does overlapping inference change ink ranking on the **same guarded rendering**? Compare the 64-stride overlap blend with fixed 128-square predictions at exactly the same supervised, guard-valid centers. The primary effect is **overlap AP minus fixed AP**. Report both pooled and equally weighted segment results. A positive difference favors overlap. Keep every segment and spatial area visible, including losses and undefined results.

## Reproduce the calculation

[The evaluator](eight_metrics.py) takes NumPy arrays in memory. It uses SciPy for spatial connectivity. It performs no downloads, prediction, fitting or threshold selection. From the repository root run `python -m unittest -v test_eight_metrics` for synthetic checks.

```python
import json
from eight_metrics import evaluate
from test_eight_metrics import verify

report = evaluate(cases)
for grouping in ("pooled", "macro"):
    row = report["primary"][grouping]
    print(grouping, row["overlap_minus_fixed"]["guard"]["ap"])
checks = verify(cases, report)
text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
```

Key `cases` by segment ID string. Each segment entry contains these arrays in the same field order.

| Key | Meaning |
|---|---|
| `origins` | Integer global top-left row and column pairs, shape `(N,2)`. Distinct fields share a 128-pixel lattice within the segment. |
| `mask` | Boolean validation **and** supervision intersection, shape `(N,128,128)`. Only these centers contribute labels. |
| `labels` | Boolean ink indicator of the same shape. Values outside the mask have no effect. |
| `valid` | Boolean arrays of the same shape keyed by method. Both contexts use the same geometry gates. |
| `fixed`, `overlap` | Method dictionaries of float32 probabilities of the same shape. Higher means more likely ink. |

Both contexts and validity require exactly six methods. `reference` uses the supplied fine render. `raw` uses registered one-pixel directions without the local safety mask. `native`, `wide`, `smooth` and `guard` use the corresponding direction and validity rules on the registered grid. The caller must verify segment identities, roster order, score provenance and mask registration before scoring. Matching shapes alone cannot establish alignment.

## Compare on identical support

All panels start from the original supervision intersection. Their additional eligibility rules are fixed before scoring.

| Panel | Retain | Score in both contexts |
|---|---|---|
| `primary` | Guard valid | Guard |
| `common` | All six methods valid | All six |
| `raw_guard` | Raw and Guard valid | Raw, Guard |
| `restored` | Guard valid, Native invalid | Raw, Guard |
| `lost` | Native valid, Guard invalid | Raw, Native |
| `edge` | Guard valid and within the outer eight pixels of a fixed field | Guard |
| `interior` | Guard valid and both local indices in `[8,120)` | Guard |

Edge and interior partition the primary population. Restored and lost refer to eligibility under the two geometry rules. There is no Guard rank where the guard rejects a center. These subsets can differ in class balance and difficulty. Raw versus Guard includes the effect of masking neighboring detector inputs.

- `coverage` gives original and per-method eligible counts. Each panel reports retained positives and negatives, prevalence, and omitted counts relative to that group's original supervised mask. Omission counts can overlap between methods. Unsupervised pixels never become implicit negatives.
- `pooled` ranks all retained predictions together. `segments` ranks each segment separately. `macro` gives each segment equal weight and requires every segment's result to be defined for that metric. Check `n_defined` for each context and method.
- `areas` uses four-connected components of the original mask within each segment, before geometry exclusions. Components can cross tile boundaries at adjacent edges. Diagonal contact alone does not connect them. `area_index` gives each component's first global row-major address. Numbering restarts at one within each segment.
- `leave_one_out` removes each entire segment and recomputes pooled rankings on the other segments. The key names the omitted segment. These are influence checks. The three segments and seven support areas come from a single physical scroll and can share texture or annotation errors. There are no independent-sample confidence intervals or significance tests.

## Ties and missing values

Average precision (`ap`) averages the precision at each positive's score, including **all** items tied at that score. AUROC (`auroc`) counts positive–negative pairs with half credit for equal scores. Both calculations use exact float32 score ties. Sorting once per method and context and filtering the order by region preserves those ties.

Read the row's support `status` and the individual method's `status`. Empty and single-class populations produce JSON `null` ranks. A missing required score makes that method's rank undefined on every affected group. Counts include missing positives. An unavailable input never silently changes the paired population. Finite probabilities outside [0,1] at supervised valid centers are rejected. All differences require both inputs to be defined. Within-context contrasts such as `fixed.guard_minus_raw` and paired context contrasts such as `overlap_minus_fixed.guard` use the named subtraction order.

[The independent check](test_eight_metrics.py) assembles a two-dimensional support canvas per segment, sorts positive and negative scores separately, then locates every positive in both lists by binary search. It checks the panel denominators, component addresses, rankings and differences with absolute tolerance 2 × 10⁻¹⁴. The tests also enumerate exact rational precision and concordant pairs for small tied inputs.
