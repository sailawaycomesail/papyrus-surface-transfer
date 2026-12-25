# Independent rank check for PHerc0009B

[nine_oracle.py](nine_oracle.py) recomputes the ranking and coverage tables from the preserved predictions, geometry masks and published annotations. It imports neither the study evaluator nor any project metric function. It uses the same [pinned annotation reader](NINE_CLASSES.md) and the same frozen fields. This checks the arithmetic and selection logic. It cannot validate that the annotations or the CT-to-surface correspondence are correct.

## Run offline

Prepare the annotation cache as described in [NINE_CLASSES.md](NINE_CLASSES.md), then run the following from the project root. The tests use only synthetic arrays.

```sh
python -m unittest test_nine_oracle
python nine_oracle.py --cache ../nine-support
```

The command has no download option. It checks the freeze and prediction hashes, reconstructs field origins from nonzero validation addresses, and verifies every saved field's membership and validity masks before opening the cached classes. It reads only the validity array from each compressed field after checking the file hash. It does not render CT or run inference.

## Calculation

Sort all retained scores in ascending order. For each positive, let $L$ be the number of samples strictly below its score, $R$ the number at or below, and $B$ the number of positives strictly below. Let $P$ and $Q$ be the positive and negative totals.

- Average precision is the mean over positives of $(P-B)/(P+Q-L)$. This includes a whole tie group in each precision denominator.
- The positive's one-based midrank is $(L+R+1)/2$. Subtract $P(P+1)/2$ from the positive midrank sum and divide by $PQ$ for AUROC. The implementation keeps the doubled rank sum in integer arithmetic.
- Empty and single-class subsets return two nulls. Each deletion filters the sorted sequence and recomputes all remaining ranks. Spatial deletion removes every field in the same aligned 512-pixel square.

The verifier rebuilds all three reports, including the eight-method and native–guard comparisons, raw-render regions, every shift, per-field and pooled rankings, macro means, method differences, coverage, field and block deletions, and the geometric native-exclusion strata. Shifted scores use flat address offsets within fields, with the validation coordinates held fixed. [NINE_METRICS.md](NINE_METRICS.md) defines the comparisons.

The printed receipt counts rows with a status and all defined or null AP and AUROC entries, including contrasts and means. Those counts are repeated calculations on overlapping pixels. They do not represent independent observations. The comparison requires exact keys, dimensions, addresses, counts, prevalence, status and null placement. The maximum allowed absolute difference for an AP or AUROC entry is $2 \times 10^{-12}$. A failed comparison identifies the report path.
