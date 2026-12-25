# Independent w016 ranking and sensitivity check

This post hoc check needs only Python 3.10+, NumPy, the published score archive and receipts, and a private copy of the labels reconstructed from source. It does not require CT, surface layers, a detector or network access. Run from the project root after placing the script there.

```sh
python cross_sensitivity.py "$HOME/.cache/pherc0139-w016/local-labels.npz" --check results/cross/sensitivity.json
python -m unittest -v test_cross_sensitivity
```

Use `--root` to point at another copy of the cross results. Omit `--check` to emit the aggregate receipt without comparing it to an earlier sensitivity run. The comparison with the primary `results.json` is always performed. The output includes no reconstructed masks, pixel coordinates or per-tile class values.

## How it checks the published metrics

For each marked positive, count all positives and negatives at or above its exact logit. The average of these positive-specific precisions is non-interpolated average precision (AP) with equal scores handled as one threshold. ROC area is the fraction of positive-negative pairs in the correct order with half credit for ties. The within-tile ROC area is the unweighted mean over tiles containing both classes. Unlabelled pixels are skipped. Single-class tiles still affect pooled rankings. The control swaps both half-widths and both half-heights independently inside each tile, moving every value by 64 pixels along each axis with wraparound.

The checker verifies the input array hashes and the whole metric tree in `results.json` for six masks, six views and two alignment conditions. All 72 pooled and 1,656 tile records agree to within 1e-14 on the supplied data. Verification allows absolute floating-point differences up to 1e-12. The archive must contain complete finite predictions. CT and logit correlation summaries are outside this check.

## How much does a single location matter?

Every entry in the table subtracts the comparator’s AP from smooth AP on the same labelled pixels. Each omission reranks the surviving pooled pixels. Tile wins use only the 12 tiles with both classes. The omission checks include all 23 nonempty tiles, including single-class tiles.

| Comparator | Pooled AP change | Two-class tile wins | Range after omitting one tile | Positive omissions | Left region alone | Right region alone |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | +0.10449 | 8/12 | +0.07937 to +0.11975 | 23/23 | +0.11954 | +0.08020 |
| Axial | +0.00131 | 4/12 | −0.00661 to +0.01392 | 17/23 | +0.00085 | −0.00767 |

The improvement over unchanged coordinates survives either neighborhood alone and every individual omission in the full mask. The small pooled difference from axial changes direction across regions. Axial has higher full-mask ROC area and mean within-tile ROC area. On the ten tiles without documented pre-run CT overlap, smooth trails axial by 0.02830 AP and trails it after all ten single-tile omissions.

Pooled AP includes rankings *between* tiles. Tile signs and pooled changes can therefore disagree. For example, on the distance-filtered mask, smooth exceeds unchanged by 0.16253 pooled AP yet wins only two of six mixed tiles. The joint distance and pre-run exclusion mask has only two contributing tiles. A single omission there can reverse the comparison with unchanged coordinates.

These are influence checks on the fixed measurements, with no fitting, resampling or replacements. The masks overlap, adjacent sites share context, and both neighborhoods are on one monitored online-validation surface. The ranges are descriptive. They provide no confidence intervals, independent replicate counts or evidence of transfer to an unseen scroll.
