# Replaying the PHerc0139 evaluation split

Run `python ink_select.py` from the repository root. It works offline with the bundled data and pinned Python dependencies. The replay checks all public exclusions, reconstructs the assignment problem and compares the resulting sites with [the frozen evaluation set](results/ink_transfer/test.json). It also solves a separate maximum-count problem. Run `python -m unittest test_ink_select` for the regression tests.

The [compressed JSON archive](results/ink_transfer/candidates.json.gz) holds all 2,370 surviving candidates before the possible-blank check. Rows are ordered by segment, then top-left pixel row and column. Each row contains seven fields.

```text
[segment_index, row, column, supervised_pixels, low_xyz, high_xyz, ct_chunks_zyx]
```

The [possible-blank ledger](results/ink_transfer/blank-intersection.json) gives segment order, archive hash, source mask hash and the relevant intersection. The 2,370 candidates collectively touch 2,261 distinct chunk positions. None intersected the earlier possible-blank mask. The complete private cache history cannot be independently reconstructed from the published inputs. Its projection removed zero candidates, so the same split can be reproduced with the public exclusions alone.

For an independent check of completeness, set `INK_CACHE` to a local mirror of the original historical TIFXYZ and supervision objects listed in [the input manifest](results/ink/inputs.json). Retain the listed paths below the cache directory. Run `python ink_select.py --rebuild` to check file hashes, enumerate the entire candidate set again and compare every field with the archive. Both modes avoid network access. The selector never reads ink classes, model predictions, CT intensities or archived layer values.

## Selection rules

1. Enumerate all complete 128 × 128 windows on the 16-pixel lattice with at least 8,192 supervised pixels. Check the historical cell geometry for all four mappings.
2. Exclude the archived native tiles underlying the original 40 patches. Require the padded XYZ bounds to be more than 12 voxels away from each prior patch along at least one axis.
3. Use the union of 64³ CT chunk positions touched by the renderer's rectangular reads across identity, axial, affine and smooth coordinates. Each pixel moves linearly along its normal, so the two endpoint planes suffice to bound all 21 planes. Apply the same earlier-use exclusions as `ink_split.prior()` to this union across both scans. Apply the projected possible-blank veto.
4. Select a binary subset with at most one site per CT location and native block. Enforce the same separation rule between selected sites. The frozen solve used a per-site weight of `1 + supervised_pixels / 100000000`, with one solver thread and zero relative MIP gap.

| Segment | Eligible windows | Frozen sites |
|---|---:|---:|
| w040 | 1,103 | 24 |
| w041 | 20 | 3 |
| w044 | 639 | 17 |
| w039 | 13 | 2 |
| w035 | 595 | 13 |
| Total | 2,370 | 59 |

The pinned solver reproduced all 59 frozen IDs and 825,681 supervised pixels. The independent unweighted solve confirms that 59 is the maximum site count on this lattice. The small supervision preference is sensitive to numerical tolerances. An additional fixed-count solve maximizing supervised pixels alone yielded 825,687, six more than the frozen set. The original evaluation sites remain fixed. Other solver versions may choose different maximum packings. The replay always checks feasibility and cardinality of the frozen IDs and reports whether the exact choices match.
