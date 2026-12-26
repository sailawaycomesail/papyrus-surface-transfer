# How much does the inverse matter after storage?

**All four methods produced identical historical XYZ for all 200 controls in the eight single-push edits.** Only one field had larger edits. At that field the full inverse reduced the numerical error compared with simple pitch scaling. The local Jacobian and full inverse stored exactly the same coordinates on every example.

This post hoc check uses all ten [saved edits](results/fieldmap/examples.json) on PHerc0343P. There are 250 moved-control observations at 200 distinct historical positions. The 32- and 48-push examples reuse the same 25 positions on segment `20250511003658`, centered at row 93, column 83. These are repeated measurements on one fragment. The comparison measures how well a vector survives a coordinate conversion. **It cannot tell which sheet or ink position is physically correct.**

## Median displacement error after storing the historical grid

All values are Euclidean distances in 2.215 µm scan voxels. In the last column a win means the listed alternative had smaller error than the full inverse, paired on the same control. Errors within 10⁻¹⁰ fine voxel count as ties.

| Method | One push, 8 fields | 32 pushes, 1 field | 48 pushes, same field | Wins / ties / losses, all 250 |
|---|---:|---:|---:|---:|
| Pitch ratio | 0.000262 | 0.001000 | 0.001706 | 0 / 200 / 50 |
| Global linear inverse | 0.000262 | 0.000578 | 0.000614 | 0 / 220 / 30 |
| Local Jacobian inverse | 0.000262 | 0.000507 | 0.000405 | 0 / 250 / 0 |
| Full nonlinear inverse | 0.000262 | 0.000507 | 0.000405 | Reference |

For scale, the largest requested displacements on that one field were 0.0511, 1.6406 and 2.4610 fine voxels, respectively. A single float32 step along an axis at the historical points was 0.000122–0.000244 historical voxel, equivalent by pitch to about 0.00048–0.00095 fine voxel. The actual fine coordinates also have discrete steps of 0.000488–0.000977 voxel. These step sizes explain why substantially different solver residuals can disappear after storage. They are not an accuracy threshold or a lower bound on the error.

## What was measured

For each moved control let `x` be its original historical XYZ. The desired displacement `d` is the difference between the **stored full fine** coordinates after and before the stroke. Both are converted to float64 before subtraction. The [directed r2 map](results/fieldmap/return_sources.json) from historical to fine coordinates is `G`. Each method starts at the identical historical point.

- **Pitch** adds `d × (2.215 / 8.64)`, without a rotation.
- **Global linear** solves for a displacement using the linear block of the published transform matrix.
- **Local Jacobian** solves once using the derivative of the entire transform at `x`, including the affine residual and radial terms. A knot with no unique derivative is counted as invalid.
- **Full inverse** uses the [production solver](FIELDMAP_RETURN.md) for `G(x′) − G(x) = d`. Its float32 coordinates must match the archived return from both December placements.

The primary error, `stored`, is the length of `G(float32(x′)) − G(x) − d`. The JSON also reports two related quantities.

* `raw` omits historical rounding. The maximum over 250 controls was 2.32 × 10⁻⁶ fine voxel for the Jacobian and 2.72 × 10⁻¹⁰ for the full inverse.
* `cycle` also rounds the projected fine coordinate and compares it with the stored fine target. Here the pitch ratio **won 2, tied 205 and lost 43** against the full inverse. The linear inverse **won 7, tied 224 and lost 19**. The Jacobian tied on all 250. A continuous inverse need not minimize error after both roundings.

All proposals were finite and in bounds. None lost a moved control to historical rounding or exceeded the 0.003 fine voxel cycle limit. These comparisons do not run the full field acceptance checks on alternative methods. Only the full inverse is used for returns. The [complete results](results/fieldmap/compare.json) include all ten events, failure counts and the number of stored positions matching the full inverse exactly.

## Reproduce offline

Run in an [installed checkout](USAGE.md#install). The archive is verified and extracted temporarily. Only geometry enters the calculation. No scan fetch, CT sampling, desktop app or labels are needed.

```sh
python fieldmap_compare.py --verify
python -m unittest test_fieldmap_compare
python fieldmap_compare.py --output another-comparison.json
```

Verification requires identical counts, digests and structure, with absolute tolerance 10⁻¹¹ for floating-point summaries. The last command requires a new path. Geometry by [Vesuvius Challenge contributors](DATA.md), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Test strokes and numerical comparison by OpenAI Codex agents. [MIT code](LICENSE).
