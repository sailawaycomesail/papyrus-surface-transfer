# Paired layer trial · comparison plan

**Question** — On spatially separated patches of real render texture, how often does the local map in Villa `54e1f07ad8097953035351f4b1db834ee1d59c99` help beyond one global affine fit? Earlier PHerc0009B results motivate the test. The transfer algorithm belongs to Villa. No new parameter estimation from image values, reading, annotation transfer or classifier test is planned.

## Split and selection

Inventory the remaining 15 ambiguous render pairs using catalog and header data plus both meshes. Exclude PHerc1667 segments `20251208130119` and `20251223230000` from image access to preserve earlier reserves. PHerc0500P2 is development because we have already seen its original surface volume. Keep PHerc1667 `20240304141531` and `20240304144031` as a separate two-pair check, subject to the exposure screen. Other pairs are a survey. Prior work exists on these scrolls. No claim of anatomically independent tissue or of external preregistration.

Use level 2 for every pair. Consider complete replacement chunks with 128 × 128 lateral samples. Divide rows into four equal-count bands and columns into two using integer bin `floor(index * bins / count)` along each axis. In each of the eight strata, consider chunks in ascending SHA-256 order of the ASCII string `paired-v1/SEGMENT/ROW/COLUMN` with zero-based decimal chunk indices. Keep the first eligible chunk. Record empty strata, exclusion reasons and failed results. Do not refill a stratum after observing image bytes.

Require all 64 × 64 central positions to have four accepted Villa controls and all source interpolation neighborhoods to be inside complete original chunks. Reject any trial chunk touching a recorded exposure or the one-chunk lateral halo around those exposures, except on the declared development pair. Apply the separate reserve screen to all original and replacement input chunks before any fetch. Leave a pair or stratum unopened if bounds cannot be verified. Record the roster and predicted grids before opening new images. Score the two-pair check last with the same frozen rules.

## Geometry and images

The historical render is the source. The `-t2` render is the target. Convert target level-2 index `i` to full edge coordinate `4 * (i + 0.5)`. Evaluate at target stored-count divided by full-count, interpolate the source UVs bilinearly, multiply by source full-count divided by stored-count, then divide by four and subtract 0.5. Use full extents, not rounded pyramid sizes. No label offset, flooring or seam fill. Compare identity, proportional full-canvas resizing, one median two-axis translation, least-squares affine with intercept, and Villa's local field. Both global fits use the same set of all valid mapped control vertices. Keep all methods fixed across strata.

Read complete depth stacks for required public chunks. A missing or corrupt required chunk fails the planned window. Average all planes at each position. Apply bilinear sampling on that mean, including neighboring chunks where needed. Exclude zero-depth-sum locations and any old-image bilinear footprint containing one, across all five methods in common. Require 3,072 of 4,096 common pixels and nonconstant images for all scores. For the primary view subtract a reflected Gaussian smooth with sigma 3 level-2 pixels on each sampled 64 × 64 window, normalized by the smoothed support mask. Also report the unfiltered mean view. This order gives all inputs the same filter after sampling. It differs from filtering entire chunks before sampling in the earlier single-pair example.

## Reporting

For each view compute Pearson correlation on common support. Primary contrast is paired local minus affine detail correlation. Report wins, ties, losses, failures, median correlations and median paired gains by pair and group. Preserve contrary results even if simple methods work better. Report the full roster and the cost in required chunks. Show the earliest scored stratum and weakest local-minus-affine result on each scroll. Do not treat windows or pixels as independent trials. Digest agreement checks calculations. Texture agreement can hide depth errors and cannot establish a particular sheet, correct label placement, ink detection or reading.

Prepared with OpenAI Codex. Vesuvius Challenge and contributors supplied the inputs under CC BY-NC 4.0.
