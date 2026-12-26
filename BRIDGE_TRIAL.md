# Can one render recover the expected depth order?

**24 correct decisions, 0 wrong, 8 abstentions** in 32 new fields of PHerc0009B. Always reading forward would have been correct in 16 and wrong in 16 under the deliberately balanced file ordering. Both methods used the same transferred surface. We are measuring recovery of a known order, not a new registration or an ink reading.

[Run the matcher](BRIDGE.md) · [All input addresses](results/bridge/protocol.json) · [Decisions and source hashes](results/bridge/trial.json) · [Download the candidate and reference pages · 21.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/pairs.npz)

![All 32 orders and outcomes plus the first successful example of each sign and the two abstentions with nonempty references](results/bridge/trial.png)

## What was new

We developed the check using three fields on [PHerc0841](BRIDGE.md). For the test, we returned to an [existing PHerc0009B registration](NINE_GRID.md) on a different physical scroll. The segment and its row-cross-column depth convention were already known. The new test uses spatially separated fields, without ink labels, on that same segment.

Before requesting CT for these addresses, we [committed the rule, field list and tests locally](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/f801f98ca206cdb644b02e8a893359a537eeec9e). The [freeze](results/bridge/freeze.json) covers 71 inputs. We published the checkpoint with the release. It has no independent timestamp. We did not replace fields or adjust thresholds after the test.

The [geometry-only selection](bridge_protocol.py) used the registered grid and a complete three-control halo, separated fields from 78 earlier study sites and three pilots, and excluded boxes sharing donor cubes with that earlier study. From 1,327 eligible origins we took 32 by repeatedly maximizing the nearest distance to any earlier or chosen site. The resulting origins were at least 640 pixels apart in the maximum of row and column distances. Their donor boxes use 1,481 distinct cubes with no sharing between fields. These patches on one surface cannot be treated as independent scrolls.

The official CPU renderer used its default bicubic surface interpolation and one 82-slice render per field. A deterministic assignment turned the normal flip on for 16 fields and off for 16. The matcher saw only page intensities and the depth plan. The evaluator compared its decision to the expected order from the assigned flag and known reference convention. This simulates mixed file orders. It says nothing about their frequency in practice. A trusted record of the surface convention and render settings may already determine the correct order.

## Decisions

| Reference and outcome | Fields |
|---|---:|
| Forward chosen correctly | 12 |
| Reverse chosen correctly | 12 |
| Wrong order chosen | 0 |
| Declined, no reference contrast | 6 |
| Declined, weak depth match | 1 |
| Declined, ambiguous direction | 1 |

The first rendering pass stopped at field 02 because the public reference returned HTTP 404. We added [sparse input handling](bridge_sparse.py) after that failure. The pinned Zarr header declares an unsigned byte fill value of zero. We applied that fill only to keys confirmed absent by both GET and HEAD, recording them as null in [the reference inventory](results/bridge/references.json). The two fresh fetches agreed. All six absent references were in column 128 and yielded no decision. Five of those six also had blank donor renders. A missing local cache file for a present object is an error.

Among 26 fields with nonconstant references, the tool recovered the order on 24 and declined two. Always taking increasing indices would give 14 correct on those 26. Field 28 at (5888, 4096) had best profile score 0.368. Field 31 at (640, 4096) had a gap of only 0.081. **These were left unaligned.**

On the 24 accepted fields only, median whole-stack Pearson correlation with the fine reference went from 0.704 to 0.897. Twelve kept the same pages and twelve improved. This is descriptive agreement with an input used to make the decision. It is not independent evidence of better registration.

## How the decision works

For each candidate direction, subtract each pixel’s mean over depth and take the normalized dot product of the two resulting stacks. This emphasizes changes as the ray moves through the sheet. Separately compare four-pixel differences in rows and columns using another normalized dot product, requiring both endpoints of each difference to be valid.

The [rule](bridge_depth.py) requires at least 64 supported rays and 64 lateral pairs, nonzero contrast, a winning profile score of at least 0.50, a profile margin of at least 0.20 and a lateral score of at least 0.20 for the winner. These are conservative working thresholds. They are not confidence probabilities.

| Preselected control | Pairs | With contrast | Accepted |
|---|---:|---:|---:|
| Next field’s reference, cyclically | 32 | 23 | 0 |
| Reference shifted 16 columns, common rectangle only | 32 | 26 | 0 |
| Average of a reference and its depth reversal | 32 | 26 | 0 |

All 96 controls were declined. Of these, 21 lacked contrast in at least one input. The controls reuse the same fields and do not give a population false-positive rate.

## A deliberate failure test

After scoring, we [shifted each nonconstant reference](bridge_stress.py) along both axes, in both directions. Each shift uses the common rectangle without wrapping. No thresholds changed.

| Lateral offset | Comparisons with a direction selected, of 104 |
|---|---:|
| 1 pixel | 95 |
| 2 pixels | 88 |
| 4 pixels | 2 |
| 8 pixels | 0 |
| 16 pixels | 0 |

The accepted orders still agreed with the known sign. **They did not detect most small spatial errors.** [Per-shift decisions](results/bridge/stress.json) show why a selected order cannot certify precise registration.

## Replay the numbers

In a full checkout with NumPy, run `python bridge_pairs.py`. The [compressed arrays](results/bridge/pairs.npz) retain the exact 21 forward, 21 reverse and 21 reference pages for each field. These 42 candidate pages are sufficient for the decision. The other 40 render pages are omitted. The script checks array hashes, replays each comparison and verifies the selected pixels against the full render receipts. Run `python bridge_stress.py` for the later shift test.

For the native renderer, original data and complete address replay, see [BRIDGE_REPLAY.md](BRIDGE_REPLAY.md). The script uses 2.401 µm fine planes and 8.64 µm donor voxels here. The PHerc0841 voxel size would be wrong for these fields.

Data and derivatives are [CC BY-NC 4.0](DATA.md). OpenAI Codex agents performed the research, implementation and automated tests.
