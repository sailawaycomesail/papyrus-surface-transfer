# Which four views should I run in Villa?

[Inspect PHerc1667 offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.15.0/results/native/context.html) · [Compare two TIFFs](NATIVE_VIEW.md) · [Regrade or reproduce](NATIVE_REPLAY.md) · [Set up Villa](NATIVE_SETUP.md)

**Keep the mirror setting as a reference. Test the alternative on more than one local area.** On PHerc1667 the alternative gained average precision in both areas but lost in two thirds of the fields with both classes. On PHerc0009B it gained in two areas yet lost overall. A result pooled across a whole segment can hide a local failure.

The stock [Villa command](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py) offers `--tta-mirror`. Each window gets four views, the original, two axial flips and their combination. The [optional patch](VILLA_XY.md) adds `--tta-xy weave`. It rotates that group by a quarter turn on alternate windows in both directions. Overlap then brings both groups to the same location. We kept the detector, CT, window positions, blend and number of views identical within each pair.

![Five matched regions with mirror and weave scores, differences and published annotations](results/native/compare.png)

## What changed on the two scrolls

We read the actual 8-bit score TIFFs on the same annotated positions as the earlier studies. Higher average precision (AP) means marks tended to rank nearer the top of the score list. Each pooled value uses all eligible positions together. It is sensitive to the order of scores **between** regions. Averaging field or region values answers a different question.

| Surface and area | Eligible | Marked | Mirror AP | Weave AP | Change |
|---|---:|---:|---:|---:|---:|
| **PHerc1667 w029** | **380,810** | **86,674** | **0.8141** | **0.8267** | **+0.0126** |
| Area 1 | 145,834 | 41,649 | 0.9056 | 0.9092 | +0.0036 |
| Area 2 | 234,976 | 45,025 | 0.7181 | 0.7513 | +0.0332 |
| **PHerc0009B 20250919125754** | **785,607** | **177,252** | **0.8332** | **0.8309** | **−0.0023** |
| Area 1 | 205,852 | 68,525 | 0.7696 | 0.7820 | +0.0123 |
| Area 2 | 309,331 | 56,833 | 0.7854 | 0.8071 | +0.0217 |
| Area 3 | 270,424 | 51,894 | 0.9407 | 0.9215 | −0.0191 |

Changes are computed before rounding. Pooled AUROC went from 0.9201 to 0.9280 on PHerc1667 and from 0.9284 to 0.9262 on PHerc0009B. Even the metrics can disagree locally. In PHerc1667 Area 1, AUROC fell from 0.9543 to 0.9520 while AP rose.

- **PHerc1667** — Weave won AP in 7 fields and lost in 14. There were 21 single-class fields. [Inspect all 42](results/native/context.html) or [check each score](results/native/metrics.json).
- **PHerc0009B** — Weave won in 19 fields and lost in 18. There were 41 single-class fields. [All 78 field results](results/native/transfer/metrics.json) include the origin of each 128 × 128 field in surface coordinates.

Single-class fields have no within-field comparison. Their eligible positions still count in the area and pooled rankings. Adjacent positions and overlapping windows are highly correlated.

## Was the original loss at the boundary caused by too little CT?

The [earlier comparison](W029.md) used a window only if the original fields supplied all four quadrants. A position near a gap sometimes received fewer than four overlapping windows. We repeated the test using complete rectangular stacks. The extra tiles come from the real scan. They add context and **no new evaluation positions**. We converted the earlier scores to 8 bits before comparing them with the native TIFFs.

| Subset | Eligible | Earlier mirror → weave AP | Native mirror → weave AP |
|---|---:|---:|---:|
| PHerc1667, all | 380,810 | 0.8165 → 0.8291 | 0.8141 → 0.8267 |
| PHerc1667, originally limited | 35,220 | 0.9992 → 0.9044 | 0.9992 → 0.9051 |
| PHerc0009B, all | 785,607 | 0.8329 → 0.8308 | 0.8332 → 0.8309 |
| PHerc0009B, gained windows | 32,767 | 0.6397 → 0.6013 | 0.6421 → 0.5949 |

**The PHerc1667 loss persisted.** We added four missing tiles and a border of 48 more. All 380,810 eligible positions now receive four overlapping windows. The 35,220 originally limited positions contain just 938 marks. Their AP deficit changed little, from 0.0948 to 0.0942. The added CT offers little support for missing neighbors as the sole explanation. In the [offline inspector](NATIVE_VIEW.md), select **Originally 1–3** to see the affected positions.

**PHerc0009B uses a different boundary.** We filled 11 gaps in the [December transfer](results/native/transfer/context.json) without adding an outer border. Of 81,823 previously limited positions, 32,767 reached four windows and 49,056 remain limited. Even among the 752,840 eligible positions with unchanged coverage, mirror retained a small advantage, 0.8398 to 0.8386. The third rectangle had no gaps and no new input windows.

| Study | Original windows | Native windows | Native model evaluations per method |
|---|---:|---:|---:|
| PHerc1667 | 130 | 226 | 904 |
| PHerc0009B | 249 | 293 | 1,172 |

Adding CT raises the cost of **both** schedules. View counts measure model evaluations. They do not measure elapsed time. The CPU replay includes the native Zarr reader, depth selection, normalization, model, overlap blend, region cropping and tiled LZW writer. We loaded a verified numerical reconstruction of the public weights. [Reproduction notes](NATIVE_REPLAY.md) detail the conversion and the differences between runs.

## Limits and credit

This is a retrospective check on two previously scored surfaces. The detector developers monitored w029. The comparisons use released annotations and provide no independent reading of new text. We tested local flat inference only. The patch remains optional, with no upstream endorsement or adoption claimed.

Credit the [Vesuvius Challenge contributors](https://scrollprize.org/data#how-to-cite), [Villa developers](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) and [9 µm detector authors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1). The CT crops, transferred samples, scores, annotation displays and derived illustrations follow [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep [DATA.md](DATA.md) and this description of changes with the data. Original code is [MIT licensed](LICENSE). OpenAI Codex agents performed the research, implementation and automated checks.
