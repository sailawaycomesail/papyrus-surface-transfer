# Are two patches looking at nearby papyrus?

Two representations of a scroll can have different names and distant image coordinates yet come very close in the scan. **On PHerc1667, screening only the supervised positions missed 68 of 69 close training patches.** We built a tool that checks the patch footprints in the shared scan and writes a new supervision mask. The comparison below uses the actual patch list from one Villa configuration.

[Try a real crop on CPU · 1.08 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/mask-kit.zip) · [Get the four full maps and Villa mask · 394 kB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023-mask.zip) · [Run on your own data](DISTANCE.md)

![Four filters on the same w023 crop. Center screening leaves 68 close patches. The Villa-specific filter keeps all 1,593 other patches.](results/clearance/distance.png)

## Try the spatial check

1. [Save the offline inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/explore.html) and open it in a browser. Switch between **XY**, **XZ** and **YZ**. The starting pair is 56.95 µm apart under our projection. The points have very different row and column addresses on w028 and w023.
2. [Inspect the other fields](CLEARANCE_VIEW.md). Check the measured pairs separately from the conservative tile bounds. The inspector covers 167 fields on three surfaces against six historical references. Download the filtered table to examine possible problems with your own split.
3. [Unpack the CPU example](DISTANCE_EXAMPLE.md) and reproduce the mask on a targeted crop. For an existing project, start with a fresh copy of your training support, preserve the reserve and run the [distance tool](DISTANCE.md). A model and ink values are unnecessary.

## What each comparison can tell us

| Question | Inputs | Finding |
|---|---|---|
| Could another surface be close to a validation position? | September masks against earlier August supervision evidence on six surfaces | A same-surface screen passed all 167 fields. A targeted cross-surface check found a pair 56.95 µm apart. [Recheck the evidence](GEO_REPLAY.md). |
| How much supervision would a new split retain? | September w023 training candidates and w028 reserve, chosen because of that pair | With 128-square windows on a 64-pixel step, the Villa-specific rule removes 238,419 of 5,388,557 positions and keeps 95.6%. All 121 reserve windows remain fixed. [Compare the rules](DISTANCE.md). |
| Did a different detector view choice help? | A separate prediction experiment on **w023 validation**, fixed before this project accessed its ink classes | Diagonal improved pooled average precision by 0.00133 over Mirror. It lost in 12 of the 22 fields containing both classes and reduced precision in the top tenth. [See all five methods](W023.md). |

The second comparison describes a possible training split. We did not retrain a model or use the new mask to produce the third comparison. The score experiment uses public annotations and a pre-existing model whose exact training examples are unknown. It cannot establish independent generalization. The geometry work on w028 and w031 used only support and coordinates. Their ink classes remain outside this study.

## What “close” means here

For each discovered training patch, ask whether **any** nominal surface position in it comes within 100 µm of any position in a discovered reserve patch, including unlabeled context. This is a chosen screening distance. Adjacent sheets could easily be close. There is no inference of shared ink, the same physical sheet, actual training exposure or improved recognition. The checks omit CT depth, interpolation within the volume, augmentation and registration error. Keep scroll-level separation and any stricter validation requirements.

[Download the w023 field atlas](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023/review.html) to see where the scores differ, or [regrade all 589,349 positions](W023_REPLAY.md). The field atlas includes graded marks. The spatial inspector contains no ink values.

Vesuvius Challenge scan and support derivatives retain [CC BY-NC 4.0 and the original credits](DATA.md). See the [source ledger](results/clearance/audit/sources.json) and [w023 record](results/clearance/w023/record.json). OpenAI Codex agents did the work and automation checks. No independent human verification or endorsement. Original software and explanatory text are [MIT](LICENSE).
