# Release history

## [2.0.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.0.0) · 25 December 2026

- Added an offline TIFXYZ converter for 13 reconstruction pairs and packaged [94 selected grids on five scrolls](USAGE.md). The [conservative export](COVERAGE.md) retains 6,586,167 supported vertices.
- Compared the [ten previously registered pairs](EXPANSION.md) against published transforms at 540 held-out CT landmarks. Added [3,760 planned sites](VALIDATION.md) across the grids and retained failures, including two large disagreements on PHerc1447.
- Added [large surface and XY comparisons](DEMO.md), an offline viewer and automated readback with Villa's native CPU code.
- Matched the original [PHerc0139 label canvases](LABELS.md) to five historical grid versions. Provided masks, 40 paired crops, held-out models and an [ink prediction experiment](INK.md). The tested classifier showed no ink detection improvement.
- Retained the initial affine transfers and baseline studies for comparison. The selected archives are separate from the original grids.

## [Initial public release](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/14182b0b7d20cced9ea27064f4558d52b8823d51) · 25 December 2026

Transferred 75 grids on three scan pairs. Included six affine transform files, training and test landmarks, smooth-fit experiments, mesh checks and support masks. See the [original method](AFFINE.md) and [source credits](DATA.md).
