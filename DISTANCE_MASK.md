# Four ways to screen the same training positions

This PHerc1667 example pairs 5,388,557 potential w023 training positions with 401,932 fixed w028 validation positions. Both come from September support masks. We selected the pair after a separate historical proximity check. The distance threshold is 100 µm.

**Use the included Zarr only to reproduce the specified experiment.** It contains a proposed supervision mask for w023. Keep your original assets intact. This file contains no ink classes, images, reserved labels or checkpoint. A new scan, support mask, sampler, offset or patch geometry requires a new calculation.

| Status map | Test | Training positions retained | Patches close to the reserve |
|---|---|---:|---:|
| Original support, any map > 0 | None | 5,388,557 | 69 of 1,662 |
| `center.tif` | Labeled centers only | 5,364,994 | 68 of 1,661 |
| `context.tif` | Every 128-square shift | 4,977,395 | 0 of 1,537 |
| `lattice.tif` | Every 128-square window on the 64-step grid | 5,025,293 | 0 of 1,555 |
| `origin.tif` | Exact default discovery origins below | 5,150,138 | 0 of 1,593 |

Check the files with `sha256sum --check --quiet SHA256SUMS` after unpacking. Each status TIFF spans 6,345 rows × 23,934 columns with top left at row 1,604 and column 1,330 of the 10,465 × 25,590 w023 canvas. Zero is outside training support, one is retained and two is excluded. No training coordinates in these runs had unresolved geometry. The 21 × 10,465 × 25,590 sparse level 0 of `supervision_mask.zarr` contains `origin.tif == 1` at z = 10 in the full frame. All other positions are zero.

`villa.json` includes all 69 excluded patch origins. The test used Villa 54e1f07a at level 0 with 17 × 128 × 128 patches, overlap setting 0.5, 64-step origins, no validation mask merged into discovery, a zero coverage threshold and separate runs on both supports. The image contributed shape only. The class fixture was all zero. The comparison covers only nominal surface positions in those unshifted windows. Depth, rotation, jitter, future changes to patch finding and actual training are outside this test. Do not use a same-scroll example as evidence for held-out-scroll generalization.

See [method and replay](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.17.0/DISTANCE.md) and the [input hashes](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.17.0/results/clearance/audit/sources.json). Vesuvius Challenge PHerc1667 scan 20251217075048, support and derived maps under CC BY-NC 4.0, [full credits](DATA.md). OpenAI Codex agents prepared and checked the results. No independent human verification or endorsement. Original prose and software use MIT.
