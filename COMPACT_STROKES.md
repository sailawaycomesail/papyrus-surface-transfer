# What changed after sixteen real VC3D edits?

**Three of 200 edited controls landed at slightly different fine-grid coordinates after storage.** Each difference was below 0.000489 fine voxel. In the five native slices rendered after editing, 148 of 3,893,760 corresponding samples differed by one gray level. Keep the crop origin with its project and use its matching edit. The two approaches are not bit-identical.

![Eight pairs of compact native XY and before and after surfaces with signed changes and the locations of differences](results/compact/strokes.png)

The first four columns show the compact crop. Each XY image covers 49 × 49 native voxels at the nearest original center, with a 13-voxel square marked. The two surface columns use zero offset. For the fourth column subtract the original surface from the edited surface. The last column instead compares **the two edited crops** at zero offset. The enlarged dots mark different pixels. This column does not plot the full five-slice stack.

## How we tested the application

The [eight-site study](COMPACT_TRIAL.md) chose one low-cost improvement on each PHerc0343P segment without opening the selected scan blocks. The sites were deliberately chosen to save data. We then ran the same engineering check at **every** selected site. For each one we built fresh centered and compact projects from the same reconstruction, with exactly equal original world coordinates. The eight pairs use the same 168 source blocks as that study. These are repeated measurements on those fields.

The first site started with the centered crop and we alternated the starting order thereafter. On each project the [tested Linux VC3D application](FIELD_DESKTOP.md) targeted local row 2, column 2 with no recorded hover offset. The driver requested 48 positive pushes with one acknowledged start and stop per push. It saved, reopened and exported the surface. We verified each closed working store against its corresponding complete export. Every edit moved all 25 controls. We checked the surrounding parent geometry and returned each edit to the fine, historical and December volumes with both placement choices.

| Across eight sites | Differing points or pixels | Largest absolute difference |
|---|---:|---:|
| Initial absolute control positions | 0 / 200 | 0 |
| Saved local controls translated to original coordinates in float64 | 12 / 200 | 0.000134 fine voxel |
| Fine controls stored in the full grid | 3 / 200 | 0.000489 fine voxel |
| Historical controls stored in the full grid | 2 / 200 | 0.000123 historical voxel |
| December controls, each of the two placements | 2 / 200 | 0.000123 December voxel |
| VC3D renderer, five slices before the edit | 82 / 3,893,760 | 1 gray level |
| VC3D renderer, five slices after the edit | 148 / 3,893,760 | 1 gray level |
| VC3D renderer, zero offset after the edit | 22 / 778,752 | 1 gray level |
| Portable renderer, zero offset before the edit | 0 / 778,752 | 0 |
| Portable renderer, zero offset after the edit | 17 / 778,752 | 1 gray level |

All 12 differences in rebased local controls lay along the axis of the crop shift. Subtracting the before stack from the after stack in a signed data type gave 230 differing samples between the two stroke effects, all by one level. The answer to “did this pixel change at all?” differed at 18 samples across the five planes, three on the middle plane. The comparison uses the same array index in both crops.

Coordinate differences use Euclidean distance, rounded upward in the table. Zero-offset rows are subsets or separate renderings of the same surfaces. Do not add them to the five-slice counts. The five planes are at −51.84, −25.92, 0, +25.92 and +51.84 µm. When converting through the other grids the greatest numerical round-trip residual was below 0.002014 fine voxel. That check measures numerical consistency. Neither the pushed geometry nor either December placement is expert ground truth. This study contains no ink labels or reading claim.

The [earlier two-crop demonstration](COMPACT_VIEW.md) holds the exact geometry fixed while varying the crop. It shows that native renderings can differ even then. Here there was one actual edit per crop per site. We cannot tell how much of the small difference between edits reflects repetition, local coordinates or other application behavior.

## Replay from the release

From an [installed checkout](USAGE.md#install) the following checks need no network or desktop application.

```sh
python compact_strokes.py --verify
python compact_plate.py --verify
python compact_plate.py --short --verify
```

[The archive](results/compact/strokes.zip) contains the original field manifests, two complete saved TIFXYZ exports per site and the following unsigned byte arrays inside each segment and mode directory. No object store or user profile is required. Interpret each in C order.

- `stock.u8` has shape (2, 5, 312, 312) in before/after, depth, row and column order. `portable.u8` has shape (2, 312, 312) at zero depth.
- `center.u8` has shape (49, 49) in native YX order. The stored cut is centered on the nearest original grid point in local coordinates.
- `measurement.json` records project and output hashes, the pinned application, hover direction and the saved-store comparison. The default check uses the recorded driver actions and store comparisons. It independently reads the archived exported XYZ, reapplies the edit checks, rebuilds both placements, verifies all returned grid hashes and measures all stored image differences against the [report](results/compact/strokes.json). It does not operate the interactive editor.

For a full offline replay from the [source cache](COMPACT_TRIAL.md#replay-the-comparison), run the first command below. Add the verified [AppImage](FIELD_DESKTOP.md) to recompute all 160 native slices from the source bytes and the archived edits. The renderer runs on disposable copies. It cannot replay human judgment or prove that a candidate follows papyrus. Platform and library differences can affect exact floating-point and image comparisons.

```sh
python compact_strokes.py --verify --cache fine-cache
python compact_strokes.py --verify --cache fine-cache --appimage /path/to/VC3D.AppImage
```

The [Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied the scans and surfaces under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep [the source credits](DATA.md). OpenAI Codex agents chose the fields, issued the automated edits and prepared the measurements, software and figures. Original code and text use the MIT license.
