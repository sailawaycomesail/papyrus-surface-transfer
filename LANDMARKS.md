# Find a documented location on the December scan

**Start with [the 3.91 MB offline viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/locations.html).** Save the file and open it locally. No installation, account or CT download is required. The first location is box 1. Pick a colored line in the bottom row to mark the same place on the surface above. On a narrow screen, change **View** to compare the historical surface with affine or profile.

[Erwin Nieuwlaar’s PHerc. 343 First Letters project](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e) supplies 18 [location boxes](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/inputs/concat_w047-w048_R5B2_z9500-11000_letter_boxes.json) on a 128 × 336 grid. The historical catalog grid is 133 × 339. Even the orientation differs. Copying indices can take you to another wrap. The boxes record locations used to orient the image. They supply no ink boundaries or readings.

![Historical surface with surviving regions, numbered section centers and failures of the denser screen](results/atlas/locations.png)

## Try three different outcomes

- **Box 5** includes the [offline VC3D example](LOCAL_DEMO.md). All 36 cells inside that 7 × 7 control field pass the corner and center checks. Only 27 pass the denser test. The representative section at 54,153 is a separate location in the same rectangle. The full atlas also has a section at 53,149 near the desktop edit.
- **Box 6** is a warning case. Just three complete cells pass the first screen. The representative cell at 60,179 fails 19 of 400 samples on the displayed triangulation. The viewer retains it. Teal on the box map means all sampled points passed on both triangulations.
- **Boxes 16–18** have historical candidates but none with complete support on the clipped grid. There are no replacement images. A gap provides no evidence that a location is blank.

For each supported box, the anchor is the accepted cell whose estimated raw center lies closest to the rectangle center. We average its NW and SE projections over both reference splits, then measure distance in raw pixels. CT appearance plays no part. The representative can be well away from the true center and can itself fail a dense check. **The 15 boxes with coverage are not 15 confirmed letters.**

## Look up raw X and Y

Run from the repository root with the [project requirements](requirements.txt). The lookup works offline with the bundled derived map. Use the author's original raw coordinates, before any crop or flip. X is the image column and Y is the row. The output gives fractional catalog row and column and absolute XYZ in the two CT reconstructions.

```sh
python landmark_query.py 5 3912.85 971.75 --strict
```

The example returns cell **56,143**, near row 56.4923 and column 143.9708. The historical volume is `20250521140437`. Three different December placements share volume `20261223155043`. Use the same placement and [support mask](LOCAL_GRIDS.md) when inspecting your work. Every coordinate is in voxels at 8.64 µm pitch.

Without `--strict` the command uses the initial geometric screen and returns the two dense failure counts. Adding `--strict` requires all 400 raster positions on both historical triangulations to pass. It refuses 67 more of the probes below, including `python landmark_query.py 1 5416.7444444444 787 --strict`. A refusal gives a reason, exits with code 1 and withholds XYZ. This check still samples a finite set of positions.

The [geometry guide](LANDMARK_MAP.md) explains ambiguity, folds, holes and the inverse checks. The [full cell map](results/landmark/cells.json) uses zero-based **row, column, box**. The same cell can belong to more than one box. [Dense measurements](results/landmark/dense.json) list failures on each split. The 1,097 distinct cells that passed all 800 checks have 1,121 memberships across 15 boxes.

## An address consistency test

We [specified](results/landmark/probes.md) 81 fractional queries inside each of the 18 rectangles. All 1,458 had an interpolable position on the reference mesh. The lookup resolved **385 of 1,458**. In 829 cases the two maps had no common accepted cell, 243 were in unsupported boxes and one lacked an inverse triangle. The optional stricter check retained 318 probes across 14 boxes. The viewer shows the original 81 queries per box, including all refusals.

| Mapping | Returned with reference | Median discrepancy on the same 385 | 95th percentile on those 385 |
|---|---:|---:|---:|
| Copy raw indices | 1,412 | 888.854 voxels | 1,324.543 |
| Global 2D affine fitted to accepted corners | 1,458 | 0.229 | **0.707** |
| Local lookup with initial checks | 385 | **0.226** | 0.713 |

The global 2D affine is a **coordinate comparison** on the historical grid. It has no December support gate and is separate from the 3D registration. The local lookup was closer in 228 of the 385 comparisons, with a slightly worse upper tail. The two agree closely in the center of the distribution. The main reason to use the lookup is to see where a supported local correspondence exists and where the method refuses one.

The error is the larger 3D distance to the two reference diagonals in the historical volume. The worst accepted probe was 1.542 voxels away in box 8. This can exceed the one-voxel check at the corners and center. The two reference surfaces themselves differ there by 0.701 voxel. [All addresses, statuses and errors](results/landmark/probes.json) are available. This tests geometric consistency on related meshes. It provides no independent physical reference or evidence of improved legibility.

## Replay from pinned inputs

The optional first command fetches just the external mesh components, metadata and box coordinates, 524,012 bytes in all, from the pinned author release. Choose a new folder. You can also point `--source` to an existing copy of that checkout.

```sh
python landmark_fetch.py --fetch first-letters
python landmark_fetch.py --verify first-letters
python landmark_map.py --source first-letters --verify
python landmark_dense.py --source first-letters --verify
python landmark_probes.py --source first-letters --verify
python -m unittest test_landmark_lookup test_landmark_map test_landmark_dense
```

To regenerate the 15 linked CT pairs, read the pinned [section ledger](results/landmark/section_inputs.json) through the same checked local CT reader. Only the first call below can fetch missing bytes. The ledger includes approximately 47.2 MB of ranges, with about 18.3 MB additional to the full [atlas](ATLAS.md). The stored [section data](results/landmark/sections.json) let you inspect the viewer without these reads.

```sh
python landmark_sections.py --cache atlas-cache --fetch --verify
python landmark_sections.py --cache atlas-cache --verify
```

The original location work and reference mesh are credited to Erwin Nieuwlaar under the [author’s terms](https://github.com/Nieuwlaar/pherc343-first-letters/blob/e8370f1f88a211166056df62ea6fcfffe4a1063e/README.md#licence). The Vesuvius Challenge and contributors supplied the scans and source geometry. This project projects those locations, estimates coordinates on different meshes, resamples CT and tests ambiguity. Keep the [full data credit](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms with the derived data. [MIT](LICENSE) covers our original software. OpenAI Codex agents performed the analysis and automated verification. No independent human or author approval is implied.
