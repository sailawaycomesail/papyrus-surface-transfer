# Compare the same surface in a finer scan

Save [the offline review](results/fine_compare/review.html) and open it in a browser. This 7.1 MB file contains every measured cell on PHerc0343P mesh `20250904233748`.

Try **Largest loss** and **Largest gain** at zero depth with **Smoothed** selected. Click an image to outline the same area across all eight panels. Arrow keys move the outline. The 80 × 80 detail shows 16 finer samples inside one scored footprint. Only the 20 × 20 images enter the scores. **Placement controls** shows what happens if the fine image moves and gives a replay command for that cell.

## How much changed?

The table shows median Pearson correlation with smoothed fine CT at surface depth. The paired column takes the median **after** subtracting the affine score at each site. Historical CT is a calibration check. The four other placements use December CT.

| Sites | Historical | Same XYZ | Z shift | Affine | Profile | Paired change | Profile wins / losses |
|---|---|---|---|---|---|---|---|
| 9 reviewed areas, pilot | .9311 | .1539 | .5842 | .9519 | .9503 | −.00016 | 4 / 5 |
| 96 spatial groups | .8894 | .1014 | .6194 | .9246 | .9293 | +.00374 | 60 / 36 |

The pilot was nearly tied. In the follow-up, 32 changes exceeded +.01, 45 lay within ±.01 and 19 fell below −.01. These bands describe magnitude only. Row bands 2 and 6 favored affine. Omitting any one band gave a paired median between +.00197 and +.00622. Cell (59, 54) lost .06684 and (86, 64) gained .10600. All primary pairs were measurable. None tied.

The fine CT sites were new. The coarse images and corrections were already known. Both scans use geometry derived from the same mesh, so locations share registration errors and tissue structure. **Image agreement cannot identify the correct sheet, validate a stroke or establish the presence of ink.** The [editable fine field](FINE_FIELD.md) and [stroke transfer](FINE_RETURN.md) use another mesh, `20250902170441`, on this fragment.

See [how the sign changes across depths](FINE_SENSITIVITY.md), including a reversal at cell (37, 83).

## Reproduce one cell or all sites

Run from an [installed checkout](USAGE.md#install). These offline checks reconstruct both rosters, verify the supplied scores and check each displayed byte against pinned hashes. They need no CT cache.

```sh
python fine_select.py --verify
python fine_review.py --verify
python -m unittest test_fine_compare test_fine_reader
```

Only `--fetch` requests missing CT. The first example needs 19.1 MB from an empty cache. The second line replays offline. Choose a new output filename for each export.

```sh
python fine_compare.py --cache ct-cache --case b01-01 --fetch --arrays cell.npz
python fine_compare.py --cache ct-cache --case b01-01
```

The NPZ includes `ids`, zero-based `cell_rc`, `depths`, coarse stacks `source`, `identity`, `axial`, `affine`, `profile`, fine stacks `raw`, `blurred`, `detail`, and `zero_stencil`. Stack order is site, depth, row, column. Scan IDs are historical, December, then fine. Add `--details` for per-cell correlations, controls and source hashes in the JSON output. Try `b03-08` for the largest loss or `b05-07` for the largest gain.

The complete runs need about 1.44 GB and 119 MB respectively from empty caches. They remeasure every score and displaced control. The last command reconstructs the page from cached CT. Replace `--verify` with `--out new.html` to save a copy.

```sh
python fine_compare.py --cache ct-cache --case spatial --fetch
python fine_compare.py --cache ct-cache --case pilot --fetch
python fine_review.py --cache ct-cache --verify
```

## Selection and controls

The [selection record](results/fine_compare/selection.json) includes coordinates, source hashes, study lock times and both ordered rosters. The pilot informed the follow-up. The two sets stay separate.

- **Pilot.** In each review box marked aligned, keep cells with all four historical vertices inside the half-open 128³ box. Choose the NW–SE midpoint nearest the recorded patch center (`centre_zyx`). Nine boxes contributed a cell. This favors areas already judged to line up.
- **Follow-up.** Of 12,893 complete cells, 12,103 had all corners inside the convex hull of 186 registration controls. Require each historical midpoint to be at least 64 voxels from every control in Euclidean distance and 128 voxels from every review-box center in maximum-coordinate distance. Here the box center is `origin_zyx + 64` on each axis, which can differ from the pilot reference point. This leaves 8,976 candidates.
- Split row-major order into eight equal-count bands. Within each band sort by column then row and divide into twelve groups as evenly as possible. The [selection code](fine_select.py) orders each group by a fixed salted digest of the atlas index. Choose the first site at least 112 historical voxels from all earlier and pilot midpoints with no shared fine CT chunks. All 96 groups contributed. Count all 523 padded chunks plus 40 pilot chunks as exposed.

Use the NW–SE triangle split, lower face on ties. Sample 20 × 20 centers at −6, −3, 0, +3 and +6 coarse voxels along the normalized cross product of column and row tangents. Scale fine offsets by 8.64 / 2.215. Before trilinear interpolation, smooth the fine scan with a 3D Gaussian of standard deviation (8.64 / 2.215) / √12 fine voxels and radius four. No alignment search. Undefined correlations remain missing. Five-plane means require all five values. Scores precede display rounding. The separate 80 × 80 raw display rounds to seven decimals, then to the nearest even byte on ties.

The [full tables](results/fine_compare/summary.json) include the raw sensitivity check, with 58/96 wins and paired median +.00408. Holding profile at zero depth and shifting smoothed fine by −6 or +6 reduced its median from .9293 to −.0054 or .0220. In the central 12 × 12 area it was .9114 matched and .1396–.3455 with four-sample lateral shifts.

## Sources and credit

[Historical CT](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray) and [December CT](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json) reconstruct the same 8.64 µm acquisition. The [2.215 µm scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) is separate. Its [t2 grid](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250904233748-0_b2/mesh/20250904233748-on-20260304131111-2.215um-t2.tifxyz/meta.json) carries forward the [historical controls](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/segments/20250904233748-0_b2/mesh/20250904233748-on-20250521134555-8.64um.tifxyz/meta.json). See the [TIFF URLs, fine hashes and per-cell scores](results/fine_compare/manifest.json) and [coarse ledger](results/atlas/inputs.json).

To check the reduced metadata, save the [registration](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/transforms/20250521134555-to-20260304131111-r2/fit/transform.json) and [review file](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/transforms/20250521134555-to-20260304131111-r2/holdout.json) as `r2-transform.json` and `r2-holdout.json` in one directory. Run `python fine_select.py --verify --metadata DIR` with that directory.

CT and meshes by the [Vesuvius Challenge and contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents sampled the data, compared the images and built this software. See [credits and data terms](DATA.md) and the [MIT code license](LICENSE).
