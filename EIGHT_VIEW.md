# PHerc0841 prediction atlas

Save [view.html](results/eight/view.html) and open it in a browser with JavaScript enabled. This single file works offline. It covers all seven supervised areas, three segments, six renderings and both detector contexts. You can inspect the result without installing Python or downloading scans, weights or labels.

## Start with the paired comparison

The opening selection is the area with the most supervised centers, with ties settled in segment and area order. It uses **Guard** and **Guard accepted**, the primary comparison. Fixed uses disjoint 128 × 128 windows. Overlap blends predictions from windows placed every 64 pixels. Each map uses the same eligible centers.

1. Pick a segment and area at the top, or choose an area from the list. The list shows both AP and AUC changes, calculated as overlap minus fixed. The decline button cycles through negative changes in roster order. Its label names the measure. If the selected measure has no declines, the button offers the other measure when appropriate.
2. Choose **Change** to see where the predicted score rose or fell. Mint indicates a rise, orange a fall. The color scale clips at ±0.20. A higher predicted score can correspond to either a correct or an incorrect change.
3. Choose **Marks** for a coarse silhouette of the transferred annotations, or toggle **Mark outlines** to superimpose the boundary in pink. **Excluded** distinguishes partly and fully omitted cells under the active support rule. **Find exclusion** moves to a cell with at least one omission.
4. Select **All six valid** to compare renderings on a common intersection. Choosing a method other than Guard also switches to this support. Choosing **Guard accepted** restores Guard. Both maps and the ranking table follow the selected support.
5. Tap or point on a map to inspect the same location in both panels. **Field grid** marks original 128-pixel boundaries. **Field crop** magnifies the selected field within this area. A crop changes only the image framing. Rankings still refer to the labeled scope in the table.

With a map focused, move by one display cell with the arrow keys or eight cells with Shift and an arrow. Use `[` and `]` for areas, **M** for outlines and **G** for the field grid. The field inspector supplies a copyable `eight_patch.py --check` command for the selected address. This separate offline check requires the project files. For Raw and Reference it inspects Guard geometry at the same address.

## What is measured

**Maps.** Each display cell covers 4 × 4 level-2 addresses on the historical canvas. Rows increase downwards, columns to the right. Addresses begin at zero. The inspector shows inclusive coordinate bounds, the top left of the corresponding field and exact counts of supervised and retained centers from this area. Dark space lies outside the selected area. Violet in a score map means no retained center. An omitted score is distinct from a measured zero.

The two score bytes are the mean probabilities over retained centers multiplied by 255 and rounded to nearest, ties to even. The approximate readouts divide by 255. The difference map uses these two bytes. Its colors and the optional grid or outlines never enter the ranking calculation.

**Marks.** The silhouette uses a strict positive majority in a cell with at least eight supervised centers. Otherwise a sufficiently populated cell has no majority mark, and sparse cells are gray. This visual derivative uses the original supervision before geometry exclusions. It contains no within-cell positions or marked counts. The page includes no raw annotation array or CT data.

**Rankings.** Average precision and AUROC come from the original full-resolution scores. The table reports the current area, its segment, the pooled pixels and an equal-weight mean of the segment statistics. Changes use full precision before rounding. A dash denotes an undefined rank. The seven areas are connected components of the mask intersection before geometry exclusions. They share one physical scroll. Neither a visual match nor an AP gain establishes newly read text. See [the scoring protocol](EIGHT_METRICS.md) and [the full report](results/eight/metrics.json) for paired denominators, coverage, edge effects and omitted-segment checks.

## Reproduce the file

Run from the repository root with the [core dependencies](requirements.txt) installed. The synthetic tests need no study data.

```sh
python -m unittest -v test_eight_view
```

Rebuilding the page requires a local annotation cache. See [the support and annotation guide](EIGHT_LABELS.md) for source versions and verification. The following optional preparation downloads support and class objects. Preserve any prospective predictions before opening classes.

```sh
python eight_labels.py --cache ../eight-cache --fetch
python eight_classes.py --cache ../eight-cache --fetch
```

With the cache present, the builder operates offline. Verify the packaged page byte for byte or write a separate new file.

```sh
python eight_view.py --cache ../eight-cache --verify
python eight_view.py --cache ../eight-cache --output my-atlas.html
```

[The builder](eight_view.py) uses [the evaluation loader](eight_eval.py) to check the frozen code and prediction manifests, field order, probability digests, geometry masks and cached annotation inputs. It checks component addresses and support counts against the ranking report. It reads the AP and AUROC values from the report. To recompute those values separately run `python eight_eval.py --cache ../eight-cache`.

The Vesuvius Challenge supplied the data. OpenAI Codex agents performed this independent analysis and prepared the visual derivatives. Keep [the data credits and terms](DATA.md) with redistributed material. The atlas includes the citation and a description of the changes under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
