# Follow the papyrus from a surface to a CT section

Save an HTML file and open it locally. Each file works on its own without a server, account or live data connection. If your browser displays the source, save the link as an HTML file before opening it.

| Offline tool | What it contains |
|---|---|
| [18 documented locations · 3.91 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/locations.html) | 15 scroll locations with paired CT views, the three without clipped support and all 1,458 lookup attempts |
| [PHerc0343 scroll · 36.73 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/scroll.html) | All 11,689 complete clipped cells on mesh 20261007213123 and 53 paired section views |
| [PHerc0343P fragment · 37.64 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/fragment.html) | The largest connected component among eight clipped meshes, 12,893 cells on 20250904233748 and 24 paired views |

## What to look for

1. The top row follows the same grid addresses across reconstructions. The square marks the active cell. Each cell contains 20 × 20 surface samples. A dark blue gap means no displayed samples at that address.
2. The bottom row shows native XY sections. Historical and December reconstructions use separate Z planes. Every December candidate shares the same XY window and Z, chosen at the profile center. A surface may cross the section more than once or miss the window. Some intersections in the lower image lie outside the current upper view.
3. **Select a line in the lower image** to mark the same point on the surface. The readout gives fractional row and column plus XYZ on that section. The viewer looks for a visible line within five native pixels. It refuses a competing crossing within half a pixel of the best distance if the surface addresses differ by more than one cell. This is a picking aid on the rounded plot, with no claim that a particular sheet is correct.
4. Use **View** for another placement, **Traces** to see the unobstructed CT and **Contrast** to switch off the common 1.55× gain. On phones the historical view and the selected comparison stay side by side. Select a cell on the map or enter row and column. The XY pair stays at its original section. **Nearest XY section** opens the closest stored pair in grid coordinates. **Reset** returns to the displayed section's center.

## How much of each surface agrees?

These larger regions include previously studied tissue. The [separate 224-site experiment](SHIFT.md) evaluated newly reserved CT blocks. The atlas uses the same fitted methods without another round of selection.

| Region | Historical area | Median cell correlation, Z / affine / profile | Profile beats affine |
|---|---:|---:|---:|
| Scroll | 336.69 mm² | 0.847 / 0.937 / 0.954 | 9,194 / 11,689 |
| Fragment | 386.04 mm² | 0.712 / 0.936 / 0.948 | 9,998 / 12,850 |

The comparison requires variable intensity in all five views. The fragment has 43 cells outside this intersection. Removing every cell with a zero sample in any view gives 9,193 wins in 11,687 scroll cells and 9,963 in 12,783 fragment cells. Neighboring cells share structure. An improved correlation does not prove correct layer identity or better reading.

**Scroll.** To see a reversal, select the largest loss at 104,323. Affine reaches 0.8005 there and the profile falls to 0.6291. At 37,115 the corresponding values are 0.2266 and 0.8834.

![PHerc0343 historical surface and three December placements above the corresponding XY sections](results/atlas/scroll.png)

**Fragment.** This is a separate acquisition. The atlas covers one component on another mesh from the [small desktop example](LOCAL_DEMO.md). Try 72,42 for the largest loss to affine and 111,109 for the largest gain.

![PHerc0343P historical surface and three December placements above the corresponding XY sections](results/atlas/fragment.png)

Both figures use the regular section location with the most available cells in a 25 × 25 neighborhood, with the first listed winning ties. We chose the locations by geometry. Each upper crop covers 500 × 500 samples. Lines show intersections with the 148 × 148 section window. The images share a fixed display gain. The smaller r values above each image are correlations in the central cell. The figures are resized for presentation. The HTML stores the original rounded samples and native plane bytes.

## Reproduce the evidence

[Read the rendering and scoring guide](ATLAS_RENDER.md) for the five depths, precise masks, hashes and a full CT replay. [Look up the documented scroll locations](LANDMARKS.md) for input versions, geometric tests, ambiguous cases and the additional section replay. To rebuild the pages from the local release data, use the [installed checkout](USAGE.md#install).

```sh
python atlas_verify.py
python atlas_page.py --verify
python atlas_page.py --output new-pages
python atlas_figure.py --verify
```

Figure reproduction uses the same three pinned DejaVu fonts as [the registration chart](shift_figure.py) and the project's Pillow environment. The location overview averages 5 × 5 historical intensities per display pixel before applying the same gain. Overlays distinguish supported and flagged cells. Neither the lookup nor the comparisons require a model checkpoint.

Original scans and segmentation come from the [Vesuvius Challenge and contributors](https://scrollprize.org/data). The location examples also credit [Erwin Nieuwlaar](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e). Keep [data attribution](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms with all scan derivatives. Original software uses [MIT](LICENSE). OpenAI Codex agents implemented and tested the viewer without independent human verification.
