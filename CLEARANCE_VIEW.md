# Find nearby supervision across PHerc1667 wraps

[Download the offline explorer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/explore.html) · [Open the saved file](results/clearance/explore.html) · [Audit and source replay](GEO_REPLAY.md)

Save **explore.html** and open it locally in a modern browser with JavaScript enabled. The file contains the geometry and summary counts for the historical August-to-September audit. It needs no Python installation, model, server or network connection. It contains no CT images, class values or predictions.

## Start at a documented pair

The opening pair places **w028 row 6359, column 2639** just **56.95 µm** from **w023 row 7320, column 2939**. The first position has both September validation and supervision support. The second has August supervision support. Both are nominal zero-depth positions on scan `20251217075048`.

1. Switch between **XY**, **XZ** and **YZ** to see the same vector from different directions. Each plot uses equal axis scales, adjusts its scale bar to the pair and labels the projected distance. The large number is the full 3D distance. The signed components point from A to B.
2. Expand **XYZ coordinates and phase sensitivity**. Each surface can shift independently by −1, 0 or +1 pooled pixel per axis. The resulting 81 distances for this pair range from 56.95 to 65.03 µm. The range measures sensitivity to that convention. It does not estimate registration error.
3. Use **Locate candidate field**. The containing field starts at row 6272, column 2560. The point is at local row 87, column 79. The unexpanded nearest **control** distance for that field is **57.69 µm**. That figure describes a different measurement from the 56.95 µm between the two interpolated positions.
4. Choose a different documented pair to move the probe and field together. **Pair link** and **Field link** give local bookmarks such as `#pair-w028-w023` and `#field-w028-6272-2560`. The latter identifies the field alone. Bookmarks do not preserve filters.

The targeted search examined 29 August blocks. Within the checked subset, 22,282 w028 positions in nine fields fall within 100 µm of w023 supervision. An unreported pair may simply lie beyond that search. Adjacent layers can be physically close. This audit cannot identify matching marks, shared CT samples or examples used by any particular model. The [separate September-only example](clearance_pair.py) uses different references.

## Inspect a field

**All wraps** includes 167 fields and 1,585,774 supported positions in the list and CSV. The map shows the selected candidate wrap. Its wrap buttons narrow the list accordingly. Use **Reset** to return to the active documented pair and all fields.

- Select a square, use arrow keys on the map or select an address in the list. On a small screen, **Enlarge map** makes larger touch targets and allows horizontal scrolling. Gray cells are excluded by the current filter. Blank space has no audited field. The w031 map labels skipped rows.
- **Find a pooled address** accepts a coordinate anywhere inside an audited 128 × 128 field. It resets the field filters on success. A field count alone cannot identify the individual supported pixels.
- **August references** can include all six surfaces, exclude the candidate’s own surface or isolate a single reference. Both tile and halo columns show the nearest controls for that choice. The nearest surface can change when expanding the footprints. **Inspect the nearest control pairs** shows each pair’s own XYZ projection, integer grid addresses and bounds. The six-reference table always shows the full comparison.
- The exploratory **250 µm screen** uses all six references even when the distance display is filtered. It retains 18 w023 fields, no w028 fields and 16 w031 fields, totaling 419,310 supported positions. It was defined after inspecting the geometry. The retained subset cannot establish independence from training data.

Try **w023** with **Halo controls ≤250 µm**. All six references give 13 fields. **Other wraps only** gives none. On **w031**, **Coincident halo controls** with all six references gives nine fields. These coincidences describe possible context overlap at grid controls. They do not establish shared supervised pixels.

## Units, bounds and exports

All row and column addresses start at zero. Pooled positions use nominal 9.596 µm sampling. A pooled index `i` maps to control coordinate `(i + 0.5) / 5`. The documented pairs use bilinear interpolation on four valid controls. Tile and halo control indices address grid nodes directly. Absolute XYZ triples use scan voxels of 2.399 µm. The display rounds distances to two decimals. Sorting, threshold tests and downloads use the original numeric values.

The tile search covers whole candidate and potentially supervised August blocks, rounded outwards with two extra control nodes per side. The halo search first expands both footprints by 127 pooled pixels on every side. The surface lower bound subtracts a maximum complete-quad box diagonal for each side. The depth lower bound then subtracts two 60-voxel allowances, 287.88 µm in total. Both bounds stop at zero. Zero is inconclusive. Only complete bilinear quads with the stated movement allowances are covered. The screen requires no missing candidate halo controls and a halo depth lower bound strictly above 250 µm for every reference.

**Export fields CSV** follows the current filters and sort order. It includes support, both nearest references and their control coordinates, bounds for each selected pair, the minimum all-reference halo bound and the fixed screen decision. **Export documented pairs CSV** under **Coordinates, evidence and data export** writes all four pairs with their phase ranges and threshold counts. Keep the [source attribution](DATA.md) with exports.

## Rebuild offline

From the release root, use Python 3.10 or newer with the standard library. The builder pins [fields.json](results/clearance/audit/fields.json) and [witnesses.json](results/clearance/audit/witnesses.json), validates the census, checks the 2,004 control distances and four documented distances against XYZ, and verifies all 167 screen decisions. The [full audit](GEO_REPLAY.md) covers source membership, interpolation and reconstruction.

```sh
python clearance_view.py --verify
python -m unittest test_clearance_view
python clearance_view.py --output my-explorer.html
```

The final command requires a new filename. The release includes the HTML template and JavaScript. No remote resources are loaded at build time or when exploring the file.

The Vesuvius Challenge contributors supplied the mapped surfaces and supervision records. The derived geometry, plots and support summaries are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [DATA.md](DATA.md) for full credits and [LICENSE](LICENSE) for the MIT software license. OpenAI Codex agents built and tested this independent research tool. The original data providers have not endorsed it.
