# Check a detector response against the papyrus

Start with the [two-field reader · 2.91 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/pocket.html) or [all six fields · 44.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/reader.html). Save the file with its `.html` extension and open it locally in a browser with JavaScript enabled. If a preview shows source text, use **Save link as**. Neither page needs a server, an account or an installed model.

## Try the edge of PHerc0814

1. Pick **PHerc0814** at row 1920, column 640. The dashed tile grid and the gray hatching have different meanings. **128 grid** shows detector window boundaries. Hatching marks a gap in the data.
2. Enter row **1952** and column **672** and press **Go**. Select **Registration**. The left image keeps the earlier grid on the December scan. The right image follows the transferred sheet. Choose **Earlier CT** on the left to see the reference. Use **Plane 10** for a matched depth comparison.
3. Select **See the nearest XY slice**. Here the selected point is exactly one of the fixed sites. Switch **Smooth** and **Axial** off and on while looking at the same physical CT slice. No orange **Unchanged** trace crosses this view. The section only covers this field at one scanner Z.
4. Return to **CT and score**. Move the slider, or tap a depth strip to follow the surface through the scan. Look for structure that persists across depths. Use **Tile edges** to see how an isolated prediction changes when neighboring windows contribute. A high response alone cannot identify writing.
5. **Save point** records the coordinates and measurements for this tab. Use **CSV** before closing. Choose **32 × 32 at point**, check the bounds and **Download ZIP** to continue the inspection in Villa.

The small reader also has PHerc0139 at row 960, column 1984. The [full field list](READER_METHODS.md#results) includes two 512 × 512 areas. When zoomed in, drag to pan or focus a map and move with the arrow keys. Hold Shift for eight-pixel steps. **Fit** restores the field.

![Matched surface views and physical CT sections on two papyri. Orange shows the original grid in the December volume and cyan shows the smooth transfer.](results/reader/registration.png)

## Which point am I seeing?

The main views share a zero-based annotation row and column. **XYZ** locates that surface point in the named December volume, in voxels. Plane 10 lies **1.1995 µm along the signed normal** from the point. The strips show all 21 planes across a row or column. Their vertical scale is exaggerated. Earlier, unchanged and axial CT are fixed at plane 10. Only the transferred CT follows the slider. Scores use 17 planes and stay fixed as you inspect depth.

**Physical XY slice** is a native 161 × 161 scan section at the nearest available preset site. Read the site coordinates before interpreting it. Use **Go to site** to move the surface selection there. X increases rightward and Y downward. The three overlays intersect the very same scanner slice. They may show several crossings or none. [How the slices were made](READER_METHODS.md#physical-sections).

## Reopen a crop

Extract the ZIP into a new folder. Read `map.json` for the volume ID, pooled origin, dimensions, depth offsets and detector settings. Open the `.tifxyz` folder on **that December volume** with a compatible Villa reader. Each dense grid point is one sampled surface position. The unit grid scale preserves the crop’s lattice. Add `origin_rc` to a local row and column to recover the original address. Keep the supplied `DATA.md` with the files.

| File | What to inspect |
|---|---|
| `stack.tif` and `surface.tif` | 21 unsigned 8-bit CT planes in normal order, and plane 10 separately. Display contrast is never baked in. |
| `xyz.tif` | Three float32 pages in X, Y, Z order. Missing coordinates are NaN. |
| `score.tif` and `isolated.tif` | Float32 detector scores with and without overlap. Missing predictions are NaN. |
| `spread.tif` and `coverage.tif` | Weighted standard deviation and number of contributing windows. Disagreement measures window sensitivity. |
| `ink.tif` and `support.tif` | 8-bit score preview and mask. Use mask value 255 to distinguish available scores from missing zeros. |

A TIFXYZ folder requires at least one complete 2 × 2 cell of valid vertices. Holes in the grid use (−1, −1, −1). A thin or entirely missing crop can still be saved as TIFFs. The [export check](READER_METHODS.md#verify-an-export) compares the saved files with the input arrays and reads eligible grids with Villa.

## Use another location

[Download the Python kit · 24.5 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/kit.zip) and follow the [installation and CPU instructions](READER_KIT.md). Five saved fields have one CT plane and their own offline comparison. For another location on w016 or 46527, render with `continuous.py --context` to retain the depth stack. Then run this command on the resulting directory, using a new output filename.

```sh
python reader.py --from-export ../edge-map --output ../edge.html
```

Local pages retain depth, XYZ, scores, bookmarks and crop export. Historical views and physical XY overlays are only bundled for the six comparison fields. The [research release](READER_METHODS.md) includes reconstruction code and checks for these fields.

The [Vesuvius Challenge contributors](DATA.md) supplied the scans, surfaces and detector. Scan derivatives are CC BY-NC 4.0. Original software is MIT. OpenAI Codex agents performed the research and tests. The work has no independent human validation.
