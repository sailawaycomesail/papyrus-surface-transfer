# Depth ray atlas

[Download the offline atlas](results/rays/atlas.html) · [Field measurements](results/rays/fields.json) · [Independent checks](RAY_CHECK.md)

Save the HTML file and open it locally in a browser with JavaScript enabled. All 279 fields from five December scans are in the same file. No server, model or scan download is needed to inspect the geometry. The atlas contains derived geometry and masks only.

## Three places to start

* **Compare a difficult field.** The atlas opens on PHerc0139, segment `20260422000000`, field 2, which has the most native quads with a nonpositive corner. The counts are 1,073 for native, 0 for the four-pixel tangent, 105 for Gaussian smoothing and 186 for the local guard. The wide tangent moved some rays by more than two voxels. Switch to **Movement** to see where. The local guard limits motion to one voxel.
* **Find a cost of the local correction.** Under **Show fields**, choose **Guard newly masks pixels** and order by **New masks**. Field 1 of `20260306000000` has 13 pixels that passed with native directions and fail under the guard. The up and down buttons step through them. Zoom in to inspect the neighboring pixels. The same field also has 1,346 pixels that pass under the guard after being masked in native.
* **Inspect a reversal between planes.** Choose **Missed at recorded depths**. Purple marks a quad whose four corners passed at all 21 recorded planes, with at least one nonpositive corner somewhere in between. The field selector considers all four methods. Across all fields, nine such cases occur with native rays and one with the wide tangent.

Choose a scroll or enter part of a segment ID to narrow the list. Use the left and right arrows to change fields. **Clear** restores the full list. The three map modes share a cursor. Tap any map, type an absolute row and column, or focus a map and use the arrow keys. Hold Shift for eight steps. The feature selector below the maps can search for individual failures, restored pixels, new masks or pixels masked only because of an exterior quad.

## What each map represents

| Mode | Lattice | Interpretation |
|---|---|---|
| Orientation | 127 × 127 quads | A quad is addressed by its upper-left vertex. Red marks a nonpositive corner at a recorded depth. Purple marks one only between planes. Gold indicates rejection by the stricter bound or margin without a nonpositive corner. |
| Pixel masks | 128 × 128 vertices | Each vertex requires all four incident quads to pass, including the ring just outside the field. Restored and newly masked pixels are relative to native. |
| Movement | 128 × 128 rays | Euclidean displacement from the native endpoint at the largest absolute depth, in scan voxels. Bins include their upper limit. Values at or below 10⁻¹⁰ voxel count as unchanged. Masked rays remain in this comparison. |

Addresses are zero-based on the pitch-adjusted canvas. For each axis, the stored control coordinate is `(global_index + 0.5) × step`. The step can differ by axis. Each field targets 9.596 µm sampling, with local variation. The native and wide tangent radii are one and four pixels on this same canvas. Gaussian uses σ = 2 pixels and radius 6. The local guard tapers its change near risky quads. The [orientation calculation](RAY_CHECK.md) explains the continuous depth test, sufficient bound and failure cases.

## Reading a local section

**Lowest native corner** stays on a fixed example for the selected field, even as the map cursor moves. The builder chooses the first quad in row-major order attaining the field's minimum native corner determinant, then its minimizing corner and depth. The chosen corner can differ from the quad's upper-left vertex. **Locate on maps** returns the cursor to that quad. The lowest corner can be positive on a field without reversals.

The two projections show the same 17 consecutive vertices on one row or column, centered near the selected corner where the field boundary permits. The highlighted neighbor is the one of the two incident edges in the chosen quad that contracts more at that depth when projected along the original edge's transverse direction. Each line starts at −94.7605 µm and ends at +97.1595 µm along its own ray. The dark polyline connects zero-offset surface positions. The highlighted dots move when you choose a different plane.

Both diagrams use the same orthographic projection and equal physical scale. The horizontal axis is the native direction at the selected vertex. The vertical axis is the component of the selected surface edge perpendicular to that direction, oriented toward increasing row or column. Apparent crossings in this view alone do not prove reversal or contact in three dimensions.

The graph uses the actual three-dimensional signed determinant at the **same corner** for both methods. The x-axis is signed depth, the y-axis is in voxel², and the shaded part is negative. Small dots mark the recorded planes. The displayed values at a selected depth can differ from **Minimum J** in the table, which minimizes over all corners and the full depth interval for each method separately. A positive local test does not establish correct sheet identity, global separation or scan coverage.

## Reuse a field

**Save field JSON** exports the selected field's measurements, absolute origin, sampling steps, physical plane offsets, source digest, 17-ray section, corner geometry and masks. For each method, a run `[r, c0, c1]` marks a local row with columns from `c0` inclusive to `c1` exclusive. Start with all flags false and set each run true. The rejected and nonpositive quad masks have shape 127 × 127. Pixel masks and changed-ray flags have shape 128 × 128. Invert the rejected and masked flags before checking the corresponding published `quads` and `valid` hashes. The JSON preserves the full field precision reported in [fields.json](results/rays/fields.json).

The **Copy command** button prepares a separate [renderer](ray_render.py) command for the entire selected field. It uses the field origin irrespective of cursor or zoom. Run the command in the project environment to request missing CT ranges and create a new output directory. To check the geometry and required chunks offline first, omit the output directory and replace `--fetch` with `--check`.

```sh
python ray_render.py PHerc0139 20260422000000 1280 2336 --check
python ray_render.py PHerc0139 20260422000000 1280 2336 ray-output --fetch
```

## Rebuild and check

From the repository root, run the following commands with the project dependencies. Use a new file for `--output`.

```sh
python ray_atlas.py --verify
python ray_atlas.py --output rebuilt-atlas.html
python ray_atlas.py --verify --output rebuilt-atlas.html
```

The [builder](ray_atlas.py) verifies frozen input pins and the field report, reproduces the four direction sets, checks every mask digest and site metric, then embeds the maps and trace geometry in the [template](ray_atlas.html.in) with [local JavaScript](ray_atlas.js). The atlas does not call any external service. Source and license links open only when followed.

OpenAI Codex agents built and tested the atlas without human verification. Credit for the source scans and segmentations belongs to the Vesuvius Challenge contributors. See [DATA.md](DATA.md) for attribution, changes and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) data terms.
