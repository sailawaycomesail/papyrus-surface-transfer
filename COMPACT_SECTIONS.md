# Follow a saved edit into native CT

**[Save the linked surface and XY viewer · 5.55 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/sections.html)** and open the HTML file in a browser. It works offline.

1. Start at **(34, 65)** on segment `20250902171202`. The top or left image is a flattened surface. The wide image shows an XY section of the original 2.215 µm scan. A gold line marks where the surface crosses the plane. White dots show the same interpolated point in the two views.
2. Switch from **Original** to **Compact edit**. The white dot moves in XY as the brush moves the surface. Compare **Standard edit** with **Compact edit**. Their traces nearly coincide. Turn off the overlay to check the original gray levels underneath.
3. Move through the five Z planes. Tap either image to choose a point along that crossing. Moving the position slider changes the column parameter in steps of 1/128 of a grid column. This is a surface coordinate, so equal slider movements need not cover equal physical distances.
4. At **(96, 18)** on segment `20250511003658`, compare both sides of the abrupt dark area. Seven of the surrounding 25 control neighborhoods are constant. Even here, a [large change in the surface image](COMPACT_STROKES.md) can coexist with a point that cannot change intensity under any allowed displacement.

## How the views correspond

The viewer uses the [16 saved edits](COMPACT_STROKES.md) from one field on each of eight meshes. Each field is on the same PHerc0343P fragment. Original shows the compact project's unedited native render. The next two modes use their own complete VC3D exports. All images use the original stored values with a linear 32–160 display window. The XY sections are byte samples, with X increasing to the right and Y down. Each is the full overlap of both crops at a fixed scan Z. The five depths sit −80, −40, 0, +40 and +80 voxels from the nearest plane of the original center. They are independent of the five offsets along the surface normal in the [rendering experiment](COMPACT_STROKES.md).

The point calculations use each saved crop-local float32 grid translated in float64. At any fractional column, first interpolate the XYZ components of the five row controls between adjacent columns. Z then varies linearly by row inside each of the four cells. Positive rowwise Z increments at both ends of every column interval guarantee positive increments throughout. The first and last rows strictly bracket each chosen plane, so exactly one row crosses it. We evaluate 513 columns. Marker positions are interpolated coordinates in the continuous surface model, while the displays contain discrete pixels. The endpoint columns fall just outside the centers of the first and last raster pixels. The window clips the line at its edge.

**At the 20,520 matched column and plane locations**, the largest XY distance between the two saved edits was under 0.000130 scan voxel. Rounding each absolute X and Y to the nearest integer selected the same native pixel in every comparison. This result applies at those vertices and that rounding rule. It cannot certify identical rasterization, that an edit is an improvement, that the physical sheet is correct or that a letter is visible. The controls came from a small, deliberately selected low-cost sample. The standard and compact edits used the same application and reconstruction.

## Reproduce the checks

From an [installed checkout](USAGE.md#install), the first two commands use only the release. The test also solves all 61,560 positions with independent bisection. The final two commands additionally use the [existing trial cache](COMPACT_TRIAL.md#replay-the-comparison) to read both volumes, compare 1,794,720 common XY bytes, and rebuild the [section archive](results/compact/sections.zip). None downloads data.

```sh
python compact_sections.py --verify
python -m unittest test_compact_sections
python compact_sections.py --verify --cache fine-cache
python compact_sections.py --archive-out rebuilt-sections.zip --cache fine-cache
```

Each `SEGMENT.u8` in the archive is five C-order YX arrays in increasing Z. Their height and width are the original Y and X dimensions minus the absolute shift on the corresponding axis. The common XY origin is the componentwise maximum of the two crop origins. The other inputs are the [stock stacks and real exports](results/compact/strokes.zip). See [the trial plan](results/compact/trial/plan.json) for full addresses.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied the scans and surfaces under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Preserve [source attribution](DATA.md). OpenAI Codex agents prepared the crops, applied the edits and built the viewer and tests. Original code and text use the MIT license.
