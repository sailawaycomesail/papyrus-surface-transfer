# Inspect two local CT registrations offline

Save [compare.html](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/slices/compare.html) and [surfaces.html](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/slices/surfaces.html) in one folder. Open either file in a browser. Each contains its own images, measurements and controls. The links between them work when the filenames stay together. Neither page requests data.

**Start with a reversal.** In the first viewer, choose PHerc0343 and select region **10/3/4** in the table. It contains 40 of 64 held-out sites. Its median error is lower with a Z shift than with the affine fit, 0.438 versus 0.575 voxels. Across all 64 sites the order reverses, 1.100 versus 0.612. Try **Largest affine loss** to see an individual example selected by texture correlation. On PHerc0343P, **Missing source** takes you to site 57. Its historical object was absent. The displayed zero fill has no usable score.

![The first held-out fragment example and the fitting-region surface with the largest profile loss relative to Z shift](results/slices/preview.png)

## Two different comparisons

| Viewer | Locations | How to inspect them |
|---|---|---|
| [Reserved patches](results/slices/compare.html) | 64 per reconstruction pair, 127 measurable in total | Switch planes or choose **Raw range**. Select a pixel for the four rounded CT values before contrast adjustment. Use arrow keys to move the marker. |
| [Traced surfaces](results/slices/surfaces.html) | Nine fitting regions, one per historical grid | Toggle crossings or select an upper image to inspect a control. On a phone, switch December placements with the four buttons. Amber rings show the same control and its XY projection. ΔZ gives its signed offset from that slice. |

In the **reserved patches**, correlation compares all 17³ intensities around a rounded control. The gold outline shows its central section. Distance uses an automatic match at the nearby 64³ block center. These are related measurements on the same CT. The sections follow the original coordinates and span 33 × 33 samples. The first named axis is horizontal. The panels share the 1st and 99th percentiles of all 12 rounded sections at that site. The [original study](LOCAL_METHOD.md) compares unchanged XYZ, Z translation and affine. Its held-out numbers exclude the later profile experiment.

In the **traced surfaces**, the eight fragment examples all favor Z over affine by surface correlation. Across measurable held-out fragment cubes, affine has the higher median correlation. The exploratory profile exceeds affine on all nine fitting surfaces. Z still exceeds profile on fragment segments 20250902170435 and 20250902170441. Use **See the largest profile loss vs Z** to inspect the latter. These fitting regions and the 3D test cubes differ in location, sampling and independence from training. Neighboring grids can also overlap physically. See the [separate profile study](SHIFT.md) for its test design. This review cannot establish a universally better placement, correct sheet identity or newly legible ink.

## How to reconstruct the views

Run from a release checkout with the [project dependencies](requirements.txt). A quick check needs neither CT nor fonts. It compares the HTML templates and pinned embedded data, the machine-readable [measurements](results/slices/measurements.json), the input manifests and the preview digest. The tests also reconstruct the geometry-only order of the nine centers and verify every crossing against the source grids.

```sh
python slice_view.py --verify
python -m unittest test_slice_view
```

For full resampling use two sibling caches called `cache-test` and `cache-large` under a directory of your choice. Only `--fetch` enables public S3 requests. The first command below can populate an empty cache with approximately 367 MiB of payload. The second rebuilds the four outputs in another directory from those same bytes.

```sh
python slice_view.py --cache slice-ct --fetch --verify
python slice_view.py --cache slice-ct --output regenerated
python slice_view.py --cache slice-ct --output regenerated --verify
```

The generator checks the [test ledger](results/local/test_bytes.json), [surface ledger](results/slices/surface_bytes.json), decoded CT hashes and compiled page payloads. The surface ledger contains 454 public objects or byte ranges. The surface and test caches stay separate. Surface responses come from fitting regions and can overlap the earlier training inputs. The 17³ scores and automatic distances come from the [fixed measurements](results/local/testing.json). Use the [registration replay](LOCAL_METHOD.md) to recompute those scores. The viewer rebuild recomputes the section bytes and the wider surface scores. Exact rendering uses Pillow and the pinned DejaVu Sans, Sans Bold and Serif files specified in [slice_view.py](slice_view.py). Font, PNG encoder or numerical library changes can affect byte comparisons.

## Coordinates and check scope

- The [center plan](results/slices/plan.json) retains the original four-placement selection rule and 18 box hashes. It predates the profile overlay. We selected complete 9 × 9 neighborhoods inside the fitting hull, avoiding known historical fill at controls. We ranked by squared distance to the grid midpoint, then row and column. The aligned volume plus margin had to stay in a single used fitting shard. Eight candidates on 20250902170441 crossed a shard boundary, so the ninth was used. All eight other centers ranked first.
- The control arrays use zero-based row and column. CT blocks use ZYX storage. Each upper image samples a common 161 × 161 lattice on triangles split along the upper-left to lower-right diagonal, with 20 intervals per cell. Original XYZ, unchanged XYZ and the Z translation retain the original calculation precision. Affine and profile controls round to float32 for the grid comparison. The displayed width and height approximate the median path lengths across the source lattice at 8.64 µm per voxel.
- The December XY index is the nearest integer to the affine center Z. Every December placement shares that slice. The historical plane uses the original center. Turquoise lines are actual triangle intersections. They can leave the surface before reaching the image edge. The upper and lower rows use separate shared 1st–99th percentile windows. Surface correlation uses the trilinear samples before contrast adjustment. The records round surface statistics to ten decimal places.
- A separate offline calculation read the 283,115,520 decoded bytes, checked the grid positions and repeated interpolation with explicit corner weights. All 1,166,445 surface pixels and 933,888 distinct XY pixels agreed after windowing. All 802 crossing segments agreed within 0.000051 in grid units or XY voxels. Seven indexed fill chunks occur in the boxes. No raw surface sample was zero. The implementations share the Delta3D decoder. Chromium and WebKit tests included emulated phone widths, navigation, raw section bytes and overlay coordinates.

Credit to [Vesuvius Challenge scan and segmentation contributors](DATA.md). Resampled CT, grid coordinates, images and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original software and explanations use the [MIT license](LICENSE). OpenAI Codex agents produced this research and the automated checks. No independent human review is implied.
