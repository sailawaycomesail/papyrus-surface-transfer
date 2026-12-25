# Do transferred surfaces recover the earlier CT texture?

[Open the reader](READER.md) · [Field arrays](READER_DATA.md) · [Sample-by-sample check](READER_ORACLE.md) · [Local crop kit](READER_KIT.md)

**The smooth transfer gave the closest match on each of six previously examined fields.** The benefit over the axial correction varied substantially. For PHerc0139 at (960, 1984), correlation increased by 0.015. For PHerc0814 at (640, 896), it increased by 0.163. Both comparisons use the entire 21-plane CT stack.

## Results

Each row gives a pooled origin, the number of shared surface positions and Pearson correlation with the earlier stack. The three comparison columns use December CT. Rows and columns start at zero. [Full precision, plane 10 and individual neighborhoods](results/reader/sections.json) · [Field and volume IDs](results/reader/index.json).

| Field | Row, column | Shared / total | Unchanged | Axial | Smooth |
|---|---|---:|---:|---:|---:|
| PHerc0139 w016 reserved 1 | 3968, 3328 | 262,144 / 262,144 | 0.141 | 0.826 | **0.943** |
| PHerc0139 w016 reserved 2 | 1792, 4352 | 262,144 / 262,144 | 0.253 | 0.874 | **0.968** |
| PHerc0139 w016 fresh 1 | 960, 1600 | 16,384 / 16,384 | 0.053 | 0.834 | **0.883** |
| PHerc0139 w016 fresh 2 | 960, 1984 | 16,384 / 16,384 | 0.248 | 0.885 | **0.901** |
| PHerc0814 46527 reserved 1 | 640, 896 | 65,536 / 65,536 | 0.037 | 0.793 | **0.956** |
| PHerc0814 46527 edge | 1920, 640 | 9,845 / 16,384 | −0.010 | 0.840 | **0.938** |

We kept all five [continuous map fields](CONTINUOUS.md) and the previously monitored partial edge crop. The IDs “fresh” and “reserved” describe the earlier study’s [selection process](CONTINUOUS_HISTORY.md). Every location was already known for this comparison. We saved the [procedure](results/reader/protocol.json), [19 file digests](results/reader/freeze.json) and [code in a local commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/ce5203c01dd84a5ea7e25c376da2bc2e3d83ded4) before constructing the new comparisons and published the commit with the results.

## Comparison

At the same pooled UV positions we sampled the earlier grid on the earlier reconstruction, then used three grids on the December reconstruction. **Unchanged** reuses the earlier XYZ coordinates. **Axial** applies a constant lateral shift and a scale and shift along Z. **Smooth** uses the released position-dependent transfer. Each grid supplies its own local normals. All four masks agreed within each field. We took their intersection, combined all 21 samples per available position and calculated Pearson correlation without fitting a depth shift or local intensity correction. Display contrast is irrelevant to the calculation.

We also split each field into non-overlapping 64 × 64 tiles. **154 of 156 tiles** met the prespecified threshold of 2,048 available positions. The other two had 659 and 994. Smooth exceeded both other correlations in all 154 included tiles. These are neighboring observations from the same six fields on two physical scrolls. They share acquisition and registration errors. The count is a description of local consistency and cannot estimate success on new scrolls.

Texture agreement alone cannot establish which sheet was traced or whether a mark is ink. The [earlier detector comparison](EARLIER.md) even found lower ink average precision in three groups despite better median CT agreement. See also the [boundary controls and annotation results](CONTINUOUS_METHODS.md). No new annotations, detector tuning or textual readings enter this comparison.

## Physical sections

We placed nine sites on every field at one quarter, one half and three quarters of its height and width. For each supported site, we rounded the smooth vertex XYZ to the nearest integer, with ties to even. We read **one unprojected 161 × 161 XY plane** at that Z, with X right and Y down. Its center is at image column 80, row 80. Integer rounding means that the smooth intersection can miss the exact image center. Across the 51 slices the greatest distance to the nearest smooth trace was 0.706 voxel.

For each transfer, [the section code](reader_sections.py) splits supported quads from top left to bottom right, and intersects each triangle with the same fixed Z. An edge crosses if exactly one endpoint has Z below the slice. Degenerate segments are dropped. The view clips traces at the image boundary. Each trace represents the sampled field only. A missing trace need not mean that a layer is absent.

* **51 of 54** sites had valid positions. In the edge field, local row 96 at columns 32, 64 and 96 lacks support. The reader disables these sites.
* Local points (32, 32) and (32, 64) in the edge field have valid smooth positions and no unchanged trace in view. The [walkthrough](READER.md#try-the-edge-of-pherc0814) starts at the first of these.
* The figure shows the central site of the first reserved field on each scroll. The browser offers all available sites, including the edge cases.

Each `-sections.npz` contains `previous`, `unchanged` and `axial` plane 10, a `common` mask, `xy` images and three `trace_*` tables. Look up a site’s `index` and per-method `[start, count]` in [the report](results/reader/sections.json). Each trace row contains `x0, y0, x1, y1` in local image coordinates. The matching [base archive](READER_DATA.md) contains the smooth depth stack and XYZ.

## Replay the comparison

Use the [full release and core Python environment](USAGE.md#install). These checks run locally from the repository root. The figure uses DejaVu Sans.

```sh
python -m unittest -v test_reader test_reader_data test_reader_oracle
python reader_data.py --verify
python reader.py --verify
python reader_figure.py --verify
python reader_kit.py --verify
python check_reader_kit.py
```

The next commands need the historical source grids, original CT ranges and the December volumes. Read [the source terms](DATA.md) first. The first command fetches missing ranges into `SCROLL_CACHE` and writes a new directory. The comparison checks all arrays, metrics, anchors and digests against the publication. No model weights or ink labels are required. The second command uses that cache offline.

```sh
export SCROLL_CACHE="$HOME/.cache/papyrus-reader"
python reader_sections.py ../sections-replay --workers 2 --compare
python reader_audit.py --verify
```

The [second implementation](reader_audit.py) checks the 24 stacks against raw chunks, the 1,321,971 native XY values, 46,518 line segments and 498 correlations. It shares the CT decoder. All stack hashes matched and trace endpoint differences were below 0.000008 voxel. See the [audit record](results/reader/audit.json). The separate [depth check](READER_ORACLE.md) also tests the full stored footprint and rounding behavior of the smooth inputs. Follow its cache instructions for the larger rendering margins.

## Verify an export

Use Node 18 or newer with the Python dependencies. The [binary check](reader_binary.py) runs the browser’s [actual exporter](reader_export.js) on whole fields, quadrants, narrow strips and partial crops. It decodes the TIFFs with Pillow and tifffile, compares the binary sample values and reassembles the quadrants. For native readback, follow the [Villa build instructions](DEMO.md#reproduce) through compilation of `demo-villa`.

```sh
python reader_binary.py
python reader_binary.py --reader "$build/demo-villa" --receipt ../binary.json
cmp results/reader/binary.json ../binary.json
```

The [native run](results/reader/binary.json) checked 63 ZIP files and 2,082 TIFF pages. Villa’s CPU reader returned the expected vertices and holes for **43 of 43 eligible grids**. Twenty crops lacked a complete cell, including three entirely missing crops. This verifies library readback. We have not tested the interactive VC3D interface or a physical phone.
