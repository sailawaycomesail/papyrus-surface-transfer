# Choose a patch, edit its surface and check the result on native CT

A small surface correction can change the flattened image substantially. Use the controls below to see where that change came from, or make a correction of your own on **PHerc0343P**, a detached papyrus fragment. All eight meshes here cover parts of that fragment.

**[Download the offline viewer and planner · 17.28 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.25.0/results/fieldmap/fields.html)** · **[Download the editable starter · 28.78 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.25.0/results/fieldmap/PHerc0343P-fields.zip)** · [Run the example](FIELDMAP_QUICK.md)

## Follow the 5.45 µm shift

Save the HTML file and open it in a browser. If it displays as text, save it with the `.html` extension first. Select mesh `20250511003658`, **48 pushes** and **0 µm**. Choose **Largest change**, or select a point in one of the images. The nearest of nine saved XY sections shows where the surface passes through the scan. Move the section slider to check nearby slices. Switch to **1 push** to see a smaller displacement.

![Original and edited surface images, signed grayscale difference, and the two traces on the same XY cut](results/fieldmap/edit.png)

The 48 commands preceded one save. All 25 controls moved. The peak displacement was 2.461 fine voxels, about 5.45 µm. At zero offset the two saved surfaces gave different grayscale values at **89,357 of 97,344** samples. The images share the same scan, raster coordinates and window. The third panel shows after minus before, clipped at ±32 gray levels. The lower panel places both traces on one native section, at Z = 10,093. Black areas include the boundary of the scan mask. A large difference can occur even if a stroke makes a trace worse. No expert has selected a preferred trace here.

The traces intersect the chosen plane at fixed mesh columns. Each uses its own surface row. We interpolate the normals, normalize each interpolated vector and then apply the physical offset. An XY section can lie some distance from the selected sample. Check the displayed Z difference. A custom field shows only the raw section at an offset if the code cannot verify unique in-bounds crossings. See the [sampling convention](FIELDMAP_STOCK.md).

## Choose your own location without fetching a scan

Open **Plan your own field** in the viewer. Pick a segment and tap the map or enter the zero-based row and column of a historical control. **Boundary example** shows a refusal. **Nearest pass** finds a nearby allowed center. **Nearest with hashes** requests one with pre-recorded source hashes. The map updates the cost and commands for your choice. The ten saved examples above it stay fixed.

| Question | What we checked |
|---|---|
| Where can I start? | [59,682 of 160,820 addresses](FIELDMAP_INDEX.md) pass the initial checks. A 5 × 5 patch needs a supported 9 × 9 neighborhood. The other 101,138 addresses retain refusal reasons. |
| Which fields need extra care? | 17 are near a registration boundary and 1,025 use over 64 MiB for padded local CT. 58,640 have neither caution. An edit can still fail the return checks. |
| How much must I fetch? | An empty cache needs 12–100 native chunks at 2 MiB each, plus a 241-byte header. The planner reports missing payload bytes and a whole-MiB cap. Allow extra disk space for the cache and project. |
| Which source bytes can I authenticate in advance? | We published hashes for 699 chunks. Of the passing centers, 10 have complete coverage, 24,973 have partial coverage and 34,699 have none. Record first-use hashes wherever advance hashes are missing. |

These are overlapping centers on eight grids. **Only eight sites were built and edited in the desktop trial.** Passing the geometry checks cannot prove CT availability, readable contrast or correct sheet identity. For an offline plan, use the extracted starter or an [installed checkout](USAGE.md#install).

```sh
python fieldmap_build.py 20250511003658 93 83
```

[Build a field](FIELDMAP_BUILD.md) with an explicit cache, download budget and optional VC3D AppImage. Keep the original folder and its `field_sha256` receipt. Edit a copy, save and close it, then run the [one-command return](FIELDMAP_QUICK.md#use-your-own-stroke). The output includes `review.html` and two candidate placements for the December volume. The fine and historical grids are shared between them. Keep each grid in its [matching coordinate frame](FIELDMAP_RETURN.md). The [older three-project kit](FINE_FIELD.md) also supports starting on a December crop.

## What survived the return

We chose low-download sites, one per mesh, and applied one positive push at each. Two longer series used the first site again. These are engineering tests on familiar material. Each saved edit was checked against the closed store, exported, returned through both placements and reloaded. All six grids from the 48-push example also reopened in stock VC3D with the same XYZ values. The coarse projects in that particular check had volume headers only. The fine project had local CT. [One original GUI driver timed out after export](FIELDMAP_STOCK.md). Its store and export were recovered and verified separately.

| Saved edit | Sites | Changed samples across five offsets | Samples compared |
|---|---:|---:|---:|
| 1 push | 8 | 672,028 | 3,893,760 |
| 32 pushes | 1 | 424,776 | 486,720 |
| 48 pushes | 1 | 441,835 | 486,720 |

Stock Villa reproduced **8,760,960 of 8,760,960** archived samples across eight originals and ten edits. The standalone Python renderer for user edits differed by one gray level at 340 of those positions. The resulting count for the 48-push local review is 441,839. The offline gallery uses stock bytes. Both count changes before display windowing.

The 48-push example returned within 0.002014 fine voxel through both paths. This is numerical consistency under the chosen transforms. It places no such bound on physical alignment. In a [comparison of four inverse methods](FIELDMAP_COMPARE.md), all four stored identical coordinates for the single pushes. A local Jacobian matched the nonlinear inverse on all 250 observations. The two larger trials share 25 control locations and cannot demonstrate a general advantage.

## Reproduce the checks

From the installed checkout, the first group runs without CT downloads. The [example archive](results/fieldmap/examples.zip) includes the fine surface exports, stock image stacks and nine native XY cuts per site. The [manifest](results/fieldmap/examples.json) records the member hashes and results. A geometry-only return can run from the [extracted examples](FIELDMAP_RETURN.md).

```sh
python fieldmap_index.py --verify
python fieldmap_geometry.py --verify
python fieldmap_examples.py --verify
python fieldmap_compare.py --verify
python fieldmap_plate.py --verify
python -m unittest discover -p 'test_fieldmap*.py'
```

With the [eight-site cache](FIELDMAP_BUILD.md#replay-the-eight-builds), verify the crops and portable renderer from the original scan chunks. Use the [stock replay](FIELDMAP_STOCK.md) to run the independent native application. The last command checks an unopened, extracted starter at the path shown.

```sh
python fieldmap_examples.py --cache fine-cache --verify
python fieldmap_stock.py --cache fine-cache --appimage /path/to/verified.AppImage
python fieldmap_kit.py /path/to/extracted/PHerc0343P --verify
```

SHA-256 for the [viewer](results/fieldmap/fields.html) is `65f52d3a6de25f5273ac1ff6d54921b3b4cf9ef706d14918e6fccc5b96486eae`. The [starter](results/fieldmap/PHerc0343P-fields.zip) is `caf7713b01d468c0d1b1360229701803c8ccd7fc83d25807824e3593d0061906`.

[The Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied CT, segmentation and registration data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md) and [fine scan sources](FINE_DATA.md). Derivatives include crops, transformed grids, automated edits and renders. OpenAI Codex agents wrote and tested the [MIT-licensed code](LICENSE) and carried out the analysis. No reading or ink identification is claimed.
