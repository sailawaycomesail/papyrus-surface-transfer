# Transfer and inspect a surface

## Compare CT predictions with photographed ink

[Open the offline comparison](CAMERA.md) for PHerc0343P. Check how reversing depth, turning a window and averaging two views affect the same photographed marks. [Score your own registered maps](CAMERA.md#compare-your-own-maps) locally in a browser or use Python for TIFFs, masks and placement checks.

## Check a stack before running a detector

[Restore page order](DEPTHINK.md) locally. Make a small reference file before moving your stack, or regenerate the reference from known CT geometry. Restore the original pixels to a new folder and run the existing TIFF detector with its support mask. [Compare reversed layers](DEPTHINK_METHODS.md) on the same 842 windows.

## Check depth order

[Reproduce PHerc0814 layers](PHYSICAL.md) from a compact CT block. Check a NumPy or TIFF stack, a patch folder or a matched browser export. Estimate signed distances using your own CT, XYZ and normals. [Native controls and failure cases](PHYSICAL_REPLAY.md) show what a fit can and cannot establish.

## Try a surface edit

[Open a local CT viewer](BOUNDED.md) with 13 example regions from six PHerc0343P meshes. Move a small patch, compare the layer and native sections, and replay a saved edit. [Use your own CT and surface](BOUNDED.md#use-your-own-ct-and-surface) with NumPy.

## Repair a local copy

[Choose a crop](PATCH.md) to check one rectangle before reading. You can copy verified files from two mirrors or fetch only the missing and damaged objects. For historical volume `20250521134555`, [recover one of seven known PHerc0343P blocks](RANGE_RECOVERY.md) from a different byte range.

## Open a pair and check the pixels

[Start with a single crop](OPEN_PAIR.md). The small example checks the public objects before reading. To investigate a `NotFoundError` for a September 2026 label set, [resolve the original render](OPEN_PAIR.md#use-your-catalog) using Villa and your catalog. See the [CPU build](READER_INSTALL.md) for a tested reader installation.

## Match a label set or inspect two renders

[Find your segment in the table](CANVAS.md#find-your-segment), then check the full filename and dimensions. For the Python checker alone, [use the verified download](CANVAS_QUICK.md). To see how well old and replacement images agree under different maps, [compare 52 windows](PAIRED_RENDERS.md). The gallery works offline.

## Check labels against a cached render

[Look up a label set](CANVAS.md) offline or [check your local stores](CANVAS_GUARD.md#check-your-copy) with Python and no dependencies. The optional PHerc0009B trial compares the same tissue texture under five coordinate maps. Use the historical target for unmodified labels.

## Locate a depth warning in VC3D

[Copy a surface point into Focus](REVIEW_POINTS.md#try-it-on-a-copy) or [check a fresh export](REVIEW_POINTS.md#check-your-own-export). An offline field comparison shows how to distinguish a missing CT block from a crop boundary. The starter includes a small project, both repairs and a check for stale markers.

## Score a partially available depth stack

[Plan or resume ink scoring](INK_RESUME.md) with a checked 21-layer render directory or an explicit TIFF stack and validity mask. Work on the same grid as additional blocks arrive. With no weights installed, try the offline viewer and count ready windows.

## Sample local Zarr blocks

[Run the two-block example](ZARR_STRIP.md#run-the-two-block-example) or [plan and render your own strip](ZARR_STRIP.md#use-your-own-zarr-array) with `--store`. Missing blocks stop the render by default. The optional partial render keeps an explicit mask. A local v2 array can be much larger than the selected blocks. Only a [specific v3 layout](ZARR_STRIP.md#supported-storage) is supported.

## Use your own TIFXYZ

[Save the standalone script and try your own surface](DEPTH_CHECK.md#use-your-own-export) or [run the real example without extracting the ZIP](DEPTH_CHECK.md#try-the-real-example). Use a level-zero shape to plan a crop or supply a local CT stack to render signed layers. The output includes a mask, a local report and the crop bounds.

## Check the depth stack after a brush edit

**[Download the offline viewer · 4.56 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/view.html)** · **[Try two saved edits · 15.91 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/PHerc0343P-rescue.zip)**

[Extract the kit](SUPPORT_QUICK.md) and run these commands from its directory with the pinned packages installed. Both outputs must be new.

```sh
python support_demo.py --output directed-result
python support_demo.py --example saved --output center-result
```

In each directory, `outside-original-4.png` marks the original gap at +51.84 µm in white. Open `after-4.png` at the same positions to see the recovered CT. [Inspect the native comparisons](SUPPORT_VIEW.md) or [check another standard or compact field](SUPPORT_RENDER.md). The [study](SUPPORT_STUDY.md) includes both refusals.

## Find a smaller crop or check a saved edit

**[Inspect eight edits in XY · 5.55 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/sections.html)** · **[Download the crop planner · 2.71 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/view.html)** · **[Get two VC3D projects · 32.23 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/PHerc0343P-compact.zip)**

Save the HTML files locally and open them in a browser. In the planner, use **Plan another field** for your segment and center. In the [linked surface viewer](COMPACT_SECTIONS.md), move the white point and compare the saved grids with native XY. The [two-project starter](COMPACT_QUICK.md) includes an otherwise blocked field.

For a read-only check after [installation](#install), run the following. A smaller crop needs its own origin and return routine. Keep the original field pin and follow the [source and return instructions](COMPACT.md) for a new project.

```sh
python compact_field.py 20250511003658 134 69
python compact_kit.py --verify
python compact_sections.py --verify
```

## Check local CT before committing to a full field

**[Save the offline viewer · 2.07 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.27.0/results/contrast/inspect.html)** · **[Get both VC3D projects · 33.85 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.27.0/results/contrast/PHerc0343P-contrast.zip)** · [Try a saved edit](CONTRAST_QUICK.md)

Use [the offline catalog](CONTRAST_CATALOG.md) to check known cubes, then [plan a bounded read](CONTRAST_PROBE.md) if you need more evidence. Both commands below are offline. Coordinates are zero-based parent row and column.

```sh
python contrast_catalog.py --field 20250511003658 123 88
python contrast_probe.py 20250511003658 123 88 --cache fine-cache --plan
```

In the viewer choose **9 tests near flat controls**. At (123, 88), the center varies while seven neighbors stay at 31. Compare the [two recorded edits](CONTRAST.md) and inspect both December placements before accepting a change.

## Check both placements before using a saved stroke

**[Save the offline comparison · 17.51 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.26.0/results/paired/review.html)** · **[Get the editable project · 46.54 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.26.0/PHerc0343P-paired.zip)** · [Run the starter](PAIRED_QUICK.md)

Start at row 21, column 70 on segment `20250904233748`. Compare both placements on one December slice. Use the [review workflow](PAIRED.md) to transfer a saved edit of your own. Run `python paired_gap.py 20250904233748 21 70` from the installed checkout to check geometric disagreement before downloading CT. [Plan the coarse inputs](PAIRED_CT.md) separately for other fields.

## Choose a fine field on PHerc0343P

Save the [viewer and planner](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.25.0/results/fieldmap/fields.html) and open it locally. Inspect a saved stroke and its XY sections, or choose a control address and see the cost before downloading anything else. The [editable starter](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.25.0/results/fieldmap/PHerc0343P-fields.zip) includes the CT and example for [one offline command](FIELDMAP_QUICK.md). To start elsewhere, [build a new field](FIELDMAP_BUILD.md), [check your return](FIELDMAP_RETURN.md) or [replay the eight sites](FIELDMAP.md#reproduce-the-checks).

## Edit a small field in either acquisition

Save [the stroke viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/edit.html) for a quick comparison. The [standalone kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/PHerc0343P-fine.zip) includes the projects, CT, example strokes, geometry and command dependencies. Follow [the short instructions](FINE_QUICK.md) inside the ZIP or use the [checkout commands](FINE_FIELD.md). For a separate mesh, [compare all 105 measured cells](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_compare/review.html) and [check the sampling controls](FINE_COMPARE.md).

## Follow an address across mesh versions

Use the [small standalone viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/locations.html) to start from a documented location. The [lookup guide](LANDMARKS.md) gives command examples including refusals. [Open a larger scroll or fragment](ATLAS.md) to explore other cells and paired native sections. All three pages can be opened locally without installing this package.

## Try a local transfer

1. [Save the follow-up viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/shift/review.html) and open the file in a browser. Switch between the scroll and fragment. Select **Largest loss** to see a case where affine is closer. [Follow the surface and the XY slice](LOCAL_VIEW.md) for the nine larger examples.
2. [Compare the two offline projects](LOCAL_DEMO.md) for one scan. Both use the same CT crop. To look up a historical control outside these crops, choose the appropriate [full local project](LOCAL_GRIDS.md). Full CT viewing there requires a network connection or an existing cache.
3. [Return the recorded stroke to both scans](SHIFT_RETURN.md). The command checks the original field, keeps all unchanged points and writes new grids. Keep the exact scan IDs with both outputs.
4. [Reproduce the alignment results](SHIFT.md) or start with the [first study](LOCAL_METHOD.md). Use the raw CT commands only if you want to remeasure the image data.

## Compare two saved edits

1. [Save the offline review](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/review.html) and open it locally. Start with the two PHerc0211 edits or use **Compare placements** to see what happens when the same target has different surroundings.
2. [Run the two-field example](JOIN_KIT.md) using [the two local CT crops and their saves](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/PHerc0211-join.zip). The example preserves the original grid and writes a separate combined TIFXYZ.
3. [Review both full surfaces in VC3D](JOIN_REVIEW.md) with the [review project](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/PHerc0211-review.zip), or [make a viewer for your own saves](JOIN.md#see-your-own-edits).
4. [Inspect a refused join](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/conflict.html). Read [the comparison and limitations](AIM.md) before using any moved boundary.

## Choose an editable point

1. [Save the locator](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/locate.html) and open it locally. Choose a surface, then a parent control. The [guide](LOCATOR.md) explains the yellow point, blue center and field size.
2. For a fully offline example, extract [PHerc1447](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/PHerc1447-small.zip) and follow [the instructions](SMALL_FIELD.md). To choose your own surface, start with the [compact field tools](QUICK_FIELD.md) and [one of the 94 starters](STARTERS.md). For a different field, review the displayed center and size, then use [the Linux importer](FIELD_DESKTOP.md) or [the native builder](PROJECT_BUILD.md).
3. [Compare the recorded strokes](GESTURE.md) and [try the paired ZIP](PAIR_KIT.md). Inspect the surrounding cells before opting in to a rim edit. With the rim fixed, the [nearest patch](INSPECTION.md) can cover additional addresses.

## Work in VC3D

1. [Pick a project](PROJECTS.md). A field includes its own CT. A full project needs network access. Keep a clean copy of the ZIP and extract into a writable folder.
2. Use **File → Open Project**, select the `.vcproj` file, press `]` and then **Ctrl+0**. For a full project, try a [known CT location](REMOTE_PROJECT.md#where-to-look). Inspect your own copies for author details before sharing.
3. For a field, [test the saved edit on a new parent grid](FIELD_KIT.md). For a different location, [build your own field](PROJECT_BUILD.md#make-another-offline-field).
4. [Return to the full scan](PROJECT_BUILD.md#compare-a-returned-edit-in-the-full-scan) with both versions of the grid, or [inspect the paired example](REVIEW_KIT.md).

## Check a blank CT band

1. [Save the PHerc0841 viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/review.html), open it locally and choose **Before**. Advance to Z 12849, the first deliberately hidden slice. [Compare a section and export a stack](BAND_VIEW.md).
2. [Download the CPU kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/band-kit.zip) and follow [the offline demonstration](BAND_KIT.md). Verify all three volumes before [adding them to a local VC3D project](BAND_PROJECT.md).
3. For aligned local data, [calibrate the intensity conversion](BAND_CALIBRATION.md) on separate intact samples. Check the [limitations of a matching boundary](BANDS.md). Keep the original and preserve the provenance mask.
4. [Replay the checks on PHerc1667](BAND_REPLAY.md) only if authorized under the separate EduceLab-Scrolls terms.

## Compare two masks in a common CT volume

1. [Save the spatial inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/explore.html) and open it locally. Use **XY**, **XZ** and **YZ** to check the 56.95 µm pair. [Follow the coordinates](CLEARANCE_VIEW.md) or [reconstruct the historical comparison](GEO_REPLAY.md).
2. [Download the CPU example](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/mask-kit.zip) and follow [the two-command mask comparison](DISTANCE_EXAMPLE.md). The deliberately selected crop can lose all training support when patch context is included.
3. [Compare all four full masks](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023-mask.zip) and [run the tool on your own data](DISTANCE.md). Keep the original support and the validation set intact.
4. For the separate detector comparison, [save the w023 field atlas](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023/review.html) or [regrade the results](W023_REPLAY.md).

## Inspect a position on PHerc0500P2

1. Save the [fragment explorer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/explore.html), open it locally and select **C**. At row 4416 and column 1088, Mirror reads 86 and Full reads 91. Select **Ungraded** to see how the viewer marks locations without a reference class.
2. Return to **C**, center a 128-pixel crop and [export the aligned layers](FRAGMENT_VIEW.md). The top left is row 4352 and column 1024. [Reproduce both scores on CPU](FRAGMENT_EXAMPLE.md) with the [one-field kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/example.zip).
3. [Download the five full-size TIFFs](FRAGMENT.md), [regrade the results offline](FRAGMENT_SCORES.md) or [run the detector over the full stack](FRAGMENT_REPLAY.md).

## Inspect or reproduce native Villa results

1. [Download the comparison kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.15.0/results/native/compare.zip), unzip it and open `example.html`. At parent row 366 and column 217, Mirror scores 93 and Weave scores 114. **Save point** records both values. **Download CSV** gives the parent and file coordinates. [Use your own maps](NATIVE_VIEW.md).
2. [Save the context inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.15.0/results/native/context.html) and open it locally. Select **Originally 1–3** to inspect the earlier boundary positions. The new run used four windows at each. See [the two-scroll results](NATIVE.md) for why a better pooled rank can still hide a local loss.
3. [Regrade all ten TIFFs](NATIVE_REPLAY.md) with the standard Python dependencies or [build the native CPU reader](NATIVE_SETUP.md) and run both inference schedules.

## Compare local maps and keep the surrounding CT

[Save the offline inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.14.0/results/w029/inspect.html) and open it locally. Try **Largest loss**, then **Largest gain** and **Outline marks**. Switch to **Your TIFFs** to compare matching score outputs locally. Keep the input, rectangle and support fixed when changing detector settings.

[Unzip the CPU or CUDA kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.14.0/results/w029/sweep.zip) and [run the example](SWEEP.md). To compare on an existing Villa installation, see [the optional patch and its checks](VILLA_XY.md). For the matched study, read [where each schedule helps or fails](W029.md).

## Check whether two orientations help

[Save the PHerc0500P2 viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.13.0/results/p2/view.html) and open it locally. Choose **C**, turn on **Marks** and compare **0° score** with **Paired**. Click the same feature to track it through three scans. Compare the extremes in E and F. To repeat the operation on your own data, [unzip the kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.13.0/results/p2/pair.zip), follow the [TIFF instructions](PAIR.md) and run `python pair.py examples/fine.tif --plan`. [Full images and results](P2.md), [surface grids](P2_GRID.md) and [replay commands](P2_METHODS.md) are available separately.

## Recover signed CT pages

[Download the browser matcher](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/match.html) for the included example or a supported TIFF pair. Save the file and open it locally. For Python, [unzip field A](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/kit-A.zip), install NumPy and tifffile, and run `python bridge.py demo A matched` from the kit folder. Look at `matched/aligned.tif`, `matched/valid.tif` and `matched/match.json` together. [Plan depths for another scan](BRIDGE.md), [render a local TIFXYZ crop](BRIDGE_CLI.md) or [replay all 32 fields](BRIDGE_TRIAL.md).

## Start with PHerc0841

[Download the small kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/kit.zip) and follow [the quick start](EIGHT_QUICKSTART.md). The included examples open without a model. To look beyond those areas, [choose a surface and load its full-size TIFFs](EIGHT.md#try-the-full-size-overlays), [inspect the offline atlas](EIGHT_VIEW.md) or [export a new CT field](EIGHT_GRID.md). These three grids connect two acquisitions and are separate from the five-scroll December reconstruction bundles.

## Locate an ink comparison on PHerc0009B

Start with [the three validation areas](NINE.md) for the independent fine surface on volume `20261223152530`. [Download the grid or export one CT field](NINE_GRID.md), [review every field offline](NINE_VIEW.md) or [open the score TIFFs](NINE_MAPS.md). These coordinates belong to segment `20250919125754`. Use the level-2 canvas and keep the masks. The broader five-scroll collection below retains its original grids.

## Render a curved patch

[Export a checked CT stack](RAYS.md) on the December physical-pitch canvas or [sample a March PHerc0814 field](RAY_FINE.md) at 2.399 µm. The two tools use different depth offsets and UV coordinates. Inspect the validity mask with the stack. A missing ray can be adjacent to a usable grid vertex.

## Choose the right pixel spacing

- To keep existing UV annotations, use the original-scale transfers in the table below.
- To sample six coarser PHerc0814 surfaces on the fine scan's layer canvas, [get the matched grids](PITCH_GRIDS.md), [compare the CT offline](PITCH.md) or [export a centered 21-plane stack](PITCH_PATCH.md). Keep old pixel indices separate from the new ones.
- For any TIFXYZ grid with a known isotropic voxel size, [measure its physical pitch](PITCH_TOOL.md). The script needs only NumPy and tifffile.

The [portable reader kit](READER_KIT.md) remains the exact v2.7.0 download. Its builder uses the [archived citation](results/reader/kit-citation.cff) to reproduce those bytes. Use [the current citation](CITATION.cff) for the full release.

## Download a scroll

Each ZIP contains TIFXYZ directories, a manifest of source paths and checksums, and data credits. The listed transfers already use the selected model on the original traced geometry. Open them on the **destination volume**. Keep a separate copy of the source.

| Download | Original volume | Destination volume | Map | Grids | Valid output vertices | Manifest |
|---|---|---|---|---:|---:|---|
| [PHerc0139 · 40 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc0139-on-20261223220525.zip) | 20250728140407 | 20261223220525 | Smooth | 38 | 4,210,060 | [JSON](results/selected/PHerc0139.json) |
| [PHerc0814 · 16 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc0814-on-20261223201937.zip) | 20250804134230 | 20261223201937 | Smooth | 19 | 1,605,619 | [JSON](results/selected/PHerc0814.json) |
| [PHerc0009B · 11 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc0009B-on-20261223152530.zip) | 20250521125136 | 20261223152530 | Affine | 18 | 1,190,668 | [JSON](results/selected/PHerc0009B.json) |
| [PHerc0211 · 223 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc0211-on-20261223201402.zip) | 20250821151803 | 20261223201402 | Smooth | 1 | 22,420 | [JSON](results/selected/PHerc0211.json) |
| [PHerc1447 · 4.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc1447-on-20261223155235.zip) | 20250521151220 | 20261223155235 | Affine | 18 | 467,819 | [JSON](results/selected/PHerc1447.json) |

[PHerc0139 native annotation grids](LABELS.md) are a separate download. The table uses the current grids. If the task is to transfer the supplied ink labels, use their matching historical geometry.

**Check the layer locally.** The transfer cannot fix mistakes in the original tracing, compensate for absent CT coverage or certify a sheet identity. Of the nonnegative finite input vertices, 13,333 fell outside the original volume and 45 more fell outside the target. They are stored as holes. Among retained vertices, 901,439 are outside the training convex hull. Over 14,715,610 tested triangles the source and destination normals never opposed each other or collapsed. This checks local orientation at the sampled vertices. It cannot rule out global self-intersections. The [support masks](COVERAGE.md) offer a more conservative starting point.

## Install

**[Inspect the two saved edits](TRY.md)** without installing anything. To run either example, [get the small starter](TRY.md#try-the-repair-on-your-computer) and follow its one-command instructions. It already contains the needed CT and scripts.

For other fields and research workflows, use the [full v2.43.0 checkout](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.43.0). The full source and results occupy several gigabytes. Use an empty destination. The following commands assume Linux x86-64, Git and [uv](https://docs.astral.sh/uv/). The reference interpreter is CPython 3.14.4. The checks below require no GPU or scan credentials.

```sh
git clone --depth 1 --branch v2.43.0 https://github.com/sailawaycomesail/papyrus-surface-transfer.git
cd papyrus-surface-transfer
```

Run the remaining commands from that checkout.

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
. .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python support_kit.py --verify
python transfer.py list
```

The kit check should show 535 and 16 samples outside the original crops, both falling to zero. If `support_kit.py` is missing, check the folder and release version. To run the longer regression suite, use `python -m unittest discover -v`. See [the support guide](SUPPORT_RENDER.md) to use another standard or compact field.

## Pick a workflow

**Check a sheet and save a Villa crop.** Use the [offline CT reader](READER.md) to inspect 21 depths, compare physical sections and download a selected region with its XYZ map. The [small Python kit](READER_KIT.md) can also render new locations on w016 and 46527.

**Inspect a continuous detector map.** [Compare five regions on two scrolls](CONTINUOUS.md) or export the CT, XYZ and both score maps for a small crop with `python continuous.py w016 1013 1654 ../crossing --size 27 29 --published`. Open `../crossing/review.html` locally. Use [CPU inference](CONTINUOUS_METHODS.md#run-the-detector) for other locations.

**Trace a detector score back to the CT.** [Open a 26-plane example or select a location](EARLIER.md). The export includes the XYZ coordinates of each point on the surface. Read saved scores for any of 428 complete windows or [run the detector locally](EARLIER.md#sample-another-location). The examples and score browser work offline without installing anything.

**Match PHerc0814 case 46527.** Use the [2,130 × 3,455 pooled grid](REPLICA.md#open-a-patch) to export a 21-plane TIFF and support mask from a zero-based annotation position. The [three-way comparison](REPLICA_METHODS.md#compare-corrections) renders a rectangle with the axial, affine and smooth transfers on common support.

**Match the w016 ink coordinates.** Use the [pooled w016 surface](CROSS.md#open-a-patch) and its 21-plane TIFF command for the 7,020 × 7,220 PHerc0139 canvas. The [offline viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/inspect.html) shows CT cross sections and detector scores. The standard lower-resolution version of this segment uses a different UV lattice.

**Test an ink model.** Start with one [paired test segment](INK_TRANSFER.md#download-a-test-segment) or open `results/ink_transfer/views/index.html` offline. The [score evaluator](INK_METRICS.md) needs no neural-network framework. To replay the ten fitted models, use the separate [Python 3.12 environment](INK_TRANSFER.md#reproduce-or-compare-a-new-detector).

**Find a patch and sample its layers.** The [atlas](INSPECTION.md), the patch plan and verification of the supplied [example stack](RENDER.md) all work offline. Run the last command to fetch only the CT chunks needed to render your own copy. Use a new output directory.

```sh
python inspect_surface.py PHerc0211 20261028201525 --at 43 146 --cells 8 --html my-atlas.html
python render_patch.py plan PHerc0211 20261028201525 43 146
python render_patch.py verify results/render/PHerc0211 --atlas
python render_patch.py render PHerc0211 20261028201525 43 146 my-stack
```

**Audit local matches.** Open `results/prospective/inspect.html` in a browser. Choose PHerc0139 and enter index 529 to see a retained site just beyond the two-voxel threshold. Run `python coverage_score.py` offline to rebuild and compare the [numerical results](PROSPECTIVE.md).

**Restrict the supplied grids.** This offline command writes a new folder. It keeps only non-hole vertices within the training hull where both coarsened CT volumes have signal. It can discard good geometry. Warnings indicate limited support.

```sh
python selected_support.py export filtered --sample PHerc0139
```

**Convert an original TIFXYZ.** Specify a sample and its exact original volume ID from `python transfer.py list`. The input directory must contain float32 `x.tif`, `y.tif`, `z.tif` and `meta.json`. Use native level-0 XYZ coordinates. A same-size binary `mask.tif` or `mask.tiff` can mark excluded vertices with zeros. The output name must be unused and end in `.tifxyz`.

```sh
python transfer.py apply PHerc0139 20250728140407 path/to/original.tifxyz moved.tifxyz
```

Add `--affine` to request the affine baseline. This works offline for all 13 pairs. The output keeps UV scale, applies the mapping once and derives a fresh bounding box. Invalid XYZ triples become `(-1,-1,-1)`. The program writes only the geometry and its metadata. It rejects recognized transfers and records the original and destination IDs. Independently verify the IDs of imported files, especially when provenance metadata has been stripped. An arbitrary input grid cannot be identified from XYZ values alone.

**Use the library.** Here the input is one real training coordinate. For a grid with holes, call `move` to get bounds and validity handling.

```python
import numpy as np
from transfer import mapping, move
reg, method, transform = mapping("PHerc0139")
xyz = np.array([next(p["old_xyz"] for p in reg["points"] if p["used_for_fit"])])
print(method, transform(xyz))
grid = xyz.astype(np.float32).reshape(1, 1, 3)
new_grid, counts = move(grid, reg, transform)
print(counts["retained"])
```

The first three smooth candidates use SciPy's radial basis interpolator. Their affine alternatives have [six portable forward and reverse files](results/transforms/). For the other ten pairs, [Villa files](results/expansion/transforms/) include both the affine and the selected map. Look up the exact conventions in the [ten-pair guide](EXPANSION.md) before using an inverse. The CLI operates from original to December only.

**Inspect the render.** Open `results/compare.html` locally in a browser. All images and scores are embedded. To rebuild it after generating the [plates](DEMO.md), run `python review_viewer.py`. The only external links go to the source, credits and optional downloads.

## Reproduce from public data

Use a separate copy of the repository. Some commands write to `results/`. The original scan caches occupied about 4 GiB here and the prospective study added about 2.1 GiB, in addition to the environment, source grids and optional render caches. Network requests read public objects anonymously. Each section below lists its specific commands and inputs.

1. Reproduce the [original affine registrations](AFFINE.md) and [smooth check](REFINEMENT.md), then the [ten additional pairs](EXPANSION.md).
2. Run `python bundles.py` to regenerate the five ZIPs from the two pinned grid manifests. Read back each file, compare orientation and inspect [native Villa compatibility](DEMO.md).
3. Recreate the [3,760-site validation](VALIDATION.md) and [conservative masks](COVERAGE.md).
4. Recreate the [native label experiment](INK.md) and [paired crops](LABELS.md).
5. Replay the [two-way CT study](PROSPECTIVE.md#reproduce), [mask-edge experiment](FAILURE.md), [control window checks](INSPECTION.md) and [depth stacks](RENDER.md).
6. Recompute [ink model scores and controls](INK_TRANSFER.md#reproduce-or-compare-a-new-detector) or [check the patch selection](INK_SELECTION.md).

The [data terms and credits](DATA.md) apply to every scan-derived file.
