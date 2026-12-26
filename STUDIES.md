# Earlier studies and downloads

[Current overview](README.md) · [Same-target desktop comparison](AIM.md) · [Combine edits](JOIN.md)

This guide preserves the studies and downloads through v2.20.0.

A surface traced in one reconstruction can miss its sheet by tens of voxels in another reconstruction of the same scan. This project moves the surface into the new volume while preserving its UV layout. Researchers can **load 94 existing surfaces on five scrolls**, convert another grid on any of **13 scan pairs**, or follow published ink coordinates on **PHerc0139, PHerc0814, PHerc0009B, PHerc0841 and the fragment PHerc0500P2**.

[Try PHerc0814](REPLICA.md) · [Match w016](CROSS.md) · [Get the grids](USAGE.md#download-a-scroll) · [Find a complete patch](INSPECTION.md) · [Render a TIFF](RENDER.md) · [Inspect 2,873 CT sites](PROSPECTIVE.md) · [Test an ink detector](INK_TRANSFER.md)

## Edit a small field and keep the original point

[Save the offline locator · 8.26 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/locate.html) · [Open a ready project · 2.28 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/PHerc1447-small.zip) · [Get the field tools · 2.69 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/field-tools.zip) · [Compare two real edits · 17.45 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.20.0/results/locator/PHerc0211-pair.zip)

A VC3D brush can move the edge of a small field. When you put the edited surface back, missing neighbors just outside the crop can prevent a safe return. **Choose a point before editing.** The [field locator](LOCATOR.md) checks an extra ring, keeps your point strictly inside the field and shows any change in center or size. Save the HTML file and open it locally.

![A point on PHerc0009B, its shifted field, the sampled papyrus and a matching XY cut](results/locator/preview.png)

**Try one surface.** The locator includes a CT preview for [each of 94 starter fields](STARTERS.md) and five off-center examples. The [small project](SMALL_FIELD.md) opens offline with CT included. To work elsewhere, [download only one scroll’s grids](QUICK_FIELD.md). A starter needs no local Villa build. For custom fields, use the [tested Linux AppImage](FIELD_DESKTOP.md) or [compile the CPU tools](PROJECT_BUILD.md).

**Can the edit go back?** In [ten deliberately difficult pairs](GESTURE.md), all 20 desktop strokes saved and reopened. After checking the adjoining cells, the edit returned to the full grid in **10 of 10** locator fields and **4 of 10** previous nearest fields. The target moved less with the locator in every pair. These are selected workflow tests. The larger [3,008-point comparison](LOCATOR_TEST.md) also shows where nearest works better if you hold the rim fixed.

[Replay the PHerc0211 pair with Python](PAIR_KIT.md). Moving the center by one column left all four missing neighbors outside the required ring. The returned copy preserved all 3,380 holes and every control outside the field.

## Open a surface and its scan together in VC3D

[Try PHerc0211 offline · 5.47 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-field.zip) · [Choose a full project or local field](PROJECTS.md) · [Return an edit](FIELD_KIT.md) · [Reproduce the checks](PROJECT_BUILD.md)

Extract the ZIP. In VC3D select **File → Open Project** and open `PHerc0211.vcproj`. In the main view press `]` to select the surface, then **Ctrl+0** to fit it. Each of the five offline examples includes real CT. The five full projects stream their scans and include all 94 registered surfaces.

| First open of PHerc0211 with only the catalog ID | Same project with both scan names linked |
|---|---|
| ![The CT loads at right but the requested surface fails to open at left](results/projects/unlinked.png) | ![The traced surface opens at left and the CT remains visible at right](results/projects/linked.png) |

**The scan could load while its surface stayed blank.** On a fresh start VC3D can name a scan by its URL before the catalog arrives. Each project now links both names for that same grid without moving a point. With no catalog supplied at open, the native reader resolved **0 of 94** surfaces before the link and **94 of 94** after it. With the catalog it resolved all 94 both ways. The screenshots show our [Linux desktop comparison on PHerc0211](PROJECTS.md#why-a-surface-could-be-missing-on-first-open). Reopening the original with a populated catalog also worked.

**Five fresh desktop starts.** The official Linux application [listed all 94 surfaces as bound and writable](results/projects/desktop.json). We activated one surface per scroll.

**Edit a small field offline.** On all five scrolls we used the desktop brush, saved, reopened and transferred the edits to new full-size grids. The closed project and its native export produced identical coordinates. The [boundary checks](FIELD_KIT.md) catch changes to the outer controls. [Compare the original and edited PHerc0211 grids in one project · 0.36 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.19.0/results/projects/PHerc0211-review.zip). Both versions exported exactly as expected. The strokes test the workflow and have no assessed anatomical value.

## Inspect a blank band in the CT

[Try the CPU kit · 3.27 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/band-kit.zip) · [Save the offline viewer · 4.27 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.18.0/results/bands/review.html) · [Use your own data](BAND_KIT.md) · [Open in VC3D](BAND_PROJECT.md) · [See the results](BANDS.md)

**A scan can be missing slices even when the files are there.** Following [Villa #3146](https://github.com/ScrollPrize/villa/issues/3146), we identified the exact boundaries of five blank bands in two PHerc1667 volumes from EduceLab-Scrolls. In the crops that passed our checks, 40.4% of blank positions were in existing files.

The tool compares both sides of the gap with the original 16-bit data. It created separate inspection copies for **36 of 40 crops** and refused four. The true masked values inside the gaps remain unknown. In a separate test with deliberately hidden data, it matched all 27 accepted crops byte for byte. Two other crops failed the checks and one planned control lacked a reference. [Reproduce both tests](BAND_REPLAY.md).

![Simulated outage on PHerc0841 and the same section filled from an intact copy, followed by outcomes on PHerc1667](results/bands/comparison.png)

The demonstration uses a different crop from PHerc0841 with a simulated gap. The original files stay intact. [Export a section, stack or bookmark](BAND_VIEW.md) and keep the support image to identify every replacement.

## Check whether training patches approach a validation surface

[Try the CPU example · 1.08 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/mask-kit.zip) · [Download the spatial inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/explore.html) · [Get the masks](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023-mask.zip) · [Read the study](CLEARANCE.md)

**Checking only labeled positions left 68 of 69 close patches in place.** On PHerc1667 we mapped two surfaces to one scan and checked the full footprint of each patch that Villa found. The new mask removed all 69 within 100 µm of the reserve and kept the other 1,593. The test covers nominal surface positions in one fixed sampling configuration. Nearby positions can belong to different sheets.

![Four filters on the same PHerc1667 training mask with retained positions in teal and exclusions in orange](results/clearance/distance.png)

[Run on your own masks](DISTANCE.md) or [examine 167 fields](CLEARANCE_VIEW.md). A [separate w023 ink test](W023.md) found a small gain in pooled average precision and worse precision among the highest scores. [Save the field atlas](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023/review.html) to inspect all 52 fields, including the losses. No model was retrained with the new mask.

## Explore the full PHerc0500P2 fragment

[Save the offline explorer · 20.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/explore.html) · [Download the eight-view TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/full.tif) · [Run one field on CPU · 2.2 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/example.zip) · [Get all five maps and the results](FRAGMENT.md)

**The new maps cover 3.46 times as much of the fine scan as the earlier fields.** Inspect 14,024,871 positions with CT signal, including 9,969,831 newly scored locations. Pick a point and export the surrounding CT, detector scores and annotation masks together. Of the positions with signal, **11,194,101 have no reference grade**. A bright response there needs further investigation.

![PHerc0500P2 central CT layer, earlier extent and eight-view detector scores across the fine scan](results/fragment/surface.png)

On 2,809,338 matched annotated positions, average precision rose from **0.7620 with four views to 0.7794 with eight**, at twice the evaluation count. One of four areas and 47 of 119 fields containing both classes got worse. Enlarging the scored surface itself barely changed the ranking. [Check both comparisons](FRAGMENT_SCORES.md) or [rebuild the maps](FRAGMENT_REPLAY.md).

## Compare Villa ink scores on two scrolls

[Save the offline inspector](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.15.0/results/native/context.html) · [Download the comparison kit · 1.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.15.0/results/native/compare.zip) · [See all five areas](NATIVE.md) · [Reproduce the runs](NATIVE_REPLAY.md)

**The same change helped on one scroll and hurt on another.** We ran Villa’s stock four mirror views and a [four-view alternative](VILLA_XY.md) on five regions. Rotating the views on alternate windows raised pooled average precision from **0.8141 to 0.8267** on PHerc1667 but lowered it from **0.8332 to 0.8309** on the transferred PHerc0009B surface. Adding real CT around the first crop left a large local loss. These are retrospective tests against existing marks.

![Native Villa scores, signed differences and published annotations in five areas on two scrolls](results/native/compare.png)

**Try it offline.** Unzip the kit and open `example.html`. Select **Largest change**, save a point and export its coordinates. [Compare your own two aligned TIFFs](NATIVE_VIEW.md) without a model or GPU. The separate w029 inspector lets you follow one surface address between CT, scores and marks as the surrounding context changes.

## Earlier comparison on the original PHerc1667 fields

[Open the offline inspector · 42 fields](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.14.0/results/w029/inspect.html) · [Download the TIFF kit · 2.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.14.0/results/w029/sweep.zip) · [Try the Villa patch](VILLA_XY.md) · [See every result](W029.md)

**A different choice of four views raised average precision from 0.8188 to 0.8311 on PHerc1667 w029.** We used the same public detector, 380,810 annotated positions and 520 model evaluations. The reference uses Villa’s optional axial flips. On alternate overlapping windows we rotated that group by 90°. Both annotated areas improved overall, but **14 of 21 mixed fields lost AP**. Save the inspector and open **Largest loss** to see what went wrong.

![The two annotated PHerc1667 areas with CT, aligned detector maps and published marks](results/w029/comparison.png)

We [fixed the comparison](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/06d4988bd482722e6b87dd48eb88d94d0fdc9d0f) and [saved the predictions](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/632200574e20a1b4cf362d6e0123c49c684f6db1) locally before reading these marks. The checkpoint developers had already monitored this segment. A secondary four-view option using diagonal reflections scored 0.8429, close to all eight views at 0.8421. **Ordinary mirrors still won on PHerc0009B.** [Compare all ten earlier scroll regions](W029.md#what-happened-on-the-earlier-scrolls) and [check the replay](W029_METHODS.md).

For your own data, [score a region of a TIFF](SWEEP.md) while retaining its surrounding CT and original window positions. The inspector can compare two local score TIFFs without uploading them. The [optional Villa patch](VILLA_XY.md) adds the same three options to a pinned flat Zarr inference command. The original numerical check used local adapters. The [two-scroll replay](NATIVE.md) now covers the native flat CPU command from Zarr input through TIFF output.

## Compare ink scores on three scans of PHerc0500P2

[Download the offline viewer · 11 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.13.0/results/p2/view.html) · [Try the two-pass TIFF kit · 601 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.13.0/results/p2/pair.zip) · [Load both Villa grids · 10.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.13.0/results/p2/grids.zip) · [Get full-size maps](P2.md#use-the-complete-overlays) · [See the evidence](P2.md)

**What changes if you turn a patch upside down?** Score the original and the rotated copy, turn the second prediction back and average the two. On the 9.362 µm scan of this fragment, average precision against the published marks rose from **0.4803 to 0.5221**. We used the same detector and the same 2,811,313 supported locations. The extra pass helped in **74 of 119** fields with both classes. It hurt in 45.

![All four annotated regions of the fragment, showing marks and model responses across three scans on a common mask](results/p2/regions.png)

In a [follow-up on the same coarse scan](P2.md#extra-orientations-on-the-coarse-scan), four rotations reached **0.5646** and adding reflections reached **0.5889**. Eight views scored highest in all four regions and cost four times as many model calls as the pair.

The fine scan still scores highest. The middle scan shows little benefit from the extra pass. [Compare all three](P2.md#three-acquisitions-at-matching-locations) or inspect the underlying CT by saving the HTML viewer and opening it locally. **A–D** were fixed before scoring. **E and F** show the largest gain and loss, selected afterward. Toggle **Marks** and **Change** at the same point in all three scans.

We transferred one surface to two other acquisitions and [saved every prediction](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/05521905c1e63ce8d2422bfa2bd498fa57e3ad56) before opening the mark values. The labels are transferred annotations on a single fragment. The comparison measures how well the detector ranks those marks. It establishes no new reading. [Use your own TIFF](PAIR.md) or [reproduce the comparison](P2_METHODS.md).

### Does it work on scrolls?

On [previously studied areas](P2.md#what-prompted-the-test), the same change raised average precision from **0.7934 to 0.8260 on PHerc0009B** and **0.5735 to 0.5979 on PHerc0841**. These retrospective tests motivated the fragment study. The comparison below shows every region, including both declines on PHerc0841.

![The same two orientations on the earlier two scrolls, including the changes in all ten annotated regions](results/p2/scrolls.png)

## Match the depth order of a Villa render

[Download the offline TIFF matcher](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/match.html) · [See the two directions](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/view.html) · [Try kit A · 7.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.12.0/results/bridge/kit-A.zip) · [Use your own data](BRIDGE.md) · [Inspect all 32 test fields](BRIDGE_TRIAL.md)

If a fiber disappears when you change scans, check which way the pages run. A centered stack can also start at the wrong depth. **One dense render covers both directions.** With an aligned reference, the matcher selects the 21 pages at the requested offsets or declines to choose. Save either HTML file and open it locally. [The browser version](BRIDGE_TOOL.md) includes a working example. The Python version can plan other physical offsets and invoke Villa directly.

On 32 new PHerc0009B fields in deliberately mixed file orders, the tool recovered the expected order **24 times, chose the wrong order 0 times and declined 8**. Six references were missing. It rejected all 96 control comparisons. [Small spatial shifts often passed](BRIDGE_TRIAL.md#a-deliberate-failure-test), so a selected direction cannot certify registration.

![PHerc0841 at the same nominal depth with the original fine scan, reversed and matching native directions, and the underlying XY slice](results/bridge/guide.png)

In field A the opening and curved edge reappear at the right depth. The strips show the same row through the sheet. All three examples use real [Villa CPU renders](BRIDGE_CLI.md). The following ink experiment uses a separate sampling rule on the same transferred grids.

## Compare isolated and overlapping predictions on PHerc0841

[Download the starter kit · 17.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/kit.zip) · [Open the offline atlas · 8 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/view.html) · [Try three Villa fields · 2.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/examples.zip) · [Get the full grids · 15.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.11.0/results/eight/grids.zip)

A detector can break a stroke at the edge of a tile. The [new crop tool](EIGHT_QUICKSTART.md) looks beyond that edge and returns the original tiles, a continuous map, the CT stack and a way to trace every accepted response into the scan. It preserves the ink coordinates of **three PHerc0841 surfaces** on a second acquisition. [Open the full-size TIFF overlays](EIGHT.md#try-the-full-size-overlays) or [export your own region](EIGHT_QUICKSTART.md#follow-the-model-back-to-the-ct).

**Look at A1, then C2.** The stroke in A1 continues across a former tile boundary. Much of C2 still disappears. On this scroll we fixed the comparison before reading the CT and saved the predictions before opening the ink classes. With the same model and transferred CT, average precision rose from **0.508 to 0.572** at 3,655,473 matched locations. All seven areas improved. The original fine scan still scored higher.

![All seven PHerc0841 areas, with published marks, isolated and overlapping scores on the transferred surface, and the fine reference](results/eight/atlas.png)

**What changes in practice?** Overlap helped rank ink. Weighting the centers of overlapping windows removed most of the visible grid. In a [follow-up check](EIGHT.md#follow-up-controls-and-local-failures), equal weights and center weights had nearly identical pooled average precision. Score jumps at the old tile boundaries were **13.35×** the nearby change with equal weights and **1.02×** with center weights. Average precision still fell in **68 of 184** fields containing both classes. [See the largest losses](results/eight/controls.png) and [reproduce the study](EIGHT_METHODS.md).

### The same comparison on four scrolls

![Isolated predictions, overlapping predictions and their signed differences on four real CT crops, with the full evaluation-set average precision for each scroll](results/eight/comparison.png)

These rows have different evidence behind them. The first two reuse regions monitored during detector development. The third was exploratory. Only the last tested this question on a new scroll with a fixed protocol. [Check the crop selection, denominators and eight AP values](EIGHT_COMPARISON.md). The comparisons use an existing model and windowing method. They show agreement with known marks and do not establish new text.

## Follow published ink marks into a new reconstruction

[Try a Villa field · 678 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.10.0/results/nine/example.zip) · [Compare TIFF maps](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.10.0/results/nine/maps.zip) · [Get the full grid · 9.95 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.10.0/results/nine/grid.zip) · [Save the offline viewer · 31.6 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.10.0/results/nine/view.html) · [Methods and results](NINE.md)

A researcher tracing **PHerc0009B** can now reuse a fine surface on the December CT and keep its annotation coordinates. [Export a stack](NINE_GRID.md) with the surface positions, signed directions and masks, or compare the detector with known marks at the same locations. The 78 fields cover every validation pixel on this segment.

![All three PHerc0009B validation areas showing published marks alongside detector scores at unchanged coordinates, with axial correction, with local guarding, and on the fine scan](results/nine/overlap.png)

**Look at the third row, then the second.** With overlapping windows, an axial correction follows the loop more closely in area 3. Unchanged coordinates score higher in area 2. The maps show agreement with previously published marks. They provide no new transcription.

In the [fixed comparison](results/nine/fixed.png), the registered guard raised pooled average precision from 0.676 to 0.695 versus unchanged coordinates. The simpler axial fit scored 0.701. Guarding restored 1,169 checked validation centers, including 404 marked as ink, but gave no ranking gain over unmasked registered sampling. In the **exploratory overlap replay** shown above, guard AP reached 0.793 and axial AP reached 0.802. [Inspect the failures, field weighting and spatial sensitivity](NINE.md) before choosing a method.

## Follow curved surfaces through depth

[Try five Villa exports · 3.44 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/examples.zip) · [Find a bend in the offline atlas · 9.62 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/atlas.html) · [Explore seven fine CT fields · 30.7 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.9.0/results/rays/fine.html) · [Render your own patch](RAYS.md)

Neighboring sampling rays can cross even when the traced surface looks intact. The new renderer adjusts their directions near a bend, keeps the zero surface fixed and marks remaining gaps. Across **279 fields on five scrolls**, the number of cells with a local orientation reversal fell from **39,638 to 4,372** before masking. The correction moved 17% of rays, by at most one voxel at the farthest depth.

![Five real December CT patches showing excluded rays in orange for three direction rules and the same surface traced in green on a scanner XY slice](results/rays/sections.png)

These are the five strongest reductions, one per scroll. Orange marks exclusions under the same depth test in every column. A simpler four-pixel tangent kept more area overall but moved some endpoints by 4.86 voxels. [All results and failures](RAY_METHODS.md) include 34 newly excluded rays under the local correction. The test checks local geometry. It cannot establish sheet identity or ink.

For a second acquisition, [compare direct PHerc0814 sampling with supplied layers](results/rays/comparison.png). Open the seven-field viewer offline and select **Jump to a restored ray** to inspect a specific correction. Export a 21-plane stack, directions, masks and a dense grid. [Read the Villa interoperability note](RAY_VILLA.md) before interpolating across holes.

## Match the physical spacing of a surface

[Save an offline comparison · 5.47 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/20260225160055.html) · [Download six Villa grids · 803 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/results/pitch/grids.zip) · [Check your grid](PITCH_TOOL.md) · [Export a CT stack](PITCH_PATCH.md) · [See all 21 fields](PITCH.md)

On six PHerc0814 surfaces, one native output pixel spans about **37 µm**, nearly four CT voxels. Enlarging the image after rendering loses fine texture. Sample the volume directly at about **9.5 µm** to line up the fibers with a second scan. The six downloadable grids keep every stored XYZ coordinate and hole. Open them on December volume `20261223201937`. Keep the original scale for existing pixel annotations.

![A fine-scan reference, enlarged native raster and directly sampled December CT at two PHerc0814 sites, with paired changes at all 21 sites](results/pitch/comparison.png)

The directly sampled CT matched the separate scan more closely at **18 of 18 sites** on the coarse grids. Median stack correlation rose from 0.875 to 0.921. It fell slightly at all three sites on an ordinary-spacing control. Detector maps agreed more closely at 15 of the 18 coarse-grid sites. [Inspect the failures and controls](PITCH.md#what-improves-and-where) before interpreting the scores. This test measures texture and detector consistency. It cannot identify ink.

For another scan, [save the standalone script](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.8.0/pitch.py) and supply the voxel size. In [native Villa sampling tests](PITCH_VILLA.md) on five scrolls, choosing a physical target brought 188 of 188 grid-direction medians within 5% of 9.596 µm, up from 104.

## Inspect the sheet and export a Villa grid

[Try two fields · 2.91 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/pocket.html) · [Download all six · 44.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/reader.html) · [Walk through an example](READER.md) · [Get the Python kit · 24.5 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/kit.zip)

Save either HTML file and open it in a browser. Pick a point in a detector map to see **21 CT planes and the exact surface coordinates**. Check the sheet against a nearby physical XY slice. Export a rectangle as TIFFs and a dense TIFXYZ grid for the corresponding December volume. The [native Villa check](READER_METHODS.md#verify-an-export) recovered every vertex and hole in 43 exported grids.

![Earlier surface texture, unchanged and transferred December views and matching scanner XY slices on PHerc0139 and PHerc0814](results/reader/registration.png)

In the right column, orange shows where the original grid crosses the December scan. Cyan shows the transferred grid. Smooth transfer matched the earlier CT texture more closely than unchanged or axial coordinates in [all six previously examined fields](READER_METHODS.md#results). The comparison measures alignment. It cannot confirm ink or sheet identity.

## Reduce tile seams in detector maps

[Download the offline comparison · 10.4 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.6.0/results/continuous/review.html) · [Open five TIFFs or export your own crop](CONTINUOUS.md) · [Recheck the numbers](CONTINUOUS_METHODS.md)

A detector looking at isolated tiles can create a grid of sharp edges in its output. On five regions across two scrolls, score jumps at tile boundaries were **19–45 times** the nearby change. Overlapping the windows and weighting their centers more heavily brought that ratio to **0.90–1.07**. Tap a pixel in the offline comparison to inspect the CT and follow the scores across a boundary.

![The same CT with isolated and blended predictions, followed by disagreement between overlapping windows on PHerc0139 and PHerc0814](results/continuous/comparison.png)

The [renderer](continuous.py) preserves the full surface coordinates when you request a crop. It returns a continuous float map, 8-bit TIFF, CT surface, XYZ lookup, coverage and disagreement. It uses [Villa’s existing flat inference convention](CONTINUOUS_REFERENCE.md). All 622,592 displayed intensity values matched the upstream conversion from the same window predictions.

The five regions measure grid artifacts. In a separate check on 40 previously monitored tiles, pooled ink average precision rose from 0.6225 to 0.6750 on PHerc0139 and 0.7413 to 0.8193 on PHerc0814. Some within-tile results worsened. [See the controls, limitations and eight-symmetry follow-up](CONTINUOUS.md#do-the-maps-agree-better-with-ink-annotations). These tests do not establish a new reading.

## Follow a detector score back to the CT

[Download the offline score browser · 246 KiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/review.html) · [PHerc0814 example · 4.53 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/46527.zip) · [PHerc0139 example · 4.23 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.5.0/results/earlier/w016.zip)

Pick a cell in the browser to see its original annotation coordinates and copy a command that exports the corresponding **26 CT planes, XYZ locations and raw scores**. Each example ZIP opens offline. In the PHerc0814 example below, follow the crossing fibers in the top row and the traced sheet in orange. Keeping the old coordinates places the trace in a gap. Both corrections bring the fibers back into view.

![The same PHerc0814 surface, physical slice and detector map using earlier, unchanged, axial and smooth coordinates](results/earlier/46527.png)

The 2024 detector predates the catalogued scans of both scrolls. Across **428 windows**, smooth transfer improved median CT alignment in all four study groups. Ink average precision rose from 0.320 to 0.530 on the PHerc0814 validation region and fell in the other three groups. [Try the export, inspect PHerc0139 and see all results](EARLIER.md).

## Transfer the same ink coordinates on two scrolls

[Download the PHerc0814 Villa grid · 1.67 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/PHerc0814-46527.zip) · [Explore 24 sites offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.4.0/results/replica/review.html) · [Render a patch with its support mask](REPLICA.md#open-a-patch)

The original ink annotations on two 2.399 µm surfaces now line up with a December 9.362 µm grid at the same pixel addresses. With a fixed public ink detector, changing only where the CT was sampled raised average precision from **0.613 to 0.717** on PHerc0139 and **0.326 to 0.777** on PHerc0814. A simpler axial correction reached **0.716 and 0.786**, respectively. The model developers monitored both regions during training. [Compare the alternatives, limitations and individual failures](REPLICA.md).

![Side-by-side CT correlation and fixed-model average precision for four coordinate choices on each of two scrolls](results/replica/comparison.png)

On PHerc0814, **all 24** separate survey patches showed better texture agreement with the previous CT after smooth correction. Median correlation rose from 0.004 to 0.953. [See the surface and cross sections](results/replica/surface.png), [compare the detector maps](results/replica/detector.png) or [export the axial and affine alternatives](REPLICA_METHODS.md#compare-corrections). The viewer lets you click a fiber and follow its intensity through all 21 planes. Save the HTML file and open it in a browser.

## Follow w016 from its ink annotations to the December CT

[Download the 15.9 MiB Villa grid](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/w016.zip) · [Inspect all 54 sites offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.3.0/results/cross/inspect.html) · [Export a 21-plane patch](CROSS.md#open-a-patch)

The w016 grid preserves the **7,020 × 7,220** UV coordinates of the published PHerc0139 w016 annotations across two acquisitions. On 54 separate sites, median CT correlation with the earlier 9.362 µm volume rose from **0.254 to 0.938**. Site 1 below is the one decline. The orange trace shows where the surface crosses each XY section.

![Surface crops and cross sections at three predetermined w016 sites, including the decline at site 1](results/cross/surface.png)

On 178,146 annotated validation pixels, [one fixed public detector](CROSS.md#how-well-does-the-detector-follow-the-annotations) reached **0.717 average precision** with the smooth transfer, **0.613** at unchanged coordinates and **0.716** with a simpler axial correction. The model developers monitored this one region during training. The small difference between the two corrections changed direction across neighborhoods. [Compare every score map](results/cross/detector.png).

## Inspect a transfer before tracing

![Papyrus fibers and cross sections in the original reconstruction, at unchanged coordinates and after transfer on three scrolls](results/demo/overview.png)

The same source patches appear in each column, sampled at their respective coordinates. [Full-resolution plates](DEMO.md) add axial, affine and smooth alternatives, orthogonal sections and the corresponding XY planes. [Download the offline comparison](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/compare.html) and open the saved HTML file in a browser to move the divider, swap models and inspect the layers. GitHub may show the HTML source if you open it directly.

1. [Download a 21-layer TIFF](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/render/PHerc0211/stack.tif) or [preview the depth section](results/render/PHerc0211/preview.png). Page 11 follows the transferred surface on PHerc0211. Step through the surrounding layers to see nearby structure.
2. Use the [offline atlas](INSPECTION.md) to find a square without holes or sharp local turns. A 24 × 24 control-cell square passes the geometric and coverage checks on 90 of 94 grids. The other four require smaller windows.
3. Check [the evidence for the coverage rule](PROSPECTIVE.md). On 2,215 new primary sites, **1,814 of 1,818** sites kept by the strict mask passed a two-way CT check within two voxels. The mask also discarded **221 sites that passed**. A large part of the apparent gain comes from excluding blank regions. The [offline CT browser](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.1.0/results/prospective/inspect.html) includes every primary site and 658 extra checks. Save the HTML file locally before opening it.

## Compare an ink detector on matched patches

[Download one test segment · 3 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/test/20260302000000.npz) or [get all five](INK_TRANSFER.md#download-a-test-segment). Each of the 59 patches has five 21-layer CT stacks, a shared label map and its original UV location. There are **825,681 supervised pixels**. The [offline ink browser](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/views/index.html) lets you inspect every prediction beside its annotation.

The smooth transfer improved CT correlation on all 59 patches. The convolutional model's average precision rose on two segments and fell on three. [The paired experiment](INK_TRANSFER.md) includes disjoint training and test regions, held-out weights, a spatial control and full-resolution scores. That experiment found no dependable ink detection gain.

## What improved?

| Question | Result | Evidence |
|---|---|---|
| Can a detector reuse existing annotation coordinates? | On two monitored regions, AP rose by **0.104 and 0.451** for smooth versus unchanged coordinates. The simpler axial alternative was competitive on both. | [Two-scroll results](REPLICA.md) · [Full replay](REPLICA_METHODS.md) |
| Can we improve our initial affine transfers? | Median error fell **0.771 → 0.378 voxels** on 2,944 accepted matches near 75 surfaces. All 57 grids where the model changed improved their medians. The other 18 retained the affine. | [3,000 planned sites](VALIDATION.md) |
| How do the new fits compare with published work? | On ten other scans, median error fell **0.460 → 0.344 voxels** over 540 held-out CT landmarks. Two scan medians worsened and one gain was below 0.001 voxel. The 95th percentile improved on all ten. | [Comparison with the published transforms](EXPANSION.md) |
| Does that advantage carry over to actual surfaces on those ten scans? | On the two with qualifying grids, **10 medians improved and 9 worsened**. Only 542 of 760 locations had usable matches. | [Coverage and failures](VALIDATION.md#19-additional-grids) |
| What happens to the texture on the actual surface? | On 1,851 measurable pairs of 19 × 19 surface patches, median CT correlation rose **0.039 → 0.904** from unchanged to transferred coordinates. The other 364 primary sites lacked a paired measurement. | [New surface measurements](PROSPECTIVE.md#what-the-ct-measured) |
| Can the community software read the output? | Villa's native CPU reader verified **94 grids and 7,496,586 valid vertices**. Its registration code also loaded and evaluated all 20 exports for the ten additional pairs. | [Grid readback](DEMO.md#native-villa-compatibility) · [Transform checks](results/expansion/villa_check.json) |
| Did the first pilot improve ink prediction? | Median CT correlation rose **0.290 → 0.914** on 40 PHerc0139 tiles. Mean held-out segment average precision fell **0.391 → 0.369** with a weak classifier. The pilot found no gain in ink detection. | [Ink experiment](INK.md) · [Frozen-model check](LABELS.md) |

Error here is distance to a local automatic CT match. The tests use different locations and baselines. They cannot establish sheet identity everywhere. On one PHerc1447 grid, two ostensibly usable matches disagreed with both methods by about 50 voxels. A [mask-edge experiment](FAILURE.md) shows why the automatic search can fail there. The [coverage filter](COVERAGE.md) helps identify regions to inspect or omit. No new text is claimed.

## Start with one surface

1. Download the [PHerc0139 grids](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.0.0/results/selected/PHerc0139-on-20261223220525.zip) or choose [another scroll](USAGE.md#download-a-scroll).
2. Extract the archive. Open the directory beginning with `20260311000000` on December volume `20261223220525`. It is already transformed.
3. Compare grid row 186, column 90 with [this plate](results/demo/PHerc0139/plate.png). Check the surrounding layers in your local CT before annotating. The [usage guide](USAGE.md) also shows how to restrict the grid to supported areas and transfer your own data.

For ink work, use the [historical UV package](LABELS.md). It preserves all 5,023,011 supervised source pixels. The latest meshes for those segments use different UV layouts. Five [development files](results/paired/) contain the 40 earlier patches, their labels and the original and transferred 21-layer CT stacks. No CT server is required to try them.

## Reproduce or extend

- [Install and run the tools](USAGE.md) or [inspect the version history](CHANGELOG.md).
- [Original affine method](AFFINE.md) · [Original mesh checks](README_mesh.md) · [Smooth correction](REFINEMENT.md) · [Training-only selection](selection.py)
- [All 94 surface comparisons](VALIDATION.md) · [Ten additional scan pairs](EXPANSION.md) · [Large render and Villa integration](DEMO.md)
- [59-patch ink study](INK_TRANSFER.md) · [Selection replay](INK_SELECTION.md) · [Offline model scoring](INK_METRICS.md)
- [Source pins, credits and data terms](DATA.md) · [Citation](CITATION.cff)

[campbelltron1's report of axial stretch](https://github.com/ScrollPrize/villa/issues/3139) and [published transforms](https://github.com/campbelltron1/villa/tree/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223) motivated this work. We independently measured CT correspondences, added three scan pairs, compared new fits on the ten previously covered pairs and transferred the grids. Credit for the CT, original segmentation and ink annotations belongs to the **Vesuvius Challenge contributors**.

OpenAI Codex agents conducted the research, implementation, computation and automated checks. There has been no independent human verification or endorsement. Original software and explanatory text use the [MIT license](LICENSE). The supplied scan derivatives use [CC BY-NC 4.0](DATA.md). Our 2023 PHerc1667 checks used [EduceLab-Scrolls under separate terms](BANDS.md#sources-and-terms). No 2023 scan data are included.
