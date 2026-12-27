# Compare papyrus surfaces and ink predictions across CT scans

**[Try the photo comparison · 538 kB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.43.0/results/camerapair/camera-demo.zip)** · [Score your own maps](CAMERA.md#compare-your-own-maps) · [Reproduce the result · 111 kB Python kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.43.0/results/camerapair/camera-kit.zip)

**Can you tell which CT stack is reversed?** Extract the ZIP and open `explore.html`. Compare two detector maps with letter traces from an infrared photograph of PHerc0343P. [See the maps here](CAMERA.md) or choose **Average two passes** to see how a second view improved average precision from 0.228 to 0.246 on this fragment.

Already have predictions for `20250511003658` at 8.64 µm? Open `compare.html` to compare two raw NumPy files on the same marked and clean pixels. Everything stays on your computer. [Report a result or the step that failed](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md).

## Carry a papyrus surface edit across CT reconstructions

A point on a flattened image can fall on another sheet if you copy it to a different grid. Here you can find a documented patch, compare it with the original CT, edit it in VC3D and take the change back to the other grids.

**[Download the offline demo · 4.23 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.42.0/results/depthink/Restore-pages-v2.41.0.zip)** · [31-second video · 2.45 MB MP4](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.42.0/results/depthink/restore-pages.mp4) · [Repair your own TIFF or NumPy stack](DEPTHINK.md)

**Can you put 21 CT pages back in order?** Extract the ZIP and open `order.html` on a computer. In field **C**, choose **Sorted by filename → Restore order**. All 344,064 bytes should match. Try **One changed byte** to see the tool refuse damaged input.

Reversing the same CT pages lowered average precision from **0.4803 to 0.2504** on 2,811,313 labeled positions in PHerc0500P2. One region improved. [See the region results](DEPTHINK_METHODS.md) and compare four patches, then use a trusted reference to put a NumPy or TIFF stack back in order. Try **Show marks** on field C and check **D** for a strong detector response without any positive labels.

**[Recover the depth of a layer](PHYSICAL.md)** · [Save the 0.76 MB viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.40.0/results/physical/depth.html) · [Get the 10.3 MB kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.40.0/results/physical/layer-kit.zip)

When a papyrus stack looks reversed, check where its middle plane falls. In this CT example, reversing the array keeps the center at +1.1995 µm. Flipping the normals moves it to −1.1995 µm. Select **Match depths** to see why the same pixel reads 76 instead of 63. [Check your own arrays](PHYSICAL.md#use-your-own-ct-and-surface) or [inspect the three additional regions and four unfilled grids](PHYSICAL_REPLAY.md#additional-regions-and-native-villa-controls).

**[Move a patch of papyrus through the CT](BOUNDED.md)** · [Save the offline viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.39.0/results/bounded/inspect.html) · [Download the 3.74 MB Python kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.39.0/results/bounded/cube-kit.zip)

Open the saved HTML and press **Move a patch of the surface → Try +1 voxel**. Watch the reading change from 66.8495 to 21.0543 while the same point moves in three CT sections. [Replay the edit or open your own data](BOUNDED.md#use-your-own-ct-and-surface). No account, clone or scan download is needed for the examples.

[![A small surface edit, its difference image and two sections through the original CT](results/bounded/preview.png)](BOUNDED.md)

**[Start here · See two real edits without installing anything](TRY.md)**

A gray edge pixel read **102** where two checks found **133**. [Run the 16 MB example](TRY.md#try-the-repair-on-your-computer), [check your own edit](TRY.md#use-your-own-edit) or [report a result or a problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md).

**[Repair one image and label crop](PATCH.md)** · [Save the offline picker](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.38.0/results/mirror/choose.html) · [Download the 2.92 MB kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.38.0/results/mirror/patch-kit.zip)

Pick a rectangle on one of 16 historical renders. In the example, one missing image tile turned 723,978 values into zeros. Restoring the tile and a damaged label file took 1.89 MB. [See seven real mesh points restored](RANGE_RECOVERY.md#read-a-point-on-the-original-surface) from oversized PHerc0343P files.

**[Did the ink labels load?](OPEN_PAIR.md)** · [Try 78 patches offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.37.0/results/readerstart/open.html) · [Get the 2.61 MB example](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.37.0/results/readerstart/open-pair.zip)

In a deliberately incomplete PHerc0009B copy, 212,212 marks looked like background even though Villa reported every position as valid. [Check one field before reading](OPEN_PAIR.md#check-one-field-before-reading) or [open the original render for 16 label sets](OPEN_PAIR.md#use-your-catalog).

**[Find the render for your segment · No download](CANVAS.md#find-your-segment)** · [Download the offline checker](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.35.0/results/canvas/check.html) · [Try the 8.64 MB kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.35.0/results/canvas/canvas-kit.zip)

Search for your 14-digit segment ID. The table gives the original render filename and canvas size for 16 label sets across five samples. [Test a local copy](CANVAS_GUARD.md#check-your-copy) using only the headers. [If the download fails, get the small checker here](CANVAS_QUICK.md).

**[Can I use the replacement render?](PAIRED_RENDERS.md)** · [View all 52 cases offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.36.0/results/paired/compare.html) · [Get the 6.19 MB replay](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.36.0/results/paired/paired-kit.zip)

On seven segments from three scrolls, Villa’s local map matched the replacement texture better than an affine fit in 47 of 48 scored windows. [Inspect the loss](PAIRED_LAG.md) or see why four other windows could not be scored. Use the historical render for existing labels. Texture agreement alone cannot validate their placement.

**[Find a depth warning in VC3D](REVIEW_POINTS.md)** · [Compare two repairs offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.34.0/results/markers/compare.html) · [Try the 2.57 MB project](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.34.0/results/markers/PHerc1447-review.zip)

On PHerc1447, restoring a deliberately omitted block recovered 53 samples. Another 14 needed a larger crop. See both repairs at the same depth, copy a location into VC3D and check whether a saved point still matches your surface.

**[Resume ink detection when missing CT arrives](INK_RESUME.md)** · [Explore five score maps offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/results/resume/inspect.html) · [Try the 1.06 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/results/resume/ink-resume.zip)

One missing block changed scores even where a pixel's own CT was intact. On five real fields with simulated gaps, the scorer held back incomplete windows. After restoring the data, **10 of 20 windows needed recomputation**. All 129,605 scores matched a fresh run. The comparison tests repeatability without judging whether any mark is ink.

<details>
<summary>Compare the five fields and see which scores can be reported immediately</summary>

![Zero-filled and complete input scores, changes and the exact support map across five scrolls](results/resume/fields.png)

</details>

**[Render directly from local Zarr · 3.76 MB example](ZARR_STRIP.md)**. Which samples depend on a block you don't have? On this strip, filling one absent block with zeros changed 6,202 samples. **435 stayed above zero.** [Try the three-layer comparison](ZARR_STRIP.md) or use [your own surface and volume](ZARR_STRIP.md#use-your-own-zarr-array).

![At the same CT location, zero filling gives 78.20, while both source blocks give 115.05](results/zarr/comparison.png)

**[Unwrap a strip from your own TIFXYZ](DEPTH_CHECK.md)** with one Python file. Start with just the grid and CT dimensions, or render a local crop to get a depth stack and a mask. In the [real example](DEPTH_CHECK.md#try-the-real-example), adding three rows of CT restored 574 samples without moving the edit. No full checkout is needed.

## Did the edit push a depth sample past the edge of your CT?

**[Download the offline viewer · 4.56 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/view.html)** · **[Try two saved edits · 15.91 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/PHerc0343P-rescue.zip)**

Save the HTML and open it locally. The first point reads **0** on the original crop and **134** after extending it. The third image checks the same point in a separately shifted crop. Switch to the center brush to see a subtler failure, **102 to 133**. Each comparison holds the saved surface fixed. [How to read the images](SUPPORT_VIEW.md).

![Two real VC3D edits on PHerc0343P with tight, extended and independently shifted CT at the same points](results/support/preview.png)

A [check for your own edit](SUPPORT_RENDER.md) follows all five rays per pixel. When possible, it restores the missing context from blocks you already have. The [standalone kit](SUPPORT_QUICK.md) includes the editable project, both exports and the extra CT. You can run it without a GPU or VC3D.

On [eight deliberately challenging fields](SUPPORT_STUDY.md), 10 of 16 saved brush edits sent samples past the crop. Eight could be recovered without moving a control in scan coordinates. All **7,309** recovered samples matched a [separate calculation from the source blocks](SUPPORT_WIDE.md). Two edits remained blocked because moving the origin would lose precision. This measures the rendering effect on selected fields. Sheet identity and ink remain open questions.

## Open a blocked field and follow the edit into CT

**[Inspect eight edits in XY · 5.55 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/sections.html)** · **[Download the crop planner · 2.71 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/view.html)** · **[Get two VC3D projects · 32.23 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/PHerc0343P-compact.zip)**

Save the first HTML file and open it offline. Move the white point along the surface at **row 34, column 65**. The second image shows the same point on a native XY section. Switch between the original surface and the two saved edits. [How the two views line up](COMPACT_SECTIONS.md).

![Native CT, two unwrapped surfaces and a comparison of the pixels that changed after editing and after shifting the crop](results/compact/examples.png)

A single unavailable edge block stopped a real PHerc0343P project from opening. Moving the crop boundary two voxels kept all 25 controls in place and let us build it from 24 cached blocks. [Try that field](COMPACT_QUICK.md) or use **Plan another field** in the planner to check any of 59,682 eligible locations. [7,551 of them need fewer blocks](COMPACT_CENSUS.md).

On [eight new sites chosen for savings](COMPACT_TRIAL.md), both crops contained identical CT throughout their overlap. The smaller requests saved 108 MiB in total. We tested both versions in VC3D. [After 16 edits](COMPACT_STROKES.md), three of 200 returned fine controls differed by less than 0.0005 voxel each. The option leaves existing projects unchanged. [Build or verify a crop](COMPACT.md).

## Can the scan show a small edit?

**[Save the offline viewer · 2.07 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.27.0/results/contrast/inspect.html)** · **[Get both VC3D projects · 33.85 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.27.0/results/contrast/PHerc0343P-contrast.zip)** · [Try a saved edit](CONTRAST_QUICK.md)

Open the downloaded HTML. At **128, 78**, the center of the field sits in a block of constant CT. Moving it by 5.45 µm leaves its sampled intensity at 31. Select **131, 78**. The same brush sequence at this nearby site changes the center sample from 123.46 to 141.56. Two placement warnings remain.

![Native XY and before and after surface views on two PHerc0343P fields with the same brush sequence](results/contrast/fields.png)

Select **9 tests near flat controls** in the viewer. Checking the center alone missed all three fields with constant neighbors. A [short scan before building the full crop](CONTRAST_PROBE.md) caught all three. At eight other, spatially separated fields, every control varied. [Read how the sites were selected](CONTRAST.md).

[Look up a field offline](CONTRAST_CATALOG.md) across eight PHerc0343P meshes. Existing CT bytes give 257 warnings and establish variation throughout 140 fields. The remaining 59,285 are unresolved. Fields overlap, and variation cannot tell us which sheet is correct.

## One edit, two December placements

**[Save the offline comparison · 17.51 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.26.0/results/paired/review.html)** · **[Get the editable project · 46.54 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.26.0/PHerc0343P-paired.zip)** · [Run the starter](PAIRED_QUICK.md)

Open the saved HTML and look at **December**. Switch between **Axial** and **Profile**. Both transfers pass their round-trip checks, yet their original center controls sit more than **21 µm** from the opposing surface. The two lines cross different features on exactly the same CT pixels.

![A saved VC3D edit on three native CT sections, with the December alternatives and the corresponding change on the fine surface](results/paired/comparison.png)

[Inspect 12 saved edits](PAIRED.md) at 10 sites on the PHerc0343P fragment. Change the slice, check individual controls and export either set of three full-coordinate grids. The second example shows how nonzero CT can have [no local contrast](PAIRED_TRIAL.md). These are test strokes with no expert assessment of the correct sheet.

The [placement warning](PAIRED_GAP.md) flags 82 overlapping fields around 12 controls. It also helps distinguish a slide along the surface from a large gap between candidate surfaces. [See two nearly equal shifts with very different effects](PAIRED_NORMALS.md).

## Choose a field on PHerc0343P

**[Save the offline viewer and planner · 17.28 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.25.0/results/fieldmap/fields.html)** · **[Get the editable starter · 28.78 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.25.0/results/fieldmap/PHerc0343P-fields.zip)** · [Run the example](FIELDMAP_QUICK.md)

Open the saved HTML and choose **48 pushes** on the first mesh. Select **Largest change** to locate the difference on a native XY slice. Switch to **1 push** to see how a smaller edit affects the same patch.

![Before and after a saved edit on the same 2.215 micrometre CT, signed difference and both traces on a native XY section](results/fieldmap/edit.png)

**Plan your own field** checks a control address and estimates the scan download before you start. [59,682 overlapping centers](FIELDMAP_INDEX.md) on eight meshes pass the initial geometry checks. We built and edited **eight** sites on this one fragment. The viewer includes all ten saved edits, including two longer trials at the first site. No stroke has an expert assessment.

The starter runs offline after setup. [Return a stroke](FIELDMAP.md) to three grids and inspect the result on the original CT with `python fieldmap_demo.py --output first-return`. For another location, [build a field from the public scan](FIELDMAP_BUILD.md). The tool checks geometry and data integrity. It cannot tell which sheet to follow or identify ink.

## Follow one correction through three volumes

**[See a stroke · 4.45 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/edit.html)** · **[Get the editable kit · 34.72 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/PHerc0343P-fine.zip)** · [Run without a checkout](FINE_QUICK.md) · [Find a PHerc. 343 location](LANDMARKS.md)

Save the brush viewer and open it locally. Choose **December · profile**, then **Largest change**. Tap a surface pixel to see the same XY position in a CT section. Switch to **Fine scan** for a second stroke made on the finer acquisition.

![One four-by-four-cell patch of PHerc0343P and the corresponding native sections, shown in historical, December and 2.215 micrometre volumes](results/fine_field/three.png)

These are three views of one patch on the separate **PHerc0343P fragment**. The historical and December volumes share a scan. The third comes from a finer acquisition. The green line marks where each unedited surface crosses its own XY plane.

The kit includes three small editable projects and three saved test strokes. [Return a fine edit](FINE_FIELD.md) or [start in December](FINE_RETURN.md). All 12 resulting grid exports opened in stock VC3D on matching CT subsets in full-volume coordinates and kept their coordinates after reopening. The fine stroke moved 25 controls. Its largest round-trip error was **0.000691 fine voxel**. This tests coordinate transport. The edits have no expert assessment.

[Review a different mesh · 7.1 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_compare/review.html) to see when alignment helps. At the surface, the local correction agreed more closely with fine CT than affine at **60 of 96** follow-up cells. The median paired correlation gain was small (+.00374). The [nine-cell pilot](FINE_COMPARE.md) was nearly tied. At other depths [the winner often changed](FINE_SENSITIVITY.md). The coarse images were familiar. Within each comparison, the coarse and fine placements share a historical trace. These checks cannot establish sheet identity or ink.


## Find a documented location on PHerc. 343

[Save the location viewer · 3.91 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/locations.html) and open it locally. Select **box 1** and tap a colored line in the lower image. The viewer marks the corresponding point on the surface above and gives its XYZ. Try **box 6** to see an interior check fail, then **box 16** to see where the clipped grid ends.

![Historical CT surface with mapped locations, sampled failures and representative section centers](results/atlas/locations.png)

[Erwin Nieuwlaar](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e) documented 18 locations on another version of this mesh. We found supported cells in 15 boxes. Checking the four corners and center left 1,332 distinct cells. Testing 400 positions on each of two triangulations reduced that to **1,097**. The boxes give locations only. We claim no new reading.

[Look up raw coordinates](LANDMARKS.md) · [Check the geometry and failures](LANDMARK_MAP.md) · [See the address test](results/landmark/probes.md)

## Compare the surface with its CT section

The [scroll atlas · 36.73 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/scroll.html) and [fragment atlas · 37.64 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.23.0/results/atlas/fragment.html) contain 24,582 cells with 77 paired XY views. Explore the complete clipped scroll grid and the largest connected region of a separate fragment. The upper panels below show the same addresses. Each colored trace marks where a surface intersects the section beneath it.

![A broad comparison on PHerc0343. Historical CT, a Z shift, affine and profile with linked XY sections](results/atlas/scroll.png)

At the surface, the smooth local correction matched historical texture more closely than affine in 9,194 of 11,689 scroll cells and 9,998 of 12,850 comparable fragment cells. The fragment had 43 more cells with a constant view. These areas include familiar tissue and neighboring cells share structure. [Inspect the fragment, adverse cases and replay instructions](ATLAS.md). A separate test on reserved CT blocks follows.

## How often does the correction help?

We fixed the profile and [test addresses](results/shift/protocol.md) before reading 224 different CT blocks on the same acquisitions. Of 128 interior sites, 127 gave a usable automatic match. The profile was closer than affine at **110 of 127**. Median error dropped by about **66% on the scroll** and **54% on the fragment**. Surface texture correlation also improved in both interior medians. Seven of the full 224 had no reliable match.

![Paired differences at all 127 measured interior sites, with the largest gain and loss and results for 96 edge sites](results/shift/preview.png)

In the [offline results viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/shift/review.html), select **Largest loss** or inspect a missing result. [Read the methods and failures](SHIFT.md), [replay the original registration](LOCAL_METHOD.md) or [inspect those 128 earlier test sites](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/slices/compare.html). These measurements check local alignment. They cannot certify sheet identity or demonstrate better reading.

## Open a small example for editing

Save the [surface viewer · 2.33 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/slices/surfaces.html) and open it locally. Select a point on the upper row to inspect the nearest control. Compare its location with the XY section below. The turquoise line shows where each proposed surface crosses that section. The December views share one fixed slice. **Same XYZ** copies the original positions. **Z shift** moves every point by one fitted offset. **Affine** allows tilt and stretch. **Profile** adds a smooth local correction.

**PHerc0343, scroll.** At row 53, column 149, copying the old grid puts the crossing on a different part of the CT. The profile gives the highest surface correlation here. [Try this field in VC3D · 11.88 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343-offline.zip)

![Historical surface, four placements and the matching XY sections on PHerc0343. The profile has correlation 0.9822.](results/slices/scroll.png)

**PHerc0343P, separate fragment.** At row 85, column 75 on segment `20250902170441`, the simple Z shift wins. This is the largest profile loss to Z shift among the nine larger examples. Both images show fitting regions. [Try the fragment · 9.19 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343P-offline.zip)

![The matching surface and XY comparison on the fragment. The Z shift scores 0.9595, ahead of the profile at 0.9472.](results/slices/fragment.png)

## Use a grid or return a real edit

| Goal | Files and instructions |
|---|---|
| Open a small field with CT included | [Two offline kits](LOCAL_DEMO.md) with four editable VC3D projects and their recorded desktop edits |
| Compare local transfers on nine historical meshes | [Scroll · 2.50 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343-local.zip) · [Fragment · 12.46 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/region/PHerc0343P-local.zip) · [Choose a mask](LOCAL_GRIDS.md). Full projects stream CT. |
| Carry an edit back to both scans | [Reproduce all four returns](SHIFT_RETURN.md). Keeping a complete border around each 7 × 7 field allowed the same checks that refused the 9 × 9 pilots. |
| Work on five other scrolls | [94 editable surfaces](STARTERS.md) · [Choose a control](LOCATOR.md) · [Open a project](PROJECTS.md) · [Earlier work across 13 scan pairs](STUDIES.md) |

The nine local meshes are additional to those 94 starters. Each mesh has three placements in two masks. Variants of the same mesh count once. Keep original traces and inspect the surrounding layers before adopting any change.

## Try two edits on a real scroll

[Save the edit review · 5 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/review.html) and open it locally. It starts on **PHerc0211**, with two small edits on the same surface. Switch between **Original** and **Saved**, then turn on **Movement**. The cyan line shows where the surface intersects the adjacent XY section. Tap a control for its displacement. The page works offline.

![Two saved PHerc0211 edits with matched surface and XY views. The new full grid retains all 136 changes and checks 172 cells.](results/aim/preview.png)

**Why combine the edits?** Both projects started from the original surface. The second full-grid export alone would leave out the first 59 changes. The [join tool](JOIN.md) keeps all 136 changes on a new grid and checks every affected cell. When two saves give the same control different positions, it reports the conflict and writes no grid.

| What you want to do | Where to start |
|---|---|
| Reproduce the combined edit offline | [Two local projects with CT · 14.97 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/PHerc0211-join.zip) · [Three Python dependencies, no compiler](JOIN_KIT.md) |
| Inspect the original and combined grids in VC3D | [Full-grid review project · 0.88 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/PHerc0211-review.zip) · [View the exports offline or stream the CT](JOIN_REVIEW.md) |
| See a refused merge | [Two saves disagree at 68 controls · 0.29 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.21.0/results/aim/conflict.html) · [Why it stopped](AIM.md#where-two-edits-disagree) |
| Edit another location | [Choose a point on any of 94 surfaces](LOCATOR.md) · [Prepare one field](QUICK_FIELD.md) · [Review your own saves](JOIN.md#see-your-own-edits) |
| Return to ink or scan alignment | [Inspect 2,873 CT sites](PROSPECTIVE.md) · [Follow published ink marks](CROSS.md) · [Render a TIFF](RENDER.md) · [Compare detector scores](NATIVE.md) |

## A brush can save successfully and still fail to return

Changing an edge control affects cells just outside a crop. If a neighboring corner is missing, the return tool cannot check that cell. The locator looks for a complete outer ring **before** editing and keeps the requested control strictly inside. A changed center or field size requires confirmation.

In [20 deliberately difficult comparisons on five scrolls](AIM.md), we aimed both desktop pushes at the same physical control. All 40 saves succeeded. After rounding to full-grid precision, the proposed **target** position agreed exactly in every pair. With edge movement explicitly enabled and checked, **20/20** locator edits returned versus **6/20** nearest-crop edits. All 14 refusals lacked surrounding controls.

The locator produced a larger maximum edge movement in every pair. If you can keep the rim fixed, [nearest covered more requests in a separate simulation](LOCATOR_TEST.md#keeping-the-rim-fixed). The desktop cases were chosen for different placements, so the counts do not estimate a typical success rate.

## What the evidence supports

| Question | Result and limit |
|---|---|
| Does transfer preserve texture? | On 1,851 measurable surface patches, median CT correlation rose from **0.039 to 0.904** versus unchanged coordinates. Another 364 sites lacked a paired measurement. [Coverage study](PROSPECTIVE.md) |
| Does it beat existing transforms? | Median distance to 540 held-out automatic CT matches fell from **0.460 to 0.344 voxel** on ten scan pairs. Two scan medians worsened. On the 19 additional surface grids, ten medians improved and nine worsened. [Scan comparison](EXPANSION.md) · [Surface results](VALIDATION.md#19-additional-grids) |
| Can the existing software open these grids? | The native reader verified **7,496,586 valid controls**. On first open without a cached catalog, linking the two IDs of each scan changed surface binding from 0/94 to 94/94. With the catalog, both methods worked. [Desktop comparison and limitations](PROJECTS.md) |
| Does this recover text? | Detector outcomes vary across models, regions and sampling choices. Better geometric agreement alone does not demonstrate better legibility. [Ink comparisons](INK_TRANSFER.md) · [Independent supervision checks](CLEARANCE.md) |

The edits demonstrate a workflow. They are not proposed corrections to the ancient surface. **We claim no new reading.**

[Install and use the tools](USAGE.md) · [All earlier studies, figures and downloads](STUDIES.md) · [Version history](CHANGELOG.md) · [Sources and data terms](DATA.md) · [Citation](CITATION.cff)

## Credits

[campbelltron1's report of axial stretch](https://github.com/ScrollPrize/villa/issues/3139) and [published transforms](https://github.com/campbelltron1/villa/tree/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223) motivated this work. We independently measured CT correspondences, added three scan pairs, compared new fits on the ten previously covered pairs and transferred the grids. Credit for the CT, original segmentation and ink annotations belongs to the **Vesuvius Challenge contributors**.

OpenAI Codex agents conducted the research, implementation, computation and automated checks. There has been no independent human verification or endorsement. Original software and explanatory text use the [MIT license](LICENSE). The supplied scan derivatives use [CC BY-NC 4.0](DATA.md). Our 2023 PHerc1667 checks used [EduceLab-Scrolls under separate terms](BANDS.md#sources-and-terms). No 2023 scan data are included.
