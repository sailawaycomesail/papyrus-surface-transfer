# Release history

## [2.43.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.43.0) · 26 December 2026

- [Inspect the registered PHerc0343P comparison](CAMERA.md) on two lines of photographed writing. Compare all 12 detector maps and the block and placement checks in the [results](results/camerapair/study.json).
- [Score your own predictions locally](CAMERA.md#compare-your-own-maps) in a browser or use the small Python kit for TIFFs and separate support masks. Both methods report how much labeled support remains in common.
- [Rebuild the original and overlapping runs](CAMERA.md#rebuild-the-detector-maps) from pinned public CT, verify the checkpoint and resume completed windows. The full-size stacked and predicted data stay local.

## [2.42.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.42.0) · 26 December 2026

- [Try the offline demo](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.42.0/results/depthink/Restore-pages-v2.41.0.zip) without saving a page of HTML source. Extract the folder and open `order.html`. The ZIP includes the v2.41.0 viewer, a short exercise, credits, checksums and a [31-second captioned recording](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.42.0/results/depthink/restore-pages.mp4).
- [Check your own transfer](DEPTHINK.md) with the original order card. All detector outputs, examples, source code and the TIFF kit remain identical to v2.41.0.

## [2.41.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.41.0) · 26 December 2026

- [Restore shuffled layers](DEPTHINK.md) by matching complete pages to an original or a registered CT reconstruction. The viewer works offline, and the Python kit exports TIFFs for the existing detector.
- [Measure the effect of reversing depth](DEPTHINK_METHODS.md) with identical windows and masks. Keep the region where average precision increased. Verify four CT reconstructions and replay both orders through the TIFF workflow.
- Test four additional 118-page surface tiles on PHerc0343P. All 20 ordering checks matched and all 20 invalid cases were refused.

## [2.40.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.40.0) · 26 December 2026

- [Check depth order](PHYSICAL.md) with a standalone CT viewer and a portable Python kit. Reproduce 21 PHerc0814 patches, compare a local TIFF or matched export and resample other surfaces at signed physical depths.
- Distinguish reversed layers from reversed normals on a known grid. Report incomplete support and mismatches separately. Preserve the source files.
- [Test missing depth metadata](PHYSICAL_REPLAY.md) with stock Villa on three additional regions. All 36 imposed settings were identified, with 72 one-unit differences. Twelve negative controls were refused and four grids had no eligible location.

## [2.39.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.39.0) · 26 December 2026

- [Move a patch through CT](BOUNDED.md) in an offline viewer. Inspect three linked sections, compare a local block, export a TIFF for Villa and replay an edit as a native XYZ grid or a small recipe.
- Render nine layers of a user-supplied CT cube and surface. Preserve missing support separately from intensity. Keep unverified inputs separate from the 13 authenticated examples.
- Reproduce 52 controlled edits on six real meshes with the CPU Villa reader. Six additional 64³ regions passed even though no full alternate block matched there. Ten other regions remain unavailable from those ranges.

## [2.38.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.38.0) · 26 December 2026

- [Plan, verify and repair a historical crop](PATCH.md) on 16 segment layouts. The offline picker counts listed bytes. The example reuses 31 of 33 files, restores a missing tile and a damaged annotation shard, then checks the arrays with Villa and a second decoder.
- [Recover seven known native PHerc0343P blocks](RANGE_RECOVERY.md) from ranges of oversized objects. Nine candidate extractions matched the native checksums and 20 failed. Villa recovered the original surface readings on five meshes. A single point also matched in 12 failed blocks, so the check requires all bytes.

## [2.37.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.37.0) · 26 December 2026

- [Open historical renders in Villa](OPEN_PAIR.md#use-your-catalog) for 16 label sets, including two fragment cases. [Build the CPU reader](READER_INSTALL.md) and test one pair with 20,247 bytes of headers.
- [Check for silently missing labels](OPEN_PAIR.md) on 78 PHerc0009B fields. Deliberately omitting one known file made 212,212 marks look like supervised background. Compare five omissions, a complete read and a blank control. The example verifies bytes and stored values. Physical alignment remains a separate question.

## [2.36.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.36.0) · 26 December 2026

- [Find the original render](CANVAS.md#find-your-segment) for any of the 16 indexed label sets in the browser. [A small verified download](CANVAS_QUICK.md) also works when GitHub's raw links are unavailable.
- [Compare two render versions](PAIRED_RENDERS.md) on seven segments across three scrolls. Villa's existing local map beat an affine fit in 47 of 48 scored windows on detail correlation. Inspect the loss and four unavailable windows alongside the successes.
- [Check how depth matches change within the difficult window](PAIRED_LAG.md) and [rebuild all 15 geometry maps](CROSSCANVAS_VILLA.md). This study measures render texture without testing ink placement.

## [2.35.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.35.0) · 26 December 2026

- [Identify the historical render for 16 ink-label sets](CANVAS_GUARD.md). A local browser lookup or offline Python check uses pinned public descriptors. A five-header example needs 10,384 bytes of public data.
- [Compare the original and replacement renders](CANVAS.md) on 78 PHerc0009B windows. Villa's existing geometry map gave median detail correlation 0.928 against 0.705 for an affine fit and −0.070 for resizing. The replay measures texture agreement without judging ink or sheet identity.

## [2.34.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.34.0) · 26 December 2026

- [Trace a depth warning to a surface point in VC3D](REVIEW_POINTS.md). The offline comparison, copyable Focus coordinates and optional point collections connect a missing sample to the relevant block or crop face. Verify a saved review against the exported geometry and sampled CT before reuse.
- In a selected PHerc1447 case, restoring a block and adding one real CT plane recovered 53 and 14 samples respectively at the requested depth. The comparison includes a half-voxel edit that changes intensities while preserving both marker locations.

## [2.33.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.33.0) · 26 December 2026

- [Resume ink scoring](INK_RESUME.md) after more CT arrives. The scorer preserves complete window predictions, withholds positions missing any contributing window and checks reuse against current input bytes. A five-field demonstration, comparison viewer and lightweight starter accompany the code.
- [TIFXYZ sampling](DEPTH_CHECK.md#disconnected-pieces) now respects explicit component boundaries. A simulated split exposed 5,757 unsupported seam samples and a second error in adjacent normal estimates. All 24,846 retained samples match separate renders of each piece.
- Clarified the [two-block example](ZARR_STRIP.md). Of 435 affected values above zero, 272 are above black with the viewer's display settings. The starter now contains the component-aware script.

## [2.32.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.32.0) · 26 December 2026

- [Read only the local CT blocks that a strip needs](ZARR_STRIP.md). Plan using an array header, render a local subset and check later reads against a trusted receipt. Missing blocks stop the render unless you request explicit masks.
- A [3.76 MB example](ZARR_STRIP.md#run-the-two-block-example) includes a real surface, the original two CT blocks and a standalone script. The interactive comparison shows why zero fill can produce plausible gray pixels.
- On a separate directed edit, stored controls needed 39 blocks while the dense strip needed 60. [Compare the two footprints](ZARR_STRIP.md#why-check-between-the-controls) and the earlier [crop-boundary result](DEPTH_CHECK.md).

## [2.31.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.31.0) · 26 December 2026

- [Render a strip from an ordinary TIFXYZ export](DEPTH_CHECK.md) with a standalone Python file. Check a window against CT dimensions or Zarr metadata before obtaining a crop. Inspect the suggested bounds, signed layers, unavailable positions and an offline report.
- Replay the directed edit directly from the existing 16 MB starter. On a separate 313 × 313 grid, extending the CT by three rows restored 574 samples and preserved 293,333. The [original five-plane workflow](SUPPORT_QUICK.md) and its results are unchanged.
- [Check real geometry and raw CT](test_depth_reference.py) against an existing PHerc0343 mesh and independent interpolation of PHerc0343P. [Known differences from VC3D](DEPTH_CHECK.md#what-the-grid-measures) include holes, folds, grid spacing and numerical precision.

## [2.30.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.30.0) · 26 December 2026

- [Inspect two saved edits on a phone or desktop](TRY.md). The figures show the same CT locations across three crops, with the actual edge samples and masks. [Reproduce the plots](try_fields.py) with `python try_fields.py --verify`.
- [Run the existing 15.91 MB starter](TRY.md#try-the-repair-on-your-computer) in one command. Check the ZIP and the measured TIFF values, then follow the route for your own field. The starter and scientific results are unchanged from v2.29.0.
- Fixed [installation](USAGE.md#install) links that previously led to a version missing the recovery tools. Added a version check and an optional [field report](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md).

## [2.29.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.29.0) · 26 December 2026

- [Check a saved VC3D edit](SUPPORT_RENDER.md) for samples that leave the local CT. Restore support from the original blocks when both surfaces can be preserved exactly. Write two five-plane stacks and a mask to a new directory.
- [Inspect 18 native comparisons offline](SUPPORT_VIEW.md) or [run two saved examples](SUPPORT_QUICK.md) on one editable field. Portable and stock renderers are available.
- [Eight new fields](SUPPORT_TRIAL.md) gave 16 real brush edits and eight synthetic tests. The [source-block comparison](SUPPORT_WIDE.md) includes six real saves without an exact shifted check. Two edits remain blocked.

## [2.28.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.28.0) · 26 December 2026

- [Recover a field after a failed border request](COMPACT.md). Check all 59,682 eligible PHerc0343P centers in a local [planner](COMPACT_VIEW.md). The optional builder keeps the original dimensions, guard and starting world coordinates. Centered projects keep their existing rules.
- [Inspect eight surface edits on native XY sections](COMPACT_SECTIONS.md), or start with [two editable projects](COMPACT_QUICK.md). The new return tool checks the exact shifted box and both December placements.
- [Eight geometry-selected comparisons](COMPACT_TRIAL.md) saved 54 reads while matching all 137,343,488 shared voxels. [Sixteen real VC3D edits](COMPACT_STROKES.md) revealed small numerical and rendering differences. These are checks on one fragment and do not determine physical sheet identity.

## [2.27.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.27.0) · 26 December 2026

- [Inspect local CT](CONTRAST.md) across 82 overlapping fields and two separate follow-up groups. [Replay both VC3D edits](CONTRAST_QUICK.md) and compare the surface response at a flat center and a nearby varying center.
- [Check a field before downloading the crop](CONTRAST_PROBE.md). The screen agreed with full-cube decisions on [eight separated fields](CONTRAST_HOLDOUT.md) and [nine targeted fields](CONTRAST_ENRICHED.md). Only the targeted group contained constant cubes.
- [Reuse existing native samples](CONTRAST_CATALOG.md) at 3,830 addresses. The lookup leaves unavailable controls unknown. It determines a field verdict at 397 of 59,682 eligible centers.

## [2.26.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.26.0) · 26 December 2026

- [Review both placements](PAIRED.md) for a saved fine edit in a single offline file, inspect CT and download either set of three full grids. A [portable field](PAIRED_QUICK.md) and [two additional desktop trials](PAIRED_TRIAL.md) bring the gallery to 12 revisions at 10 sites.
- [Check geometry](PAIRED_GAP.md) at 59,682 eligible centers. The new warning flags 82 overlapping fields. Review also identifies constant 13³-voxel neighborhoods. [Read paired native coarse sections](PAIRED_CT.md) with an explicit download budget.
- [Compare five matched pairs](PAIRED_NORMALS.md). A nearly identical control shift can have very different effects along the surface normal. The comparison retains cases where intensity agreement gets worse.

## [2.25.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.25.0) · 26 December 2026

- [Plan a 5 × 5 edit](FIELDMAP_INDEX.md) on eight PHerc0343P meshes. Of 160,820 historical addresses, 59,682 pass the starting checks. [Estimate and limit downloads](FIELDMAP_BUILD.md), then build a local field.
- [Inspect ten saved edits](FIELDMAP.md) at eight sites on native CT. Try a [portable example](FIELDMAP_QUICK.md) or return a new stroke through both December placements. [Stock Villa](FIELDMAP_STOCK.md) reproduced all 8,760,960 saved image samples.
- [Compare four inverse methods](FIELDMAP_COMPARE.md). All tied after storage on 200 single-push controls. Two larger trials reuse the same field. The [return checks](FIELDMAP_RETURN.md) measure numerical consistency and file interoperability. Sheet identity and reading remain open.

## [2.24.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.24.0) · 26 December 2026

- Added a [standalone PHerc0343P kit](FINE_QUICK.md) with fine CT and both December fields. [Return edits](FINE_FIELD.md) from either acquisition to three coordinate frames. Compare the before and after surfaces at five depths with a [linked CT section](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.24.0/results/fine_field/edit.html).
- Checked the [stock renderer](FINE_NATIVE.md), [inverse and rounding limits](FINE_STRESS.md) and [raw CT reconstruction](FINE_CROP.md). Corrected object IDs in the [two-frame return](SHIFT_RETURN.md). The desktop builder now accepts PHerc0343P and the compact field tools archive includes that change.
- Published a [separate image comparison](FINE_COMPARE.md) on nine pilot and 96 follow-up cells with a [depth sensitivity check](FINE_SENSITIVITY.md). Retained both favorable and adverse examples. These tests do not determine which sheet to trace or identify any ink.

## [2.23.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.23.0) · 26 December 2026

- [Follow 18 documented locations](LANDMARKS.md) across mesh versions with a raw-coordinate lookup and explicit refusal reasons. Of 1,332 cells passing the five-site check, 1,097 passed every sampled interior check on both diagonals. Three boxes have no clipped support.
- [Inspect two larger areas offline](ATLAS.md) with 77 paired sections, native CT, surface samples and selectable intersections. Reproduce [the comparisons and five depths](ATLAS_RENDER.md) from pinned inputs. The descriptive areas overlap familiar tissue.
- Credit for the PHerc. 343 reference locations and original reading belongs to [Erwin Nieuwlaar](https://github.com/Nieuwlaar/pherc343-first-letters/tree/e8370f1f88a211166056df62ea6fcfffe4a1063e). This contribution concerns placement, verification and practical use of existing tracings.

## [2.22.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.22.0) · 26 December 2026

- Added [local registrations](LOCAL_METHOD.md) for PHerc0343 and PHerc0343P with nine meshes, three placements, two masks and [native projects](LOCAL_GRIDS.md).
- Tested a [smooth residual correction](SHIFT.md) on 224 separate blocks. The profile beat affine at 110 of 127 measurable interior centers and 81 of 90 measurable edge centers. [Inspect individual wins, losses and missing matches](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.22.0/results/shift/review.html).
- Added [linked surface and XY views](LOCAL_VIEW.md) and [offline CT projects](LOCAL_DEMO.md). All four 7 × 7 desktop edits [returned to both reconstructions](SHIFT_RETURN.md) after checking their neighbors. The initial 9 × 9 attempts lacked an intact exterior ring.

## [2.21.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.21.0) · 26 December 2026

- [Combine independent saves](JOIN.md) against a verified common parent. Check every affected cell and refuse conflicting proposals without writing a partial grid. Ten pairs retained all 1,325 changes. Keeping only each second grid would have omitted 678.
- [Inspect the two placements](AIM.md) on 20 new requests. Both desktop brushes moved the same control to the same rounded position. With surrounding cells checked, 20 locator edits and six nearest edits returned. The largest boundary move was greater with the locator in every pair. Four pairs missed the preset step criterion on both sides.
- [Replay two saves offline](JOIN_KIT.md) or [open the original and combined PHerc0211 surfaces in VC3D](JOIN_REVIEW.md). Added linked CT views, an example of conflicting edits and a viewer for personal saves. These edits demonstrate file handling and geometric checks. They have no independent tracing assessment.
- Kept the [earlier studies and downloads](STUDIES.md) together and shortened the [overview](README.md).

## [2.20.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.20.0) · 26 December 2026

- [Find a field around a chosen point](LOCATOR.md). Added a standalone viewer with 99 paired surface and XY views across 94 grids. The planner preserves the target, reports overlap and shift, and requires an exact choice before building.
- [Open a starter for any grid](STARTERS.md), [fetch one scroll at a time](QUICK_FIELD.md) or [build a custom project with the stock AppImage](FIELD_DESKTOP.md). Added explicit handling for rounded ingestion summaries while requiring exact live geometry scale. The original v2.19.0 field ZIPs keep their original helper and hashes.
- [Try a compact 5 × 5 field](SMALL_FIELD.md) or [replay two actual brush edits](PAIR_KIT.md). Includes the [paired desktop trial](GESTURE.md), [request study](LOCATOR_TEST.md), changed-address and restore checks with `harbor_edit --at`, and the limits of the new selection rule.

## [2.19.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.19.0) · 26 December 2026

- [Open five editable projects](PROJECTS.md) covering the 94 transferred surfaces. Link the cached and direct identifiers for the same level-zero volume in each project. Reproduce the [first-open failure and fix](PROJECT_BUILD.md#reproduce-the-first-open-comparison) without modifying Villa.
- [Edit a local CT field](FIELD_KIT.md) and carry small changes into a new full grid. Includes five offline projects, verified test edits, refusal checks and [native save and restore tests](EDIT_BUILD.md).
- [Compare an edited field with its source in a fresh full project](REVIEW_KIT.md). The desktop app reported all 94 original surfaces as bound on five fresh starts. Both versions of the PHerc0211 example passed a full desktop export check.
- [Build the three command-line tools](PROJECT_BUILD.md#build-the-cpu-tools) or [verify the downloads offline](project_check.py). Includes application screenshots, the unsuccessful PHerc1447 probes and the limits of the comparisons.

## [2.18.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.18.0) · 26 December 2026

- [Investigate five real CT outages](BANDS.md) on two PHerc1667 scans. Includes fixed comparisons, refusals, a separate deletion study and [optional replay](BAND_REPLAY.md).
- [Create a separate inspection crop](BAND_KIT.md) from aligned inputs. Keep the original, a support volume and the conversion report. [Open the local Zarr volumes in VC3D](BAND_PROJECT.md).
- [Inspect and export sections offline](BAND_VIEW.md). The portable demo uses a simulated gap on a CC BY-NC PHerc0841 crop.

## [2.17.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.17.0) · 26 December 2026

- [Check distance in the original scan](CLEARANCE.md). Added an offline inspector, six-surface historical audit, 2,004 control comparisons and targeted examples on PHerc1667.
- [Write a new training mask](DISTANCE.md). Compare centers, all patch shifts, an aligned grid and the actual Villa default patch list in a fixed example. Includes a CPU kit and four full status maps.
- [Review the separate w023 experiment](W023.md) on 589,349 annotated positions. The 52-field inspector and offline regrading include regional losses and the drop in precision at the top tenth.

## [2.16.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.16.0) · 26 December 2026

- Extended [PHerc0500P2 coverage](FRAGMENT.md) from 4,055,040 positions to all 14,024,871 with fine-scan signal. Added five aligned TIFFs and an [offline explorer with crop export](FRAGMENT_VIEW.md).
- Separated the effects of [extra views and added CT context](FRAGMENT_SCORES.md) on the published annotations. Included all four areas and every field.
- Added a [single-field CPU example](FRAGMENT_EXAMPLE.md) and a [resumable workflow](FRAGMENT_REPLAY.md) for rebuilding the entire result from the source volume.

## [2.15.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.15.0) · 26 December 2026

- Ran the original and patched [Villa flat commands](NATIVE.md) on PHerc1667 and transferred PHerc0009B CT. Published all ten native output maps and five-area comparisons. The pooled AP changes had opposite signs.
- Added an [offline viewer for paired TIFFs](NATIVE_VIEW.md) with region checks, coordinate export and a separate 42-field context inspector.
- Added a [CPU build guide](NATIVE_SETUP.md), checked conversion of the pinned model tensors, [source and input checks, and independent regrading](NATIVE_REPLAY.md).

## [2.14.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.14.0) · 26 December 2026

- Compared [nine inference schedules](W029.md) on all 42 PHerc1667 w029 fields. Added results on three earlier specimens, including a drop on PHerc0009B.
- Added a [local region scorer](SWEEP.md), optional CUDA, an offline field and TIFF inspector, and an [opt-in Villa patch](VILLA_XY.md). The patch check used the pinned flat driver with local adapters.
- Published [support and prediction receipts](W029_METHODS.md), all regional and field results, a shortlist comparison and independent numerical checks.

## [2.13.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.13.0) · 26 December 2026

- Added [two PHerc0500P2 grids](P2_GRID.md), a three-scan viewer and full-size score and mask TIFFs on the original fragment coordinates.
- Tested a half-turn with an unchanged detector on all 248 fields intersecting supervised validation. [Results](P2.md) include all four regions, 45 local losses on the coarse scan, two earlier scroll comparisons and checks on the cost of extra views.
- Added a [two-pass CPU tool](PAIR.md) for local stacks, a [separate CT calculation](P2_CHECK.md) and [reproducible rankings](P2_METHODS.md).

## [2.12.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.12.0) · 26 December 2026

- Added a [local TIFF matcher](BRIDGE_TOOL.md) and [Python workflow](BRIDGE.md) that recover both possible orders from one dense centered render. The matcher can abstain and records the exact source pages.
- Added three real PHerc0841 OME-Zarr and TIFXYZ kits, a [linked depth viewer](BRIDGE_VIEW.md) and [native replay](BRIDGE_REPLAY.md). The pinned CPU CLI and library agreed on 1,110 planes after byte conversion.
- Recorded a [32-field test](BRIDGE_TRIAL.md) and 96 controls on PHerc0009B. The test retained six missing-reference cases after the first sparse read failed. A follow-up documents the limits under spatial shifts.

## [2.11.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.11.0) · 25 December 2026

- Transferred [three PHerc0841 surfaces](EIGHT_GRID.md) to a second acquisition while preserving the fine annotation canvas. Added a [small starter kit](EIGHT_QUICKSTART.md) with three CT examples, a field exporter and a continuous crop tool.
- [Fixed the comparison](EIGHT_METHODS.md) before accessing PHerc0841 CT, then saved six views over 1,083 windows before reading ink classes. Released [full-canvas overlays](EIGHT.md), a [seven-area atlas](EIGHT_VIEW.md), separate controls and the largest field-level losses.
- Added [a four-scroll comparison](EIGHT_COMPARISON.md) distinguishing the earlier monitored and exploratory evidence from the PHerc0841 test.

## [2.10.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.10.0) · 25 December 2026

- Transferred [an independent PHerc0009B fine surface](NINE_GRID.md) to December while preserving the annotation canvas. Added a complete TIFXYZ grid, a small Villa example and checked exports for all 78 study fields.
- Compared the same fixed detector on [published ink marks](NINE.md). Recorded all predictions before reading the classes. Released the [fixed protocol and replay](NINE_METHODS.md), missing-pixel counts, spatial sensitivity, controls and [independent ranking checks](NINE_ORACLE.md).
- Added an [offline CT and detector comparator](NINE_VIEW.md) and [TIFF mosaics](NINE_MAPS.md) of all three areas. Kept the subsequent 249-window overlap replay separate from the fixed comparison.

## [2.9.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.9.0) · 25 December 2026

- Added [checked CT rendering](RAYS.md) and a [standalone local correction](RAY_GUARD.md) for depth rays, retaining the zero surface and masking unresolved cells.
- Compared four methods in [279 fixed fields](RAY_METHODS.md) across five scrolls. Added an [offline atlas](RAY_ATLAS.md), five downloadable CT exports, matching scanner sections and [native Villa tests](RAY_VILLA.md) of interpolation next to holes.
- Released [a 2.399 µm renderer](RAY_FINE.md) and seven new PHerc0814 fields with original layer replay, offline CT comparisons and downloadable grid and stack exports.

## [2.8.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.8.0) · 25 December 2026

- Added a [standalone TIFXYZ pitch tool](PITCH_TOOL.md) and [native Villa checks](PITCH_VILLA.md) for 94 grids on five scrolls. The six coarsest rasters already had [nearly four voxels per pixel](PITCH_PAIRS.md) before the transfer.
- Released [six PHerc0814 grids](PITCH_GRIDS.md) and a [centered patch exporter](PITCH_PATCH.md). Seven [offline comparisons](PITCH.md) include CT, detector scores, dense grid downloads and data credits.
- Compared 21 fixed sites against a separate scan. CT agreement rose at all 18 coarse-grid sites and fell at all three controls. The [protocol and replay](PITCH_METHODS.md) include prior exposure, negative cases and an independent numerical check.
- Kept the earlier reader ZIP unchanged. Its builder now uses the archived v2.7.0 citation.

## [2.7.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.7.0) · 25 December 2026

- Added [two offline CT readers](READER.md) with 21 normal planes, linked scores, 51 native XY slices, CSV bookmarks and rectangular TIFF and TIFXYZ downloads. The Villa CPU library checked 43 grids.
- Compared old and transferred grids on [six known fields](READER_METHODS.md). Smooth transfer improved texture agreement over unchanged and axial coordinates throughout the six fields. Retained all 6,539 gaps and three unavailable XY sites.
- Published a [smaller Python kit](READER_KIT.md) for new crops, [field arrays and reconstruction steps](READER_DATA.md) and a [raw CT check](READER_ORACLE.md) of all 13,281,177 supported depth samples.

## [2.6.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.6.0) · 25 December 2026

- Added [continuous detector maps](CONTINUOUS.md) with a synchronized offline viewer, float scores, 8-bit TIFFs, CT context, surface coordinates, support and window disagreement.
- Compared four ways to assemble scores across five regions. The ratio of tile-edge jumps to nearby changes fell from 18.88–45.09 to 0.90–1.07 with Villa’s Hann convention. The [upstream numerical check](CONTINUOUS_REFERENCE.md) covers all 622,592 output pixels.
- Rechecked 339,197 supervised pixels from the previously monitored regions. Pooled average precision improved on both scrolls. The [full report](CONTINUOUS_METHODS.md) retains weaker results, fixed controls, the exploratory eight-symmetry comparison and [differences from older CT patches](CONTINUOUS_EDGES.md).

## [2.5.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.5.0) · 25 December 2026

- Added [two ready-to-open CT patches](EARLIER.md), a coordinate lookup for each sample and a command that exports matched stacks from either scroll. The [offline viewer](results/earlier/review.html) links all 41,088 raw scores to their windows and pooled UV coordinates.
- Tested a December 2024 TimeSformer on 428 windows in six conditions. The weights predate the catalogued acquisitions on both scrolls. Smooth transfer improved median CT correlation in all four groups. Ink average precision rose in the PHerc0814 validation region and fell in the other three groups.
- Added [replay instructions](EARLIER_METHODS.md), checks against the upstream implementation, controlled normal reversal and a full list of excluded windows. Preserved every earlier study and tag.

## [2.4.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.4.0) · 25 December 2026

- Added the [PHerc0814 46527 grid and offline CT viewer](REPLICA.md) for a second physical scroll. All 24 separate survey patches improved over unchanged coordinates.
- Released a [rectangular crop renderer](REPLICA.md#open-a-patch) for both annotation grids with explicit support masks. PHerc0814 also has an [axial and affine export tool](REPLICA_METHODS.md#compare-corrections).
- Repeated the fixed detector comparison on 161,051 monitored pixels. Smooth raised AP from 0.326 to 0.777. Axial reached 0.786. The release includes all six inputs and outputs, the [pre-measurement protocol](results/replica/protocol.json), and an [exploratory check of every circular translation](results/replica/shifts.json).
- Preserved all earlier study files, results and tags.

## [2.3.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.3.0) · 25 December 2026

- Added a [w016 Villa grid and patch renderer](CROSS.md) that preserve the pooled annotation canvas from a 2.399 µm surface on the December 9.362 µm reconstruction.
- Released all 54 survey comparisons with XY sections, six matched CT inputs per validation tile, the fixed-detector inference path, and an offline viewer.
- On this monitored case, AP increased from 0.613 at unchanged coordinates to 0.717 after smooth correction. The axial alternative reached 0.716. [Sensitivity checks](CROSS_SENSITIVITY.md) show why the two corrections are hard to distinguish on ink.
- Clarified how many sites in the prior five-scroll study belonged to PHerc0139. Preserved the previous studies and their tags.

## [2.2.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.2.0) · 25 December 2026

- Released [59 disjoint PHerc0139 evaluation patches](INK_TRANSFER.md) with five CT views each, shared supervision, scores, ten held-out CNN weight files and an offline browser. Each fold excludes the entire test segment.
- Added [selection replay](INK_SELECTION.md), [a reusable rank evaluator](INK_METRICS.md), spatial controls and a check of the archived source layers. The smooth transfer improved texture agreement on every patch. Ink metrics were mixed.
- Kept the earlier 40 patches as development data and preserved the original transfers, masks, tags and results.

## [2.1.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.1.0) · 25 December 2026

- Tested the original coverage rules on [2,215 primary sites and 658 extra sites](PROSPECTIVE.md) across all 94 grids. Published the fixed plan, source and target window hashes, failures and an offline browser with six CT sections per site. All original transfers and masks are unchanged.
- Added a [patch finder](INSPECTION.md) and a [depth renderer](RENDER.md) with two downloadable 21-layer TIFF examples. Compared one candidate window per grid with Villa's native CPU sampler.
- Investigated [two large PHerc1447 discrepancies](FAILURE.md). Mask boundaries can produce high correlations even after removing positive intensity variation.

## [2.0.0](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.0.0) · 25 December 2026

- Added an offline TIFXYZ converter for 13 reconstruction pairs and packaged [94 selected grids on five scrolls](USAGE.md). The [conservative export](COVERAGE.md) retains 6,586,167 supported vertices.
- Compared the [ten previously registered pairs](EXPANSION.md) against published transforms at 540 held-out CT landmarks. Added [3,760 planned sites](VALIDATION.md) across the grids and retained failures, including two large disagreements on PHerc1447.
- Added [large surface and XY comparisons](DEMO.md), an offline viewer and automated readback with Villa's native CPU code.
- Matched the original [PHerc0139 label canvases](LABELS.md) to five historical grid versions. Provided masks, 40 paired crops, held-out models and an [ink prediction experiment](INK.md). The tested classifier showed no ink detection improvement.
- Retained the initial affine transfers and baseline studies for comparison. The selected archives are separate from the original grids.

## [Initial public release](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/14182b0b7d20cced9ea27064f4558d52b8823d51) · 25 December 2026

Transferred 75 grids on three scan pairs. Included six affine transform files, training and test landmarks, smooth-fit experiments, mesh checks and support masks. See the [original method](AFFINE.md) and [source credits](DATA.md).
