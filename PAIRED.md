# Inspect both December placements before using an edit

A saved surface can return to its starting coordinates almost exactly and still land on a different layer in another reconstruction. On the PHerc0343P fragment, two plausible transfers can place a control more than 20 µm from **any** point on the other clipped surface. Here is a way to catch that discrepancy while the original edit is still available.

**[Download the offline comparison · 17.51 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.26.0/results/paired/review.html)** · **[Download the editable project · 46.54 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.26.0/PHerc0343P-paired.zip)** · [Run the starter](PAIRED_QUICK.md)

## A two-minute check

1. Save `review.html` and open it in a browser with JavaScript enabled. The file has no external dependencies. It starts on segment `20250904233748`, at zero-based row 21, column 70. A pair means one press and release of the VC3D push command. We saved the surface once after 48 pairs.
2. Look at **December**, the right-hand image on a wide screen. Hide the lines with **Raw CT**. Toggle **Axial** and **Profile** to inspect the two placements against the same bytes. Axial applies a constant Z shift. Profile uses the [frozen registration model](FIELDMAP_RETURN.md). The white traces in the other two volumes are shared.
3. Switch between **Before** and **After**. The edit moves the fine surface by up to 5.45 µm. Use **Z −** and **Z +** to check nearby planes. Click or tap the image to inspect a native grayscale value. A keyboard user can focus the image and move by one voxel with the arrow keys.
4. In the 5 × 5 table, select the center control. Its original December positions differ by 33.31 µm. Allowing for a slide along either mesh still leaves a nearest-surface distance of 21.39–21.75 µm. The table describes the **original** surfaces. A [separate calculation on the saved result](PAIRED_TRIAL.md) gives 21.29–21.85 µm after the edit. The intervals overlap.
5. Scroll to the fine surface and its difference image. If you want to investigate further, save either or both candidate ZIPs. These always contain the **after** grids, independent of the display controls. If neither trace is convincing, retain the source edit and defer the choice.

![Three native CT sections across the same patch with two overlaid December placements, plus before, after and signed difference images](results/paired/comparison.png)

The plate uses a fixed display window of 32–160. The viewer uses all 256 levels. Upper traces show the saved revision. Below, positive intensity changes appear in orange and negative ones in blue, saturating at ±32. Texture can change through motion alone. [Five matched comparisons](PAIRED_NORMALS.md) show why a smaller intensity difference after sliding can give the wrong impression about an annotation at a fixed address.

## Try the counterexample

Select the second entry, `20250511003658` at (128, 78). A large dark region is present in the masked fine data. **Nine controls, including the center, have only value 31 throughout a 13 × 13 × 13 voxel neighborhood**, both before and after. The full CT crop passes an all-nonzero test. There is no local contrast with which to decide whether the center follows papyrus. A transfer can still round-trip through that location.

The viewer warns if a control neighborhood is constant. Select a cell to read the actual range. Each box extends six voxels either side of its nearest local fine voxel, with ties rounded to even. This exploratory check was added after seeing the flat region. It establishes intensity variation only. The other nine sites have no constant boxes in these saved examples. The darker teal margins on narrow fine sections are outside the crop.

## What the evidence covers

| Question | Result |
|---|---|
| How often does the geometry warn? | [82 of 59,682 overlapping eligible fields](PAIRED_GAP.md) share 12 flagged controls in two clusters. These exceed a conservative 20.93 µm movement allowance across both placements. The threshold is specific to these transfer rules. |
| Did the check uncover anything beyond the prior map? | None of those 82 had the [planner’s hull or storage caution](FIELDMAP_INDEX.md). The placement check is separate. It does not shrink the eligible set or certify any unflagged center. |
| What actually ran in VC3D? | [Two additional targeted fields](PAIRED_TRIAL.md), plus [eight earlier fields](FIELDMAP.md). The gallery has 12 saved revisions at 10 sites, including three strengths at one site. Test strokes were scripted. |
| Does the portable rendering agree with the desktop? | For the two new fields, closed stores and exports rendered identically in the stock tool. At zero offset, 19 of 389,376 portable pixels differed from stock, all by one grayscale level. The changed-pixel counts agreed at both sites. |
| Does the returned geometry agree? | All 24 alternative packages reproduce their respective previously recorded full-grid XYZ hashes. The maximum round trip was less than 0.002072 fine voxel. This tests the coordinate calculation. |
| Is either correction confirmed? | No expert has labeled the correct sheet here. The comparison uses a single fragment, selected locations and familiar data. It is neither an independent estimate of registration accuracy nor evidence of recovered text. |

## Use your own saved edit

Start with the [editable project](PAIRED_QUICK.md) or [build an eligible fine field](FIELDMAP_BUILD.md). Keep the pristine field and its original `field.json` SHA-256 separately. Edit a **copy** in VC3D. Save and close it, or export the entire untrimmed 5 × 5 TIFXYZ. With the [installed checkout](USAGE.md#install) or extracted starter, run the following in a directory with room for a new output folder.

```sh
python paired_gap.py 20250904233748 21 70
python paired_review.py PHerc0343P PHerc0343P/saved.tifxyz \
    --expected 28f4566ae3a48e25f4998fc4a9836b8f4c5d621991e738895804c02ebc5fded1 \
    --include-rim --output my-review
```

Replace the second path with the closed edited `surfaces.vcobj` or full export. Replace the field and digest together for another location. The example moved all 25 controls. Omit `--include-rim` unless an edit to the outer controls was intentional. The [return checks](FIELDMAP_RETURN.md) also check identity, motion, neighboring geometry and numerical reversibility. Failures are retained as errors. The software does not silently switch methods or clip a failed move.

The ten bundled locations need no coarse cache. Elsewhere, [plan the two coarse sections](PAIRED_CT.md) first. Add `--cache ct-cache` to the review command for a populated cache. To retrieve missing coarse data, add both `--fetch` and `--max-mib N` with an integer payload limit from 1 to 32 MiB. The fine project must already exist. Acquiring that project has its own budget. Keep the caches, pristine field, working copy and new output separate.

The new folder contains a single-edit `review.html`, both ZIPs, `checks.json` and `source.json`. The checks include project and edit hashes, all six output grid hashes, cube ranges, disagreement bounds, section hashes and ZIP hashes. Source records describe the coarse inputs. A ZIP contains three TIFXYZ directories and the transfer records. The alternative packages repeat the same fine and historical XYZ coordinates under separate object identities. Load each only against its matching **full level-zero volume**, never against the local project.

| Role | PHerc0343P volume | Pitch | XY section |
|---|---|---:|---|
| Historical | `20250521134555` | 8.64 µm | 55 × 55 |
| Fine | `20260304131111` | 2.215 µm | Up to 215 × 215, clipped symmetrically |
| December | `20261223151716` | 8.64 µm | 55 × 55 shared by both placements |

Historical and December reconstruct the same scan. Fine is a separate acquisition. The three windows have independently rounded original centers. Both December traces use the profile-centered CT. Plane offsets are ±1 coarse voxel or ±4 fine voxels, so the three sections are close in physical spacing without being identical. Pixel readouts use full coordinates and unmodified bytes. The viewer samples 513 control-column positions across the 5 × 5 patch, solves the bilinear Z intersection along each column, and breaks the line outside support. If the signs of the rowwise Z steps disagree, the viewer omits the trace. No monotonicity in X or Y is required.

## Reproduce the comparison

From the full checkout, these commands run offline. The first two compare regenerated bytes with the release, including ZIP compression and the figure rasterizer. Use the [tested environment](USAGE.md#install) for byte comparisons. On other systems compare decoded grid hashes first.

```sh
python paired_samples.py --verify
python paired_plate.py --verify
python paired_kit.py --verify
python paired_gap.py --verify
python paired_normals.py --verify
python -m unittest test_paired_review test_paired_gap test_paired_ct test_paired_kit test_paired_normals
```

[The compact archive](results/paired/samples.zip) contains the field descriptions, parent and local geometry, native VC3D exports, CT sections, control neighborhoods and fine surface images. [The index](results/paired/samples.json) pins all members. Extract with `python paired_samples.py --extract saved`. The partial fields omit full CT. Native `.u8` sections use C-order ZYX. Neighborhoods use control row-major order, then ZYX. Surface images are 312 × 312 row-major bytes from the portable zero-depth renderer. The offline replay rebuilds the actual full-coordinate transfers and checks the stored images and their addresses. To also **recompute** sections, neighborhoods and surface images from local source data, use the optional cache checks.

```sh
python paired_samples.py --verify --fine-cache fine-cache --coarse-cache ct-cache
```

Those caches need the ten fine projects’ source chunks and the matching coarse objects. [Earlier fine receipts](results/fieldmap/build.json), [new fine receipts](results/paired/fine-sources.json) and [coarse receipts](results/paired/coarse.json) document the sources. The command does not fetch anything.

## Credits and limits

[The Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied these data. See [source identities and terms](DATA.md). Preserve those credits and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for scans and surface derivatives, including generated pages and exported grids. OpenAI Codex agents performed the development, scripted edits, cropping, resampling, checks and writing. Original code is [MIT licensed](LICENSE). No author of the data is claimed to have approved these test edits.
