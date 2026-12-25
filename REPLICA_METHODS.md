# Reproduce the second-scroll comparison

[Results and downloads](REPLICA.md) · [Annotation source](REPLICA_LABELS.md) · [Model and data layout](CROSS_MODEL.md)

The [local protocol commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/a980012b6f7f0ffd08adc6cbbf395933dbec233f) fixed the [protocol](results/replica/protocol.json), [39 file hashes](results/replica/freeze.json), annotation support, measurement code and both location lists before the new image measurements, retrieval of ink classes and inference. We published that commit with the results. The earlier [w016 study](CROSS.md) had already been evaluated. The exhaustive translation diagnostic and the alternative-grid utility were added after seeing the PHerc0814 scores.

## Reuse a local copy

Use the [project environment](USAGE.md#install) from the repository root. The following checks use the release files. The figures use Pillow and DejaVu Sans. Byte comparison requires matching rendering libraries and fonts.

```sh
python replica_bundle.py verify
python replica_view.py --verify
python replica_figure.py --verify
python -m unittest discover -v -p 'test_replica*.py'
```

To retrieve the matching image and detector outputs, index by UV origin. Both data sets use tile, depth, row, column order for CT and omit the depth axis for logits. A false value in `support` means that the CT stack at this pixel is a placeholder. The model still returns a score there. The annotation masks are separate and stay local.

```python
from pathlib import Path
import numpy as np

root = Path("results/replica")
with np.load(root / "validation.npz", allow_pickle=False) as ct, np.load(
    root / "scores.npz", allow_pickle=False
) as scores:
    assert np.array_equal(ct["origin_rc"], scores["origin_rc"])
    i = ct["origin_rc"].tolist().index([1920, 640])
    assert ct["smooth"][i].shape == (21, 128, 128)
    ok = ct["support"][i]
    assert ok.sum() == 9845
    values = scores["smooth"][i][ok]
```

## Compare corrections

Use `replica_alternatives.py` from the repository root to export both December grids or compare the same pooled UV rectangle under axial, affine and bundled smooth registration. Choose new output directories. Inputs come from `SCROLL_CACHE`. Add `--fetch` to an individual command to download missing public inputs. Export needs four small t2 geometry files. Verification and comparison also need December CT chunks.

```sh
python replica_alternatives.py export ../46527-grids --fetch
python replica_alternatives.py verify ../46527-grids --fetch
python replica_alternatives.py compare ../46527-grids 1664 384 ../46527-crop --size 160 193 --fetch
```

The original t2 vertices equal the published revision 2 transfer at float32 precision. Both new grids map those vertices to PHerc0814 volume `20261223201937` and retain all 175,568 vertices and 118,798 missing locations. The grid spacing is five pooled pixels. Keep the supplied attribution with derived files.

Coordinates are zero-based row and column, followed by output directory. Size is height then width. Rectangles must fit the 2,130 × 3,455 canvas. The output includes three 21-plane uint8 TIFFs, individual support masks and a common mask. White means supported. Use this mask to distinguish real zero intensities from missing data. A rectangle with no common support produces an error. At a one-pixel edge the sampler uses neighboring surface coordinates to estimate tangents. Differences in `comparison.json` average absolute intensity changes from smooth on common support. They measure how the mappings change the samples, without establishing which mapping is more accurate.

To check both exports with the [optional Villa CPU bridge](DEMO.md), add `--reader "$VILLA_DEMO_BINARY"` to `verify`. All 17 archived stacks and support masks matched exactly for each of the three mappings. Nine native patches per alternative agreed with Python within 0.00059 voxel. This is a replay on the same material used for comparison. It does not establish a universally preferred map.

Run `python -m unittest test_replica_alternatives` for synthetic tests. Set `REPLICA_REPLAY=1` to add the full cache-only replay. With `VILLA_DEMO_BINARY` set, the replay also checks native readback.

[Export hashes](results/replica/alternate-exports.json) · [Native reader and 51 stack comparisons](results/replica/alternate-verification.json) · [Example rectangle with 30,880 common pixels](results/replica/alternate-comparison.json)

## Check the geometry

Start with segment `20260226000000-46527_2um_try2` on 2.399 µm volume `20260309142202`. Apply the published revision 2 calibration, including the nonlinear displacement, to reach 9.362 µm volume `20250804134230`. Float32 coordinates and missing positions agree exactly with the [published t2 files](results/replica/sources.json). The largest distance before rounding was 0.000292 coarse voxel. The [geometry check](results/replica/geometry.json) also compared the forward calculation with Villa's implementation.

The trace has 426 × 691 controls. We kept 175,568 valid vertices and 118,798 missing positions through the [December transfer](results/PHerc0814.json). The t2 metadata scale of 0.19512297 reflects the physical spacing. To preserve the original level-2 annotation canvas, this export uses **0.2**, with five pixels per control interval and control coordinates `(pixel + 0.5) / 5`. The [native Villa check](results/replica/native.json) verified the entire December grid and 147,456 pixel centers from nine 128 × 128 patches. Maximum center discrepancy was 0.000564 voxel. This checks numerical agreement. It cannot confirm which sheet was originally traced.

To regenerate the files, choose new output paths. `SCROLL_CACHE` controls where public inputs are cached. With a cold cache these steps fetch geometry and CT. The archive keeps all measured arrays and the SHA-256 of each original layer object.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python replica_geometry.py --fetch
python replica_plan.py --export ../PHerc0814-46527-20261223201937.tifxyz
python replica_survey.py
python replica_measure.py survey ../survey.npz
python replica_measure.py validation ../validation.npz
python replica_bundle.py pack --grid ../PHerc0814-46527-20261223201937.tifxyz --zip ../46527-copy.zip
cmp results/replica/PHerc0814-46527.zip ../46527-copy.zip
```

The grid path above retains the UUID used by the bundle. For additional checks, compile the [Villa CPU bridge](DEMO.md) and set `VILLA_DEMO_BINARY`. Run `python replica_bundle.py verify --reader "$VILLA_DEMO_BINARY" --from-t2` after fetching geometry. The optional `--villa-pipeline` argument to `replica_geometry.py` takes a trusted local Villa registration pipeline directory.

**Sampling.** We compare six inputs. The pooled source uses archived XY level 2, averaging four successive depth samples from indices 13 to 96 for each of 21 planes with nearest-even rounding. The remaining five views use the earlier CT and four December choices. These are unchanged coordinates, XY shifts plus linear Z correction, a full affine fit, and the existing smooth fit. The [mapping functions](replica_plan.py) use the same earlier coordinates. They do not use the ink classes.

Interpolate bilinearly only within cells with four valid controls and edges at most eight voxels long. Use unit normals from the row tangent crossed with the column tangent. Center differences when possible and use one-sided differences next to gaps and window boundaries. Never take a difference across a hole. Sample coarse CT trilinearly once at each group's mean physical offset. Plane `k` uses `(4k + 14.5 − 54) × 2.399 / 9.362` coarse voxels, so the middle plane is slightly offset from the exact surface. Compare all 21 planes with one Pearson correlation per site. The viewer's three-plane mean is only for inspection.

## How the sites were chosen

The [original lattice plan](results/replica/plan.json) found 416 full-size 128 × 128 candidates. Missing support excluded 194. All 222 complete candidates intersected confirmed prior reads, even with the XY inspection plane omitted. This ruled out a separate 128-pixel survey here.

Before inspecting image values, we tried smaller squares on a 16-pixel lattice. We chose the largest common side giving at least 16 sites from 64, 48, 32 and 24. The first trial gave nine, the second gave **24 sites at 48 pixels**. [The selector](replica_survey.py) visits an 8 × 8 partition in row-major order. Within each stratum it tries origins by distance from the patch midpoint to the stratum center, breaking ties by row and column. Each stratum contributes at most one site. The 24 sites cover a selected portion of this trace.

For each proposal we bound all five CT views, allow 11 voxels for depth sampling, and include the three centered 49 × 49 XY sections. Each envelope must avoid the union of historical 64³ chunk positions, all 17 validation footprints and earlier survey selections. Require at least 12 empty integer planes along a separating axis between each new box and the other study boxes. The [planned envelopes](results/replica/survey.json) contain 191 distinct chunk positions. The [sampled boxes](results/replica/survey-ct.json) used 150. No survey position was shared with another site, a validation footprint or the recorded history. Spatial separation does not imply statistical independence.

### Prior CT access on PHerc0814

Before selecting new survey windows, we combined the local access histories of volumes `20250804134230` and `20261223201937`. We matched each cached byte range and file size to a CRC32C-verified shard index. Independently, we reconstructed the requested 64³-voxel chunks from registration and refinement landmarks, mesh probes, the tangential surface check, demonstration records, 760 field sites and 511 later three-chunk sites. We included unsuccessful matches and windows that produced no usable estimate. Reviewing the history required no CT intensities or annotation pixels.

The union across both reconstructions contained **4,543 distinct requested ZYX indices**. The geometry and recorded windows accounted for every cached payload. Sixteen documented indices had only implicit-fill requests, with no matching byte range on either volume. A sparse index lookup can leave no chunk-specific record, so we also excluded 232,676 other in-bounds indices marked absent on either scan in previously indexed shards. These are possible prior accesses. This conservative choice can favour material-rich areas.

[history.npz](results/replica/history.npz) stores three Boolean arrays indexed by level-0 chunk Z, Y, X, each with shape `(313, 91, 91)`. The disjoint arrays `confirmed` and `possible_sparse` form `blocked`, with **237,219** excluded indices. Test each proposed footprint on both reconstructions against this union and the separately computed annotation footprints. Enforce each volume's own voxel bounds as well. This audit covers the retained local records. Deleted or unrecorded requests and other machines are outside its scope.

## Recheck the detector

All [17 validation tiles](results/replica/origins.json) touched earlier CT requests. Of 363 distinct required chunk positions, 85 matched confirmed history. We retained all tiles. The five partial contexts account for 22,618 unsupported positions. We filled them with zero in every view, including the pooled source. No annotated validation pixel was excluded. [The validation CT receipt](results/replica/validation.json) contains per-tile coverage, correlations, source hashes and footprints.

Follow the [label instructions](REPLICA_LABELS.md) to get the annotated masks. Re-evaluation with the released logits needs no GPU or weights. The first command below contacts the publisher. Use a new private archive path.

```sh
cache="$HOME/.cache/pherc0814-46527"
python replica_labels.py "$cache" --fetch --classes --write "$cache/local-labels.npz"
python replica_score.py evaluate "$cache/local-labels.npz"
```

To regenerate the 102 logit maps, use the [separate CPU environment](INK_TRANSFER.md#reproduce-or-compare-a-new-detector) and the [pinned checkpoint](CROSS_MODEL.md). Use the final seed-42 checkpoint at step 75,000. The CPU implementation reads numeric tensors only. It normalizes the central 17 planes and averages logits over the eight square symmetries. We used a batch size of one, with no threshold or model selection on this case. Absolute replay tolerance is 0.0001. The two reference CPU runs matched exactly.

```sh
.ink-env/bin/python replica_score.py predict "$INK_REFERENCE_CHECKPOINT" ../46527-logits.npz
```

The scorer checks pooled and tile results against [a second rank implementation](cross_sensitivity.py). The 64-pixel circular shift preserves the tile score distribution. The additional [translation diagnostic](replica_shift.py) uses all offsets and requires both private label archives. Obtain the first using [the w016 instructions](W016_LABELS.md).

```sh
python replica_shift.py "$HOME/.cache/pherc0139-w016/local-labels.npz" "$cache/local-labels.npz"
```

For each complete two-class tile, give ties their midrank among **all** scores. Subtract 0.5 from the one-based rank and divide by 16,384. Weight marked ink by the reciprocal positive count, annotated background by the negative reciprocal background count and ignored pixels by zero. Circular cross-correlation gives the contrast at each translation. We average over eligible tiles at each offset and count ties at ten decimal places. Direct spatial calculations check three offsets per real tile and every offset in an [asymmetric synthetic example](test_replica_shift.py). Only aggregate results are distributed. These contrasts differ from AUROC, which ranks only annotated pixels.
