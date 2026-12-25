# Reproduce the PHerc0814 pitch study

The experiment asks how closely a stack rendered from a December CT volume matches a separately scanned, higher-resolution surface volume at the same UV address. A second endpoint compares the outputs of one fixed detector on those images. Both endpoints measure **agreement**. They provide no ink labels, reading, legibility assessment or classification accuracy.

[Fixed protocol](results/pitch/protocol.json) · [Site plan](results/pitch/plan.json) · [CT results](results/pitch/study.json) · [Detector results](results/pitch/scores.json) · [Numerical audit](results/pitch/check.json) · [Export one patch](PITCH_PATCH.md)

## Scope and timing

The [paired geometry audit](PITCH_PAIRS.md) identified six PHerc0814 grids with about four scan voxels per native UV pixel. We had already examined geometry and used parts of these scans in earlier work. The study takes all seven matching PHerc0814 grids with the same stored native scale, 0.19512296790329306 control intervals per pixel on both axes. Six have axis-median native pitch estimates of 36.59–36.97 µm after transfer. The seventh, segment `20260226000000` (46527), is a control near 9.4 µm. These observations motivated the study. They cannot establish an error in the original metadata or the intended use of a particular raster.

The roster, methods, primary and secondary comparisons, exposure snapshot and [52 SHA-256 pins](results/pitch/freeze.json) were committed locally at [`78c151a`](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/78c151a7a0a643d3f8e0f5a59909292546ae5030) on 25 December 2026 at 19:52:26 UTC, before the first new study CT fetch. The commit and results became public together. This timing records a local protocol freeze without an independent public timestamp before measurement. No sites were substituted after measurement.

## Coordinates and sampling

1. Start with the [fine TIFXYZ grids and surface layers](results/pitch/sources.json) on volume `20260309142202` at 2.399 µm. Apply the published [revision 2 transform](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0814/transforms/20260309142202-to-20250804134230-r2/fit/transform.json) through [ReplicaRevision2](replica_geometry.py). After float32 conversion and bounds masking, the transformed XYZ arrays must match the corresponding [historical t2 grids](mesh_sources.json) on `20250804134230` exactly. This checks the identity of the control lattice across scans. The comparison uses the [existing smooth transfer](results/selected/PHerc0814.json) to December volume `20261223201937`. Both historical and December CT use 9.362 µm voxels.
2. On each transferred grid, count each horizontal or vertical edge once when both XYZ endpoints are finite and nonnegative and its length is positive. For each axis take the median Euclidean length in voxels times 9.362. Denote these two lengths in µm by `m`. The axis-specific measured increments are `9.596 / m`. Choose a single fine-layer pyramid level `L` from 0, 1, 2 minimizing the larger of the two absolute log ratios of `0.05 × 2^L` to these increments. Six grids choose level 0, with step 0.05. The control chooses level 2, with step 0.20. The 9.596 µm target equals four fine voxels. Actual lateral pitch varies with the grid.
3. For each global zero-based row or column `g`, the aligned control coordinate is `(g + 0.5) × step`. The two full-raster alternatives use `index × increment` from zero, separately by axis. They cover the bracketing samples and one extra sample at each end. File scales are ordered column then row. Array indexing is row then column. See the [Villa checks](PITCH_VILLA.md) for the phase convention.
4. At each chosen coordinate, bilinearly interpolate XYZ and compute the unit normal from the row tangent crossed with the column tangent. Differences are centered in the interior and one-sided at the edges. Reject collapsed tangents and adjacent normals with nonpositive dot product. For plane `k = 0 … 20`, sample at `XYZ + normal × (4k + 14.5 − 54) × 2.399 / 9.362` in level-0 CT voxels. The [sampler](demo.py) performs trilinear interpolation, casts to float32, then [the renderer](pitch_study.py) rounds to uint8 with ties to even. Plane 10 is +1.1995 µm from the interpolated surface.
5. The reference is the published 109 × 128 × 128 fine-layer tile at the chosen XY level. Average zero-based planes 13 through 96 in consecutive groups of four and round to nearest uint8 with ties to even. Those group centers set the signed depth offsets above. This is an average of fine layers compared with a point sample at each corresponding depth in a different acquisition.

## Reservation and prior exposure

[The planner](pitch_plan.py) enumerated 3,317 complete 128-square tile addresses at multiples of 128. It excluded 1,597 addresses lacking full [atlas support](inspect_surface.py) through the interpolation halo and 45 additional addresses already present in the fine-layer cache inventory. The atlas requires mapped corners inside the transfer support hull, signal in both scans and acceptable cell geometry. The scan bounds also had to contain the old and transferred control envelopes expanded for depth rays and trilinear neighbors. There were 1,675 eligible addresses.

The [history snapshot](results/pitch/history.json) at 19:46 UTC records 54 previously cached fine-layer keys and 238,094 flagged 64³ chunk positions. These flags are a union across both CT reconstructions in integer chunk-index space. [Cache inspection](continuous_audit.py) matched range filenames and sizes to checksummed shard tables. It conservatively included possible sparse fills because an absent chunk can be queried without leaving a payload. [Earlier plans and footprints](continuous_plan.py) added prior and prospective sites, validation and survey footprints, and earlier detector and example footprints. Flags can overlap. The [frozen array](results/pitch/history.npz) lets others replay selection. The original local cache inventory cannot be reconstructed from a new download. A missing flag establishes only that this inventory had no record.

The planner made three passes, visiting grids by increasing eligible count, then segment ID. It excluded any candidate whose inclusive chunk box intersected a previously reserved box across any grid. Among the rest it minimized the flagged fraction of a conservative per-ray chunk bound, then the flagged fraction of the enclosing box. Further ties favored the largest minimum squared UV distance from earlier choices on that grid, then smaller row and column. The 21 selected sites reserve 993 distinct chunk positions.

Actual sampling used 338 historical and 462 December chunks at 462 distinct positions. Of these positions, 55 had a prior flag. The `clean` sensitivity analysis retains the six main-group sites with zero flagged positions among actual reads. All six belong to just two segments, `20260225160055` and `20260226123353`. No reference tile key was in the snapshot. Disjoint reservations do not make neighboring sites on the same scroll independent, and prior use outside the records remains possible.

## Endpoints and controls

Each comparison uses the same 21 × 128 × 128 reference coordinates. `native`, `cubic` and `measured` first render at their own density. Each plane then returns to the reference centers with [SciPy interpolation](pitch_study.py), using mirror boundary conditions, order 1 for linear and prefiltered order 3 for cubic. The restored values are uint8. `cubic` reuses the native CT stack. `aligned` renders directly. None of these methods fits a displacement or contrast correction to the reference.

| Method | XYZ and CT | Sampling |
|---|---|---|
| `native` | Transferred, December | Original scale, linear restoration |
| `cubic` | Transferred, December | Original scale, cubic restoration |
| `measured` | Transferred, December | Median-derived axis increments, linear restoration |
| `aligned` | Transferred, December | Direct registered centers |
| `unchanged` | Historical, December | Direct registered centers |
| `previous` | Historical, historical | Direct registered centers |

The primary comparison is `aligned` versus `native` on the 18 sites of the six coarse-pitch grids. Compute one Pearson correlation per site over the flattened stack. The [detector comparison](pitch_score.py) repeats this on the flattened 128 × 128 sigmoid maps against the detector on the fine reference. Both reports also retain agreement with `previous`. The [fixed 9 µm hybrid](CROSS_MODEL.md) runs once per stack with no spatial augmentation, extra context or threshold. It takes the central 17 planes (2–18 inclusive), clips the entire input at its 1st and 99th percentiles and normalizes with its median and 1.4826 times the median absolute deviation. [The implementation](ink_reference.py) includes fallback scales for constant inputs. An all-zero central crop yields missing scores.

Report per-site correlations rounded to nine decimals. For each method, keep pairs where both its correlation and the native correlation are defined. Compute the median correlation, the median of the within-site differences from native, and counts of positive differences and ties. Constant maps yield null correlations. A difference of group medians need not equal the median paired change. The table gives medians on the main 18 sites, rounded to four places.

| Method | CT vs fine | Median paired CT change | Detector vs fine | Median paired detector change |
|---|---:|---:|---:|---:|
| Native | 0.8746 | 0 | 0.3342 | 0 |
| Cubic | 0.8672 | −0.0090 | 0.3877 | −0.0146 |
| Measured | 0.9229 | +0.0528 | 0.5773 | +0.2784 |
| Aligned | 0.9212 | +0.0503 | 0.5662 | +0.2655 |
| Unchanged | 0.0228 | −0.8412 | −0.1139 | −0.3389 |
| Previous | 0.8946 | +0.0275 | 0.5741 | +0.1247 |

The measured alternative had slightly higher medians than direct alignment. The latter preserves the registered pixel centers without another interpolation. Relative to native, aligned improved CT agreement at 18/18 sites and detector agreement at 15/18. On the six sites without recorded hits these counts were 6/6 and 4/6. On the three ordinary-pitch control sites they were 0/3 and 3/3, with median paired changes of −0.0035 and +0.0195 respectively.

Additional CT checks on the main group gave native and aligned medians of 0.8715 and 0.9222 on plane 10, 0.4203 and 0.6272 on horizontal first differences, and 0.0487 and 0.0540 after reversing candidate depth. Normal estimates, sampling phase and restoration also change with density. These comparisons cannot isolate spacing alone. Acquisition differences, registration, shared texture, detector training exposure and patch-edge effects can influence agreement. There was no training, threshold selection or independent test of ink detection here.

## Verify the released files offline

Use a full [v2.8.0 checkout](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.8.0) and the [core environment](USAGE.md#install). From the checkout root, run the following without scan caches or a model.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import hashlib, json
from pathlib import Path
p = Path("results/pitch/freeze.json")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if sha(p) != "e85ca45187f17b529463e28060cf7c90c3b9f3fab191117b7fc561cad0988246":
    raise SystemExit("Protocol digest mismatch")
pins = json.loads(p.read_bytes())
changed = [k for k, v in pins.items() if sha(Path(k)) != v]
if len(pins) != 52 or changed:
    raise SystemExit(f"Check the frozen inputs: {changed}")
print("52 frozen files verified")
PY
python pitch_study.py
python pitch_score.py
python pitch_grids.py verify
python pitch_view.py --verify
python -m unittest discover -v -p 'test_pitch*.py'
```

Each `SEGMENT-N.npz` stores six uint8 arrays. The `native` and `measured` arrays include the interpolation halo at their own sampling density. The `aligned`, `previous`, `unchanged` and `reference` arrays are 21 × 128 × 128. [maps()](pitch_study.py) constructs the restored rasters and cubic alternative in memory.

The first two study commands recompute correlations and summaries from the stored arrays. They check array hashes without rerunning image acquisition or inference. The seven reader pages are verified byte for byte. Tests requiring the optional Villa binary skip when it is unavailable. Optional `python pitch_figure.py --verify` also requires the same DejaVu Sans regular and bold fonts and compatible font rendering. See the separate [94-grid audit](PITCH_PAIRS.md#reproduce), [native Villa build](PITCH_VILLA.md) and [grid export](PITCH_GRIDS.md) for their additional inputs.

## Replay from cold caches

The following Linux shell session uses a fresh directory for the checkout, both caches and all generated results. It requires network access to the release, Python packages and public data. Keep the same shell for the commands below. The tested core interpreter was CPython 3.14.4 on x86-64 Linux.

```sh
set -e
run=$(mktemp -d)
git clone --depth 1 --branch v2.8.0 \
  https://github.com/sailawaycomesail/papyrus-surface-transfer.git "$run/project"
cd "$run/project"
uv venv --python 3.14.4 "$run/core"
uv pip install --python "$run/core/bin/python" -r requirements.txt
. "$run/core/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SCROLL_CACHE="$run/scan"
for id in 20250928235954 20260225160055 20260226000000 20260226110425 \
          20260226113324 20260226121302 20260226123353
do
    python mesh.py --sample PHerc0814 --segment "$id" --fetch-only
done
python pitch_plan.py
python pitch_study.py --replay "$run/study" --workers 2 --compare
python pitch_check.py --study "$run/study" --verify
```

[mesh.py](mesh.py) places the seven historical t2 grids at `../work/mesh-cache/PHerc0814/SEGMENT/` relative to the checkout root. This location is separate from `SCROLL_CACHE`. The planner needs these grids, the released December grids and the frozen exposure snapshot. Its default action regenerates and compares the exact plan in memory. To save a new file, use `python pitch_plan.py --out "$run/plan.json"`. The study always uses the released plan.

The study replay itself fills `SCROLL_CACHE` with the seven fine grids, metadata for both layer products, [transform](results/replica/sources.json), 21 fine reference tiles and requested ranges of both [CT volumes](volumes.json). It checks the mesh and metadata hashes, validates the fine-to-historical mapping and compares the complete new report including decoded chunk hashes and array hashes. Use a new output directory on each attempt. A partial download cache can be reused.

[The second reconstruction](pitch_check.py) is offline and needs both caches. It shares the low-level CT decoder and uses a separate bilinear evaluator, derivative and trilinear calculations, integer reference pooling, separable restoration matrices and integer Pearson moments. It checks all 630 per-site CT correlations, the atlas halos, chunk inventories and exposure counts against [check.json](results/pitch/check.json). It does not rerun the detector.

## Regenerate all 147 detector maps

Use the [pinned weights](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) and a separate CPU interpreter. The original run used CPython 3.12.15, NumPy 2.5.5 and PyTorch 2.6.0+cpu. The core interpreter remains active. The checkpoint stays outside the checkout.

```sh
uv venv --python 3.12.15 "$run/cpu"
cpu="$run/cpu/bin/python"
uv pip install --python "$cpu" numpy==2.5.5
uv pip install --python "$cpu" torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
weights="$run/step-075000.pth"
curl -fL --output "$weights" \
  https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $weights" | sha256sum --check
python pitch_score.py --base "$run/study" --out "$run/score" \
  --checkpoint "$weights" --python "$cpu"
cmp results/pitch/scores.json "$run/score/scores.json"
python - "$run/score/scores.npz" <<'PY'
import sys
import numpy as np
with np.load("results/pitch/scores.npz", allow_pickle=False) as a, \
     np.load(sys.argv[1], allow_pickle=False) as b:
    if sorted(a.files) != sorted(b.files):
        raise SystemExit("Different score roster")
    for key in a.files:
        np.testing.assert_array_equal(a[key], b[key], strict=True)
    print("All 147 maps match")
PY
```

To repeat inference from the published stacks alone, substitute `--base results/pitch` and choose another unused output directory. Each site array has shape `[7,128,128]` in the order given by [scores.json](results/pitch/scores.json). Compare the arrays and numerical receipt, since ZIP container metadata can differ. Exact floating-point equality can depend on CPU kernels and package versions. Report any discrepancies with the environment used.

Scans, surface layers and segmentations are credited to the Vesuvius Challenge contributors. The [data terms](DATA.md) apply to derived images and arrays. [Detector attribution and implementation details](CROSS_MODEL.md) cover the separate model. OpenAI Codex agents performed the study and automated checks without independent human review.
