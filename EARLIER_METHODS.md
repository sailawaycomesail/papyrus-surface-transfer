# Reproduce the Scroll 1 detector comparison

[Protocol](results/earlier/protocol.json) · [Frozen file hashes](results/earlier/freeze.json) · [Detector and scan sources](results/earlier/gp_sources.json) · [CPU implementation](EARLIER_MODEL.md) · [Data terms and credits](DATA.md)

Run from the root of a complete release on little-endian Linux. Use one shell throughout. **To verify the published metrics only**, complete the first two sections. This needs the original annotations and the shipped score maps, with no CT download, GPU or model weights. **For a full replay**, continue through the remaining sections. The measurements use the released registrations. They do not refit those registrations or train a detector.

## Prepare a clean workspace

Use a writable parent directory and a new sibling folder. The example uses `uv` and keeps downloads and outputs outside the release. Allow about 1 GiB for the public scan and geometry cache, 261 MiB for the six rendered inputs across both cases and 145 MiB for the checkpoint, plus space for the environments. The cache estimate includes the optional illustration reads and can vary.

```sh
set -eu
umask 077
run=$(mktemp -d ../earlier-run.XXXXXXXX)
echo "$run"
export SCROLL_CACHE="$run/scan"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
uv venv --python 3.14 "$run/core"
P="$run/core/bin/python"
uv pip install --python "$P" -r requirements.txt
"$P" - <<'PY'
from hashlib import sha256
from pathlib import Path
import json

pins = json.loads(Path("results/earlier/freeze.json").read_bytes())
for name, expected in pins.items():
    if sha256(Path(name).read_bytes()).hexdigest() != expected:
        raise ValueError(name)
print(len(pins), "frozen files verified")
PY
```

The reference core used CPython 3.14.4. The manifest covers the protocol, rosters, source pins and calculation code. Keep the archived results in place. The plan, measurement and scoring scripts compare against existing JSON files and can create them if absent. Stop on a mismatch and check input versions before proceeding.

## Recover annotations and check the released scores

Get the aligned [w016](W016_LABELS.md) and [46527](REPLICA_LABELS.md) annotations directly from the publisher. Credit the Vesuvius Challenge annotation contributors and the ScrollPrize alignment team. Keep caches, pixel masks and overlays private. Use a distinct directory for each case. Skip the two fetch commands if the same verified caches already exist. The w016 fetch requires a new directory, including after an interrupted download.

```sh
"$P" cross_labels.py "$run/labels-w016" --fetch
"$P" replica_labels.py "$run/labels-46527" --fetch --classes
for id in w016 46527
do
    "$P" earlier_score.py "$id" "$run/labels-$id"
done
```

Pass the **cache directory**, including annotation indices and compressed objects. The optional validation-only NPZs from the label guides omit the separate region. The scorer verifies the published score array hashes and window order, then compares the complete report with `results/earlier/<id>-metrics.json`. This step reads the saved logits. The [local output check](#check-local-outputs-and-recompute-the-metrics) scores fresh predictions.

Annotations are on plane 10 of a 21-plane stack. Use `inklabels` only where the relevant support mask is true. Zero outside support is ignored. The primary group uses `validation_mask`. The supplementary `separate` group uses a spatially restricted part of the published `supervision_mask`. Its spatial filters differ from the label guides. Treat these additional measurements as supplementary evidence.

## Rebuild the rosters and render the CT

The following commands automatically retrieve missing public geometry, calibration files and level-0 CT ranges into `SCROLL_CACHE`. The plan reads annotation support and geometry without consulting ink classes. The measurement reads the frozen roster. It needs no annotations if the supplied plan is used directly.

```sh
for id in w016 46527
do
    "$P" earlier_plan.py "$id" "$run/labels-$id"
    "$P" earlier_measure.py "$id" "$run/$id" --workers 2
done
```

Each output directory must be new. Retain the shared cache on a retry and use a fresh output path. A successful run writes `case.json` last. The six unscaled uint8 arrays have shape `[windows, 26, 64, 64]` in window, depth, row, column order. Rows follow `eligible` in each plan, validation first. The input receipts compare SHA-256 of each contiguous array, all-zero window indices and per-window correlation with the earlier CT across all 26 planes, rounded to eight decimal places.

| Case | Fine trace volume | Earlier CT | December CT | Validation + separate windows |
|---|---|---|---|---:|
| [PHerc0139 w016](results/earlier/w016-plan.json) | 20260102150214 | 20250728140407 | 20261223220525 | 91 + 160 |
| [PHerc0814 46527](results/earlier/46527-plan.json) | 20260309142202 | 20250804134230 | 20261223201937 | 70 + 107 |

The [w016](results/cross/sources.json) and [46527](results/replica/sources.json) source lists pin the fine mesh and revision 2 calibration. Apply that transform to obtain the earlier 9.362 µm lattice. The 46527 lattice must also match the published t2 vertices exactly in float32. `previous` samples the earlier scan. The December views use the same coordinates (`unchanged`), XY shifts and a linear Z correction (`axial`), a full `affine` map or the released `smooth` map. `opposite` negates the normal on the smooth map.

**Sampling.** Start both axes at zero. A global detector index `i` maps to control coordinate `(i + 0.5) × 7.91 / (5 × 9.596)`. Use nonoverlapping 64 × 64 windows and a one-pixel halo for derivatives. Bilinear interpolation requires four valid controls with edges at most eight voxels long. Take centered differences where possible, one-sided differences next to gaps, and normalize the row tangent crossed with the column tangent. Every interior point must have a valid frame, and the full depth range must fit the scan in every view. Partial windows are excluded.

For zero-based plane `k = 0…25`, trilinearly sample at the surface plus `(k − 15) × 7.91 / 9.362` coarse voxels along that normal. Round to nearest, ties to even, and clip to uint8. Plane 15 is the surface. Negating the normal changes the asymmetric physical depth range. Reversing a saved stack would put the surface at plane 10. The [pitch and orientation assumptions](GP_PROVENANCE.md) cannot establish the correct sheet or recover native scan resolution.

**Separation.** The supplementary windows including their halos must avoid the 128 × 128 pooled tiles touching validation. Exclude neighbors within one detector block on both axes of an eligible validation window. Also exclude shared 64³ chunk indices with eligible validation, earlier same-surface validation or that surface’s earlier survey, across both scans. Rejection reasons are in each plan. Windows within a group can share CT chunks. These checks do not exclude every historical read.

## Regenerate all six score maps

Use a second environment for CPU inference. Download Youssef Nader’s [published checkpoint](https://huggingface.co/scrollprize/timesformer_GP_scroll1/resolve/edf2a21f0c4d6464573fa7f6777bfaa8a25e3bba/model.safetensors) once. The local loader verifies its size and digest before decoding tensors.

```sh
uv venv --python 3.12 "$run/cpu"
T="$run/cpu/bin/python"
uv pip install --python "$T" numpy==2.5.5
uv pip install --python "$T" torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export EARLIER_CHECKPOINT="$run/model.safetensors"
curl --fail --location --retry 3 --output "$EARLIER_CHECKPOINT" \
    https://huggingface.co/scrollprize/timesformer_GP_scroll1/resolve/edf2a21f0c4d6464573fa7f6777bfaa8a25e3bba/model.safetensors
echo "490a98f9491e1180274ed3a0c0a9c611d73a0109c0e0c0fbba1097562a972488  $EARLIER_CHECKPOINT" | sha256sum -c -
"$T" -m unittest test_earlier_model
for id in w016 46527
do
    "$T" earlier_predict.py "$run/$id" "$EARLIER_CHECKPOINT"
done
```

The predictor checks each input digest, clips values to 200 and multiplies by the float32 reciprocal of 255. It runs successive pairs on one CPU thread and reshapes the 16 raw outputs to 4 × 4 in row-major order. It compares against the published logits with absolute tolerance 0.0001 and zero relative tolerance, then creates `<view>-logits.npy` beside each CT array. It refuses to overwrite predictions. Use `--view smooth` to run just one missing view. No score blending, enlargement, sigmoid or threshold enters evaluation.

## Check local outputs and recompute the metrics

This optional stricter check compares every CT window hash, collects a local copy of each score archive and recalculates the metrics from the new predictions. It reports exact equality separately from the numerical tolerance. CPU differences can change a near tie and therefore a rank statistic even when predictions pass the tolerance check.

```sh
"$P" - "$run" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
from earlier_predict import ROOT, VIEWS, collect, digest
from earlier_score import counts, report

run = Path(sys.argv[1])
for case in ("w016", "46527"):
    folder = run / case
    def read(suffix):
        return json.loads((ROOT / f"{case}-{suffix}.json").read_bytes())
    plan = read("plan")
    blocks = read("blocks")
    for view in VIEWS:
        ct = np.load(folder / f"{view}.npy", mmap_mode="r", allow_pickle=False)
        if [digest(window) for window in ct] != blocks[view]:
            raise ValueError((case, view, "CT block mismatch"))
    scores = collect(folder)
    with np.load(ROOT / f"{case}-scores.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(scores["block"], ref["block"])
        for view in VIEWS:
            np.testing.assert_allclose(scores[view], ref[view], rtol=0, atol=1e-4)
    with (run / f"{case}-scores.npz").open("xb") as f:
        np.savez_compressed(f, **scores)
    truth = counts(case, run / f"labels-{case}", plan)
    data = report(truth, scores, plan["eligible"])
    with (run / f"{case}-metrics.json").open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    exact = {k: digest(a) for k, a in scores.items()} == read("scores")
    print(case, "exact arrays", exact, "exact metrics", data == read("metrics"))
PY
```

For each pooled pixel index `p`, independently on each axis, compute `cell = ((2*p + 1) * 9596) // (2 * 16 * 7910)`. The global block index is `cell // 4` and the local output index is `cell % 4`. Each labeled center contributes once. The primary comparison uses pooled, tie-aware average precision for smooth versus unchanged within each scroll’s validation group. The report also includes AUROC, equal-weight mean AUROC across two-class blocks, blockwise and leave-one-block-out AP differences, a circular two-cell shift along both axes inside each block, and one vote per cell with at least 88 supervised centers and a strict class majority. In the majority report, `pixels` counts votes. Scores within a window share context.

## Replay with the upstream implementation

The separate decoder and reference network check the same weights, first on three synthetic arrays and then on all real windows. The synthetic comparison allows absolute and relative errors of 0.00002. The real replay checks input and score digests and reports each recalculated array hash and maximum absolute logit error, with the same 0.0001 absolute tolerance. Use `--views previous smooth` to restrict a real replay.

```sh
uv pip install --python "$T" --no-deps timesformer-pytorch==0.4.1 einops==0.8.0
"$T" earlier_parity.py "$EARLIER_CHECKPOINT"
for id in w016 46527
do
    "$T" earlier_replay.py "$run/$id" "$EARLIER_CHECKPOINT"
done
```

The [synthetic fixture](earlier_parity.json) records the tested packages. All twelve output arrays in the [full replay](results/earlier/replay.json) reproduced the published hashes. This checks the model implementation using the selected source package. The exact historical training environment is unknown.

## Regenerate the paired illustration data

These optional reads include extra XY sections outside the detector inputs. Each [fixed example](results/earlier/examples.json) uses 36 adjoining windows. The measurement verifies the input windows, selected logits and sampled data against the release, then writes a new archive. Figure verification uses the shipped example archive and requires matching Pillow and DejaVu Sans rendering.

```sh
for id in w016 46527
do
    "$P" earlier_example.py "$id" --measure "$run/$id-example.npz"
    "$P" earlier_example.py "$id" --verify
    "$P" earlier_bundle.py verify "$id"
done
"$P" earlier_figure.py --verify
"$P" earlier_view.py --verify
```
