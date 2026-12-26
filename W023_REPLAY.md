# Check the w023 scores or try another map

[Results and field atlas](W023.md) · [Spatial audit](CLEARANCE.md) · [Earlier TIFF tool](SWEEP.md)

Use the complete v2.17.0 checkout. The offline grade needs the original byte and float32 maps, the matching masked annotations and the w023 cohort in the audit directory. They are all included. No detector, CT download, model checkpoint or GPU is needed for that step.

## Offline checks

Run from the project root. These Bash commands use a fresh directory and the [core packages](requirements.txt) on Linux. Skip environment creation if the packages are already available.

```bash
LAB="$(mktemp -d)"
uv venv --python 3.14 "$LAB/core"
PY="$LAB/core/bin/python"
uv pip install --python "$PY" -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" w023_eval.py --out "$LAB/grade.json"
cmp "$LAB/grade.json" results/clearance/w023/grade.json
"$PY" -m unittest -v test_w023
"$PY" w023_view.py --verify
```

The evaluator checks the study receipts and prediction hashes, reassembles every field, compares all 589,349 mark bytes on the common mask and recomputes all three pools plus each field. It stops on a different recorded grade. The test suite also checks ties, per-field indexing, masks at crop boundaries, placement on the original window grid and invalid alternative inputs. To verify the figure, run `"$PY" w023_figure.py --verify`. Its [font checks](bridge_figure.py) require the specific DejaVu Sans, Sans Bold and Serif used on Ubuntu with `fonts-dejavu-core` 2.37-8build1. The HTML file needs no fonts installed. Use `--out NEW_FILE` instead of `--verify` to write a separate figure or viewer. Exact compressed bytes may vary with zlib or image library builds.

### Data layout

All coordinates use zero-based row, column order on the 9.596 µm level-2 canvas. The arrays have 896 rows and 1,152 columns. Add **6,784** to a local row and **9,344** to a local column. The upper left pixel is included and the lower right limit is excluded.

| File | Contents |
|---|---|
| [maps.npz](results/clearance/w023/maps.npz) | Float32 `mirror`, `diagonal`, `weave`, `full`, `single`, their uint8 `_byte` companions and Boolean CT signal `valid`. All 1,032,192 positions have signal. |
| [reference.npz](results/clearance/w023/reference.npz) | `origin` as two int32 coordinates, uint8 central pooled CT plane `center`, Boolean grading `mask`, Boolean subset `clearance`, uint8 `marks`. Use `marks > 0` only within `mask`. Outside it, zero is a storage placeholder. |
| [Audit masks](results/clearance/audit/masks.npz) | Use `clearance_audit.cohort("w023")` for 52 absolute origins, 52 separate 128-square masks and 52 screen flags in the exact grading order. |
| [grade.json](results/clearance/w023/grade.json) | Original field and pooled results under `byte` and `float32`. Each contains `all`, `clearance`, `remaining`, `fields` and `mixed`. |
| [record.json](results/clearance/w023/record.json) | Local timing, ledger digests, checkpoint identity, original array hashes and summaries of the CPU, placement and ranking checks. |

The following example recovers the exact input to the primary rank comparison. The two vectors are in the same row-major order. The historical hash of mark bytes uses field order instead, which the evaluator reconstructs.

```python
from pathlib import Path
import numpy as np
from w023_eval import measures

root = Path("results/clearance/w023")
with np.load(root / "reference.npz", allow_pickle=False) as ref, \
     np.load(root / "maps.npz", allow_pickle=False) as scores:
    use = ref["mask"] & scores["valid"]
    y = ref["marks"][use] > 0
    for name in ("mirror_byte", "diagonal_byte"):
        print(name, measures(y, scores[name][use]))
```

### Grade a local alternative

Supply one fully populated, upright 896 × 1,152 float32 score map in [0, 1], with higher values indicating greater model evidence for a mark. The evaluator accepts a NumPy `.npy` file or a single grayscale MinIsBlack TIFF page. It checks shape and values. Check the orientation and origin of your own map before grading. The following makes a known control using the published Full scores.

```bash
"$PY" - "$LAB/full.npy" <<'PY'
import sys
import numpy as np
with np.load("results/clearance/w023/maps.npz", allow_pickle=False) as a:
    with open(sys.argv[1], "xb") as f:
        np.save(f, a["full"], allow_pickle=False)
PY
"$PY" w023_eval.py --candidate "$LAB/full.npy" --out "$LAB/comparison.json"
```

Check `candidate` against `full`. For a new map, inspect `candidate_minus_mirror_ap` for all three pools, `candidate_mixed` for wins and losses, and the individual `fields`. Each comparison keeps the original support fixed. New tests on this published reference are retrospective.

## Recover the inputs from the public source

The [CT ledger](results/clearance/w023/input.json) and [annotation receipt](results/clearance/w023/grade.json) pin the paths and SHA-256 hashes under the [Vesuvius Challenge open data bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/). Only `--fetch` permits the source reader to download missing objects. Without it the reader requires a complete local cache. Existing files must pass their hash checks. Choose unused output names.

```bash
"$PY" w023_source.py ct --cache "$LAB/ct-cache" --fetch \
  --out "$LAB/input.npy" --tiff "$LAB/input.tif"
"$PY" ink_sweep.py "$LAB/input.tif" --mode diagonal --roi 128 128 896 1152 --plan
"$PY" w023_source.py marks --cache "$LAB/mark-cache" --fetch \
  --ct "$LAB/input.npy" --out "$LAB/reference.npz"
```

The first command reads only CT. The third checks the w023 September class shard on the same canvas and compares the reconstruction with the released reference. Run it without `--ct` and `--out` if only the annotations need checking. The [geometry replay](GEO_REPLAY.md) covers the validation and supervision masks separately. No legacy class data are needed.

The surface is `20240304161941-w023_20240304161941_flatboi`, PHerc1667 volume `20251217075048`. The native 2.399 µm acquisition has 109 planes and 10,465 × 25,590 positions at XY level 2. We use 99 complete 109 × 128 × 128 byte tiles. Pool zero-based planes 13 through 96 in groups of four by their mean, rounding ties to even. This gives 21 × 1,152 × 1,408 bytes starting at global row 6,656, column 9,216. The detector takes pooled planes 2 through 18. Signal means at least one of these 17 values is nonzero at a position.

Keep the whole stack, including a 128-pixel context margin on every edge of the inner rectangle. A crop of the input to 896 × 1,152 would lose context. Starting at the original canvas origin with stride 64, **285** complete 128-square windows meet the requested rectangle. These form 15 rows by 19 columns, with four contributions at every output position. The crop origin is a multiple of 128 on both axes, so the standalone tool preserves the alternating Weave phase. The predictor also checks its origins against the whole parent grid.

## Recompute the predictions

Use a separate detector environment and the [pinned model setup](W029_METHODS.md#start-with-separate-environments). That setup defines `CPU` and `INK_REFERENCE_CHECKPOINT`. Keep `PY` and `LAB` from above. The [ScrollPrize weights](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) stay outside this release. The [numeric loader](CROSS_MODEL.md) checks SHA-256 `e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab` before reading tensor bytes and never unpickles the checkpoint.

```bash
"$CPU" w023_predict.py --ct "$LAB/input.npy" --out "$LAB/maps.npz"
"$PY" w023_eval.py --maps "$LAB/maps.npz" --out "$LAB/replay.json"
```

The original run used an RTX 3060 Ti, PyTorch 2.6.0+cu124, NumPy 2.5.5 and batches of four. In a compatible CUDA environment, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python and add `--device cuda --batch-size 4`. The predictor defaults to CPU with batch size one. All results use float32 without TF32. Changing the runtime, device or batch can change low-order bits. For a differing run the evaluator adds `local_vs_published` with the count, maximum absolute difference and hash for each output array. For identical arrays it verifies the original grade. The optional `--delay` is a pause in seconds after each batch.

For one schedule alone, install `tifffile==2026.12.12` in the model environment and use [ink_sweep.py](SWEEP.md). Its float score is directly usable as an alternative.

```bash
"$CPU" ink_sweep.py "$LAB/input.tif" "$LAB/one" --mode diagonal --roi 128 128 896 1152
"$PY" w023_eval.py --candidate "$LAB/one/score.tif" --out "$LAB/one.json"
```

## Numerical conventions and limits

The [view table](sweep_views.py) orders the first four orientations as 0°, 180°, 90° and 270° counterclockwise, followed by those rotations after reversing columns. Mirror uses 0, 5, 4, 1. Diagonal uses 0, 1, 6, 7. Weave alternates Mirror with 2, 7, 6, 3 by the parity of the sum of the two window indices. Full uses all eight and Single uses 0. Undo each orientation before applying the CPU sigmoid to each aligned logit. Average selected probabilities in float32. For blending, normalize the outer product of two nonperiodic Hann windows to peak one, floor the weights at 0.001 and divide each accumulated score by its total weight. Store the byte result by truncating the final float32 product with 255.

AP groups identical scores and credits precision after the complete tie. AUROC uses half credit for a tie. For the top tenth take `max(1, floor(n / 10))` positions, splitting the final tie in proportion to its marked fraction. Single-class groups still have top-tenth precision but AP and AUROC are null by convention. A [second calculation](w023_eval.py) walks descending score blocks, checking the [class-separated rank implementation](p2_rank.py) and the separate cutoff calculation within 2 × 10⁻¹⁴.

During the original test, a CPU check on 15 of the 285 windows covered 1,966,080 view probabilities. Maximum absolute GPU versus CPU difference was 2.27 × 10⁻⁶ or less. Reusing saved view outputs with a separately indexed assembly reproduced all 5,160,960 score values at each precision. These details are historical receipts. The portable replay regenerates final maps from the verified source without relying on the original device logs or private per-batch files.

Credit the [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite), data creators listed in [DATA.md](DATA.md), the segmentation, alignment and annotation contributors, and the [ScrollPrize model authors](https://huggingface.co/scrollprize/ink_9um). The pooled and masked derivatives, maps and research visuals retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. Original code is [MIT licensed](LICENSE). OpenAI Codex agents performed the research, programming and automated checks.
