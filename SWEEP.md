# Score an exact region of a CT stack

[Download the v2.14.0 TIFF kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.14.0/results/w029/sweep.zip) and extract it into an empty directory. The kit includes a 384 × 384 surface-volume example from PHerc1667 and a local CPU or CUDA detector command. Supply the checkpoint separately.

**Keep the complete stack as input.** Use `--roi` to choose a region. The program scores the same overlapping windows as a full run, including the context outside the requested rectangle. Cutting the TIFF first can change the predictions.

## Try the center field

Open a terminal in the extracted directory. These examples use Python 3.12 on Linux. You can check the files, inspect the input and plan inference without PyTorch. The first command uses GNU coreutils.

```sh
sha256sum --check SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 tifffile==2026.12.12
python ink_sweep.py example.tif --roi 128 128 128 128 --plan
```

The default `full` mode uses eight orientations. The center needs **9 windows and 72 view evaluations** at batch size one. Scoring all 384 × 384 pixels takes 25 windows and 200 evaluations. The first example below uses just one view per window to check your setup quickly.

Install CPU PyTorch and save the [ScrollPrize checkpoint](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) outside the kit. The example assumes you saved it one directory above. Once you have the packages and weights, all processing works offline. The program never downloads a model or uploads a stack.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$PWD/../step-075000.pth"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python ink_sweep.py example.tif quick --mode single --roi 128 128 128 128
python ink_sweep.py example.tif center --roi 128 128 128 128
```

Use `--checkpoint PATH` to override the environment variable. The pinned 9 µm hybrid, seed 42, step 75,000 is 138,360,039 bytes with SHA-256 `e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab`. The loader verifies the file and tensor layout and reads the numeric arrays directly. It does not deserialize a pickle.

Open `quick/score.tif` beside `center/score.tif`, with both display ranges fixed at 0 to 1. In Fiji use Image → Adjust → Brightness/Contrast → Set. Compare the same position in the center of `example.tif`. Add 128 to each local row and column to find that position in the 384-square stack.

## Replay check

The center starts at global row 3328, column 7040 in the original level-2 canvas. Its 16,384 positions all have four contributing windows. The nine neighboring fields contain every input needed for this center. The outer edges of the example lack some surrounding study context. Compare the **center** to the published study. With the same input, options and computing environment, a requested ROI also matches the corresponding crop of a full run on this TIFF.

The following check compares the two decoded score hashes to the one-thread CPU study, batch size one. The reference values in `example.json` are SHA-256 over row-major little-endian float32 pixels. They are independent of TIFF headers. Runtime, CPU kernels, GPU and batch size can affect low-order bits.

```sh
python - <<'PY'
import json
from pathlib import Path

reference = json.loads(Path("example.json").read_bytes())["center_score_sha256"]
for folder in ("quick", "center"):
    result = json.loads((Path(folder) / "sweep.json").read_bytes())
    observed = result["outputs"]["score.tif"]["array_sha256"]
    print(folder, observed, "exact" if observed == reference[result["mode"]] else "differs")
PY
python -m unittest -v test_ink_sweep
```

The tests check irregular edge placement, masks, readback and crop equality across all nine modes. With PyTorch and the checkpoint environment variable, they also compare a batched CPU crop with its full map. A matching hash establishes numerical replay. It cannot establish reading accuracy.

## Use a different stack

```sh
python ink_sweep.py my-stack.tif --valid my-mask.tif --mode mirror --plan
python ink_sweep.py my-stack.tif my-result --valid my-mask.tif --mode mirror
python ink_sweep.py my-stack.tif detail --valid my-mask.tif --mode mirror --roi 16 24 80 96
```

- Use 21 consecutive uint8 grayscale TIFF pages in depth order, with at least 128 rows and columns per page. Supply a surface volume near the model's intended 9 µm scale in all three directions. Verify the sheet, depth sign, phase and pitch independently. The tool preserves physical page order and performs no registration or resampling.
- Supply top-left orientation, minimum intensity black, one sample per pixel and no pyramid. Use uncompressed TIFFs to avoid optional codecs. The whole input stack is read into RAM even for a small ROI.
- Optional `--valid` takes one matching 0/1 or 0/255 support page. A position must pass this mask and have some nonzero CT on zero-based pages 2 through 18. The signal check can exclude a truly dark ray or miss partially corrupt data. Mark known holes in the mask. Unsupported columns are zeroed before scoring and can influence nearby predictions. A completely unsupported stack is rejected.
- `--roi TOP LEFT HEIGHT WIDTH` takes zero-based input coordinates and a positive extent. Omit it for the entire map. Choose a new directory for each run. Use `ink_sweep.py` as the entry point. The bundled `pair.py` supplies shared TIFF and masking helpers.

| Output | Meaning |
|---|---|
| `score.tif` | Float32 response from 0 to 1, NaN where unsupported |
| `valid.tif` | Uint8 support, 1 usable and 0 missing |
| `coverage.tif` | Uint8 count of contributing windows, zero where unsupported |
| `sweep.json` | Region, input and output hashes, device, model, versions, support, workload and timing |

Keep the validity map with the response. Some viewers show missing floats as black. The values are uncalibrated suggestions for inspection. Several views of the same acquisition can share errors.

## Choose a computation budget

Every window is 128 × 128. Starts advance by 64 pixels, with a final window flush against each far edge. Window indices count starts on the **original full input**, before blank removal or ROI selection. This includes irregular terminal starts.

| `--mode` | Views per window | Orientations |
|---|---:|---|
| `single` | 1 | Original |
| `cycle` | 1 | A repeating 2 × 2 pattern with turns 0°, 90° on the first row and 180°, 270° on the second |
| `pair` | 2 | Original and 180° |
| `mirror` | 4 | Original, row flip, column flip, both flips |
| `rotations` | 4 | The four quarter-turn orientations |
| `diagonal` | 4 | Original, 180° and both diagonal reflections |
| `weave` | 4 | Mirror group on even row-index plus column-index parity, quarter-turned group on odd parity |
| `reverse` | 4 | The opposite weave parity |
| `full` | 8 | All four rotations and their reflections, the default |

Turns are counterclockwise in the image plane. Depth stays fixed. The detector robustly normalizes pages 2–18 together, including zeros. Each view is scored separately and put back in the input orientation. Apply sigmoid to each logit map, average probabilities within each window, then accumulate in float32 row-major order. The blend uses a nonperiodic Hann outer product normalized to peak one and floored at 0.001. Averaging at this stage can change rounding relative to the older paired TIFF command.

## Optional CUDA

Use a separate environment with NumPy and tifffile as above. On a compatible NVIDIA system the tested PyTorch build is 2.6.0+cu124. Keep the checkpoint environment variable set. Configure cuBLAS **before** launching Python.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python ink_sweep.py example.tif gpu-center --roi 128 128 128 128 --device cuda --batch-size 1
```

The CUDA path requests deterministic algorithms and disables TF32, autocast and cuDNN benchmarking. CUDA is opt-in. The command fails if unavailable. Batch size can be 1, 2 or 4. Start with one and check memory before increasing it. Use the same device, software, precision settings and batch size for crop comparisons.

Batches group windows with identical orientations. The ROI retains complete contributing batches so a window keeps its batch size and slot. `batch_companions` counts evaluated windows outside the ROI. `forward_passes` counts input views including companions. `batched_calls` counts network calls. Compare like-for-like settings. The reported timings separate input and planning, model setup and inference with blending. They exclude output writing and interpreter startup. Hardware load, warm caches, output area and mask density can all affect timing.

## Provenance and reuse

This example derives from the [Vesuvius Challenge](https://scrollprize.org/data) PHerc1667 [w029 surface volume](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr/2/.zarray), volume 20251217075048. Starting at level-2 row 3200, column 6912, nine adjacent 128-square fields were joined without spatial resampling. Zero-based layers 13–96 were averaged in groups of four and rounded to nearest uint8 with ties to even. This gives 9.596 µm sampling from a 2.399 µm depth step. The example contains no annotations. This segment was monitored during model development, so the comparison cannot establish performance on unseen specimens.

See the [source hashes](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.14.0/results/w029/ct.json), [score hashes](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.14.0/results/w029/scores.json) and [complete attribution](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.14.0/DATA.md). Keep `DATA.md`, `example.json` and this change description when redistributing the example or derived outputs under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Other inputs may carry different terms. Original code is MIT licensed. Credit the [ScrollPrize model and Villa contributors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) for the detector. OpenAI Codex agents conducted the research, implementation and automated checks. The data providers have not reviewed or endorsed these results.

In the full v2.14.0 source tree, `python sweep_kit.py --verify` checks all kit members against the local source and pinned decoded example. Add `--ct PATH` to reconstruct the example independently from the CT-only archive produced by `w029_ct.py`. To rebuild into a new file run `python sweep_kit.py --ct PATH --out ../new-sweep.zip`. Packaging needs no weights or PyTorch.
