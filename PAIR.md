# Compare two orientations of a local CT stack

Run a 9 µm ink detector twice on the same papyrus, once as supplied and once turned 180° in the plane. Inspect the two responses, their mean and where they disagree. You can use your own 21-page TIFF or start with two registered examples from different scans of PHerc0841.

The program runs locally on a CPU. It never fetches a file or sends data anywhere. The kit contains Python source, small example TIFFs, tests and credits. Obtain the weights separately.

## Start with one patch

Extract the ZIP to an empty directory and open a terminal there. These commands use Python 3.12 on Linux. A working NumPy and tifffile installation is enough to check inputs. The optional first command verifies the extracted files on systems with GNU coreutils.

```sh
sha256sum --check SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 tifffile==2026.12.12
python pair.py examples/fine.tif --plan
```

Expect one window, two forward passes and 16,384 supported centers. Planning reads the stack and any supplied support mask. It writes nothing and requires no model. Each additional populated window costs two forward passes.

For inference, install CPU PyTorch and save the [publisher's pinned checkpoint](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) outside the kit. Installing packages and obtaining weights are the only online setup steps. The example below assumes you saved the file one directory above the kit.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$PWD/../step-075000.pth"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python pair.py examples/fine.tif fine-result
python pair.py examples/donor.tif donor-result
python -m unittest -v test_pair
```

Only the ScrollPrize hybrid, seed 42, step 75,000 is supported. The loader requires exactly 138,360,039 bytes with SHA-256 `e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab`. It verifies the local tensor layout, reads numeric members directly and never deserializes the checkpoint's pickle. Use `--checkpoint /path/to/step-075000.pth` to override the environment variable.

## Read the outputs

Open `paired.tif` alongside `baseline.tif` and `turn.tif` with the **same display limits of 0 to 1**. In Fiji use Image → Adjust → Brightness/Contrast → Set. Check `disagreement.tif` where details differ and keep `valid.tif` with every exported map. Compare underlying CT in the two example stacks at the same row, column and depth. The two acquisitions differ in resolution and contrast. In the tested one-thread Linux CPU run, the mean absolute response difference between orientations was approximately 0.05748 for the fine example and 0.04601 for the donor. These are replay checks, without labels or accuracy claims.

| File | Meaning |
|---|---|
| `baseline.tif` | Float32 response from the original orientation |
| `turn.tif` | Float32 response after a half turn, rotated back into the input frame |
| `paired.tif` | Equal mean of the two blended maps |
| `disagreement.tif` | Absolute difference between those maps |
| `valid.tif` | Uint8, 1 for a supported center, 0 for missing data |
| `coverage.tif` | Uint8 number of contributing windows per orientation, zero outside support |
| `pair.json` | Input and output array hashes, model identity, version information, processing rules, coverage and omission counts |

All six images use the input row and column coordinates. Unsupported float pixels are NaN. Some TIFF viewers display these as black. Treat them as missing. A high response is a detector suggestion for inspection. These values are uncalibrated. Disagreement measures sensitivity to the half turn. Both views share the same model and CT and can agree on a mistake. Neither agreement nor a bright pixel establishes that a mark is ink.

## Try another surface

```sh
python pair.py my-stack.tif --valid my-mask.tif --plan
python pair.py my-stack.tif my-new-result --valid my-mask.tif
```

- Supply one local grayscale TIFF of 21 consecutive uint8 pages ordered by depth. Each page must have the same height and width, both at least 128. Use top-left orientation, minimum intensity black and one sample per pixel. Flatten pyramids and separate channels or time points first. Physical TIFF page order defines depth. No external OME references, scale metadata or orientation tags are used to reconstruct the stack. Uncompressed grayscale TIFFs avoid optional codecs.
- Choose a registered surface-volume stack near the detector's intended 9 µm scale in all three directions. The program cannot infer the right sheet, verify depth order or correct physical pitch. It only turns the two spatial axes. The page sequence stays fixed. A raw tomographic cube is usually not a suitable input.
- Optional `--valid` accepts one matching grayscale page of 0/1 or 0/255 values. Mark unsupported rays zero. Without a mask, a center is kept when any of zero-based pages 2 through 18 is nonzero there. With a mask, **both** checks must pass. This dropout convention can exclude truly dark columns and miss partially corrupt ones. It cannot replace a geometry mask. Use the mask to exclude rays with missing required depths.
- Rejected columns are zeroed before normalization. Zeros enter the normalization, and holes can affect nearby predictions. A wholly unsupported window contributes nothing. A wholly unsupported input stops with an error. Each run needs a new output directory under an existing parent.
- The implementation keeps the stack and output rasters in RAM, scoring one window at a time. For large surfaces, check the planned count and available memory first. Cropping changes context, window placement and predictions along the edges. An independently scored subcrop need not reproduce the corresponding part of a full canvas.

## Calculation and replay

Window origins start at zero on each axis and advance in steps of 64. If needed the final 128-square window ends flush with the last row or column. No artificial padding is added. Normally up to four windows contribute. The final adjustment can raise this to nine.

Each window uses `p2_cpu.predict` with one CPU thread. The reference detector center-crops to pages 2–18 inclusive and robustly normalizes all 17 pages together, including zeros. It produces a logit map separately for each orientation and applies the sigmoid before merging. Restore the turned map to the original orientation. Accumulate each orientation's responses and weights in row-major order as float32. Weights are the outer product of a nonperiodic 128-point Hann window, normalized to peak one and floored at 0.001. Divide by the weight sum and average the two merged maps. No thresholding, fitting or annotation files enter the program.

The examples each span one window. Larger stacks also exercise blending. The synthetic tests check mask behavior, irregular edges, probability combination, TIFF readback and agreement with the study merger on a four-tile mosaic. With PyTorch and `INK_REFERENCE_CHECKPOINT` set, an additional test checks both orientations against separate CPU calls. Floating-point results can vary slightly across CPU libraries. The kit uses the same predictor as the study, with a rectangular input canvas and explicit missing values on output.

In the full project tree, `python pair_kit.py --verify` compares every ZIP member with the local sources and regenerated example TIFFs. To create a separate archive, run `python pair_kit.py --out ../my-pair.zip`. These build commands need only NumPy and tifffile. The small kit omits the full project and build inputs.

## Sources and reuse

The [Vesuvius Challenge data](https://scrollprize.org/data) and the example images and their derivatives are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep `DATA.md` and these change notes with redistributed examples or outputs. The [full project data notes](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.12.0/DATA.md) provide context for links outside the kit. Your own inputs may carry different terms. Original software is MIT licensed. Credit the [ScrollPrize model and Villa contributors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) for the detector. OpenAI Codex agents conducted the research, implementation and automated checks. The data providers have not reviewed or endorsed the results.

Both images reproduce [field A from the signed-depth example](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.12.0/BRIDGE.md) on PHerc0841, segment `20260220213127`, starting at row 640 and column 3328. The fine reference pools groups of four 2.403 µm layers. The donor uses a bicubic Villa render on the registered 9.366 µm scan, taking native pages 80, 76, …, 0. Both use signed depths `(4j − 39.5) × 2.403` µm for zero-based page `j`. Page 10 is +1.2015 µm. The examples include no labels. See the [detector architecture and normalization notes](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.12.0/CROSS_MODEL.md) for the underlying single-pass model.
