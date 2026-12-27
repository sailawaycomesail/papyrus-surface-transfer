# Compare CT ink predictions with an infrared photograph

**[Download the offline comparison](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.43.0/results/camerapair/camera-demo.zip)** · [Get the Python kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.43.0/results/camerapair/camera-kit.zip) · [See all measurements](results/camerapair/study.json)

Which processing choice changes how well the detector finds photographed ink? On one open fragment, reversing the CT stack reduced the chance of ranking a marked position above a clean one from **59.0% to 50.6%**. In a separate test, averaging two views of the same stack improved that chance from **62.3% to 66.8%**. These are rankings on two lines of exposed writing. The bright areas also include conspicuous errors.

Extract the first ZIP on a computer and open **`explore.html`**. No install, network or model is needed. Switch from **Reverse depth** to **Average two passes**. Select a bright patch in the detector output. Is the same location orange on the left, teal, or unmarked? Use the arrow keys to move the square in all three views. **Overlap windows** and **Turn the image** separate the effects of changing the step and changing the view.

![Registered photo labels beside the stored and reversed depth responses, with a shared color scale](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.43.0/results/camerapair/depth.png)

## Compare your own maps

Use this reference only for **PHerc0343P / 20250511003658**, the 8.64 µm, 116 keV surface volume from reconstruction `20250521134555`. Both maps must use the original frame, 3,440 rows by 2,060 columns, with the same origin, sampling and axes. The shape alone cannot verify alignment. A different scan of the piece, a crop, a transposed result or a display preview will give misleading scores. For a different segment, use the [general TIFF workflow](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.43.0/PAIR.md).

1. Open **`compare.html`** from the offline ZIP. Try the eight-position synthetic example to see what happens when inputs have different gaps.
2. Download the original `truth_ink.png`, `truth_noink.png` and `valid.png` from [Domenico Russo’s pinned data folder](https://github.com/DomRusso2/ir-truth-9um/tree/7e96b969d3a1407504db4826543136573bda78b8/data). Use the raw files. Re-encoding changes their checksums.
3. Select **Use my maps**. Choose all three PNGs, then A (baseline) and B (candidate). Each map should be a C-order 2D float32 NumPy file, version 1 or 2, with raw probabilities from 0 to 1 and NaN for missing positions. For example, if your workflow already produces compatible `probability.npy` and `probability_reverse.npy` files, use them in that order. Respect any invalid-run or unsupported-input warnings from the producer.
4. Choose **Compare maps**. Read the class counts and exclusions before interpreting **B minus A**. A zero is a real prediction. A NaN in either file drops that address from both scores. If an application filled missing areas with zeros, use the Python masks below. **Save JSON** records the metrics, counts and file hashes. The page does all calculations locally. There is no upload.

**[Report a result or a problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md)**. Which processing choice did you test? Did the comparison change what you kept? A version, input format and the first failing step or the two class counts are enough. Leave private paths, scans, weights, maps and personal information out of public reports.

### Use Python with TIFF or NumPy

Extract the Python ZIP. In its directory on Linux, run the following commands. The tests use small local examples. Node.js enables an additional browser-scorer check.

```sh
sha256sum --check SHA256SUMS
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python camera_compare.py demo
python camera_compare.py fetch labels
python camera_compare.py check labels
```

Skip `fetch` if the three original PNGs are already in `labels/`. This downloads only those three masks. For your own results, replace the example paths below. Both masks are optional. Use Boolean or unsigned 0/1 or 0/255 support masks. Single-page TIFFs must be scalar, top-left, black-is-zero. Probability maps may be float32 or float64. Each input is limited to 80 MiB.

```sh
python camera_compare.py compare labels baseline.npy candidate.tif \
    --mask-a support.npy --mask-b valid.tif --sensitivity > comparison.json
```

The default comparison uses all jointly supported labels. Only compare different experiments on the same support. The optional checks reuse the same preselected offsets and block boundaries described below.

## What changed on the real fragment?

The original test used an unturned detector with a 128-pixel step. The paired TIFF workflow normally takes a 64-pixel step. We evaluated **both** schedules on both depth orders. A turn means rotating each window 180° in its own plane and rotating its output back before blending. The paired result is the equal mean of the original and restored maps. Neither operation changes depth.

| Step | View | Stored AUROC | Stored AP | Reversed AUROC | Reversed AP |
|---:|---|---:|---:|---:|---:|
| 128 | Original | 0.59015 | 0.20363 | 0.50591 | 0.11472 |
| 128 | Turned back | 0.63621 | 0.19196 | 0.54598 | 0.12125 |
| 128 | Mean | 0.63215 | 0.22898 | 0.53054 | 0.11794 |
| 64 | Original | 0.62275 | 0.22788 | 0.49953 | 0.11263 |
| 64 | Turned back | 0.66766 | 0.20528 | 0.53548 | 0.12116 |
| 64 | Mean | 0.66759 | 0.24577 | 0.51344 | 0.11681 |

**Depth order.** The primary contrast was reversed minus stored AUROC in the first row, **−0.08424**. Reversal keeps the center plane fixed. The unturned stored result improved by 0.03260 when the step decreased to 64. The reversed result fell by 0.00638.

**Two passes.** At step 64 in stored order the mean improved AUROC by **0.04484** and average precision by **0.01789** over the original pass. The turned pass alone had marginally higher AUROC than the mean and *lower* average precision than either the original or the mean. Averaging costs a second pass. The maps show response far from the traces and visible grid structure even after blending.

![Single and averaged CT responses in stored order beside the same photographed labels](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.43.0/results/camerapair/paired.png)

The figures show the full canvas from `explore.html` with controls hidden. Each cell summarizes a 10 × 10 block. Orange and teal show proportions of traced and clean positions. Gray includes positions without a label. The response panels show the mean on supported CT, clipped for display to the common 0.25–0.75 scale. Gray there means missing support. All scores use native, unrounded values.

### How much does placement matter?

The masks identify 227,278 traced positions and 1,827,547 clean ones. All 2,054,825 were supported by every map. We excluded everything else, including unlabeled parts of the 3,850,262-position valid region. AUROC gives half credit for ties. Average precision (AP) sums precision times the recall increment at distinct scores. An all-tied map scores AUROC 0.5 and AP 0.11061. An independent implementation using pooled tie ranks reproduced all 16 comparisons, 48 block omissions and 27 placements. The largest absolute metric or difference discrepancy was below 2 × 10⁻¹⁶.

| AUROC change | All labels | Omit one of 16 blocks | Nine placements |
|---|---:|---:|---:|
| Reverse depth, original pass, step 128 | −0.08424 | −0.12170 to −0.05692 | −0.09188 to −0.07278 |
| Average both passes, stored order, step 64 | +0.04484 | +0.03246 to +0.05873 | +0.03909 to +0.04798 |

The 4 × 4 grid covers the whole frame. Two blocks contain no labels. The nine placements sample responses at the original coordinates and at ±4 and ±9 pixels along one axis at a time. They share 2,049,368 positions, dropping 5,457 clean locations to keep support fixed. No wrapping, registration adjustment or best-shift selection. These ranges describe sensitivity to these checks. Neighboring pixels and repeated measurements are correlated. The ranges have no confidence-level interpretation.

### Scope and prior work

The Vesuvius Challenge team photographed the opened piece in infrared and traced visible letters. [Domenico Russo](https://github.com/DomRusso2/ir-truth-9um/tree/7e96b969d3a1407504db4826543136573bda78b8) placed those labels on this 8.64 µm canvas, estimated 10–80 µm placement accuracy and already showed that depth order mattered for another detector. The masks describe areas with clear evidence. Other faint ink may be missing. Our comparison applies the existing paired TIFF procedure and a different checkpoint to this reference. It supplies a reproducible full-canvas workflow, controlled comparisons and local tools for testing new maps.

The step-128 measurements reproduce an earlier pilot on the same reference. We fixed the step-64 comparisons before running that schedule, after seeing the pilot. They are exploratory. We did no training, fitting, crop selection or tuning against the masks. The [published training manifest](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection/configs/aligned21_fixed_scroll_prior.json) matches the manifest hash in this checkpoint. Its 29 entries exclude this fragment. We cannot verify all actual training or model-selection history. This is one previously studied open fragment, with no new transcription, face determination or demonstrated generalization to rolled material.

## Rebuild the detector maps

Use the Python environment and `labels/` above. The [source inventory](results/camerapair/source.json) identifies the scan and every stored chunk. The optional `--fetch` retrieves about 167 MB from the open bucket. It validates all 329 objects. There are also 130 implicit fill chunks. Keep the cache to resume. Use a local filesystem with hard links, a few gigabytes of working space plus room for PyTorch, and new output names.

```sh
python camera_source.py stack.npy --cache level0 --fetch
python camera_source.py stack.npy
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Save the [seed 42 checkpoint, step 75,000](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) one directory above the kit. The loader checks the file size, SHA-256 and numeric tensor layout. It never unpickles the checkpoint. The tested combination was Python 3.12.15, CPU Torch 2.6.0, NumPy 2.5.5, tifffile 2026.12.12 and Pillow 13.0.0 on Linux x86-64. Changing hardware or libraries can fail the exact array checks.

```sh
export INK_REFERENCE_CHECKPOINT="$PWD/../step-075000.pth"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python camera_predict.py predict stack.npy original --limit 2
python camera_predict.py predict stack.npy original
python camera_predict.py predict stack.npy overlapping --stride 64 --reuse original --workers 2
python camera_predict.py verify original/predictions.npz
python camera_predict.py verify overlapping/predictions.npz
python camera_output.py overlapping/predictions.npz maps
python camera_compare.py compare labels maps/forward.npy maps/forward_paired.npy
python camera_study.py labels original/predictions.npz overlapping/predictions.npz > study.json
cmp study.json results/camerapair/study.json
python camera_gallery.py labels original/predictions.npz overlapping/predictions.npz explore.html
```

The two-window trial is optional. Repeat the full command to resume interrupted work in its matching folder. The original run took about five minutes here on one CPU thread. The two schedules use 331 and 1,305 active windows respectively. Reusing the original parts avoids 331 duplicate calculations. The second command for the overlapping run can also run without `--reuse original`.

**Inputs.** The 31-page stack supplies zero-based pages 5 through 25, also tested in reverse. The detector uses the middle 17. We zero rays with no signal in those 17 layers. Every output covers the same 4,387,232 positions with nonzero support. The detector processes whole 128 × 128 windows with a flush window at each far edge. Each view uses row-major weighted blending with the same floored Hann taper as [pair.py](pair.py). We verified both schedules by separately accumulating all parts and comparing matched contexts with the TIFF runner, including the two far edges.

**Outputs.** Open `maps/forward.tif`, `maps/forward_turn.tif`, `maps/forward_paired.tif` and `maps/forward_disagreement.tif` with a common 0–1 scale. The `reverse` files use the opposite page order. Keep `valid.tif` (support) and `coverage.tif` (contributor counts) with the results. Unsupported probabilities are NaN. The unturned and paired outputs are also supplied as local NPY files for `compare.html`.

**Check against the upstream scorer.** Run `python camera_output.py original/predictions.npz upstream-maps --upstream labels`. This export first requires the entire upstream valid region to be supported. Only missing values outside it become zero. In a separate copy of the [pinned upstream project](https://github.com/DomRusso2/ir-truth-9um/blob/7e96b969d3a1407504db4826543136573bda78b8/scripts/score_map.py), run `python scripts/score_map.py /path/to/upstream-maps/forward.npy /path/to/upstream-maps/reverse.npy`. The author’s quantized scorer gave AUROCs of 0.5901 and 0.5059. Of 2,000 random placements for each map, 16 and 1,065 respectively matched or exceeded its score. This assesses each map separately. It gives no test of the difference between them.

## Credits

CT, infrared photography, original alignment and letter tracing by the Vesuvius Challenge team and contributors. [Registration and reference masks by Domenico Russo](https://github.com/DomRusso2/ir-truth-9um/tree/7e96b969d3a1407504db4826543136573bda78b8). Derived measurements and reduced figures retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) under the [source terms](https://scrollprize.org/data). [ScrollPrize hybrid model](https://huggingface.co/scrollprize/ink_9um/blob/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/README.md), MIT. The original software is MIT licensed. OpenAI Codex agents prepared and tested the code, analysis and figures. The archives omit the raw scans, photographs, masks, model and full predictions.
