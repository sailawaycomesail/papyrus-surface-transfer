# Reproduce the four-view ink comparison

[Study and losses](W029.md) · [Local TIFF example](SWEEP.md) · [Optional Villa integration](VILLA_XY.md) · [Protocol](results/w029/protocol.json)

## What was held back

The 9 µm model’s [training dataset description](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md) lists PHerc1667 w029 among cases monitored during training. It also describes other training data on this scroll. This is a comparison of **inference choices** on an upstream validation area. It cannot establish generalization of the model to a new specimen.

We explored schedules and blending on earlier PHerc0500P2, PHerc0009B and PHerc0841 data. For w029 we used public headers, validation and supervision to choose all 42 complete fields. The [first local commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/06d4988bd482722e6b87dd48eb88d94d0fdc9d0f) recorded sampling, transforms, scoring, ranking and the primary comparison before fetching the selected CT windows. The [second](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/632200574e20a1b4cf362d6e0123c49c684f6db1) recorded hashes for the CT, per-view probabilities and all nine maps before accessing the ink class shard. The [shortlist comparison](results/w029/review.json) and local extremes came later. All commits were shared together, without external time certification.

## Start with separate environments

Run from the project root on Linux. Use an empty work directory. Keep the checkpoint and caches outside the repository. The detector checks its model file and layout before reading numerical arrays. It does not unpickle weights.

```sh
R="$(mktemp -d)"
echo "$R"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv venv --python 3.14 "$R/project"
uv pip install --python "$R/project/bin/python" -r requirements.txt
. "$R/project/bin/activate"
python3.12 -m venv "$R/cpu"
CPU="$R/cpu/bin/python"
"$CPU" -m pip install numpy==2.5.5
"$CPU" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$R/step-075000.pth"
curl --fail --location --output "$INK_REFERENCE_CHECKPOINT" \
  https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $INK_REFERENCE_CHECKPOINT" | sha256sum --check
```

If the [pinned model](CROSS_MODEL.md) is already available, point `INK_REFERENCE_CHECKPOINT` there and skip its download. No checkpoint is in this repository.

## Assemble the support and CT without reading marks

```sh
python w029_support.py --cache "$R/labels" --fetch
python w029_ct.py --cache "$R/ct" --fetch --out "$R/ct.npz"
python sweep_kit.py --ct "$R/ct.npz" --verify
```

The [mask census](results/w029/support.json) pins the two payloads, their headers and the class headers. The [CT receipt](results/w029/ct.json) pins the matching non-t2 level-2 surface volume header and all 42 uncompressed 109 × 128 × 128 tiles. Independent downloads produced byte-identical pooled stacks. No extra displacement is applied to the republished annotations. The original offset is provenance.

We used PHerc1667, segment `20251212185248-w029_20251212185248662_flatboi`, volume `20251217075048`. The released level-2 canvas is 9,500 by 7,830. Of 4,514 full cells on a 128-pixel grid, 42 intersect validation and supervision. Neither incomplete edge strip contains a joint center. Each of the 380,810 positions in the intersection has signal in the selected pages. Support selects evaluation positions. It does not blank out the surrounding CT.

Each XY pixel spans a nominal 9.596 µm. Original layers are 2.399 µm apart. Pool zero-based layers 13 through 96 in consecutive groups of four by the mean, round ties to even, store uint8 and use pooled pages 2 through 18. Normalize jointly using the [existing reference](ink_reference.py). Neighboring windows overlap by 64. Start at the original canvas origin and use only windows whose entire area is in the 42 selected fields.

## Predict and check placement

```sh
"$CPU" sweep_predict.py --ct "$R/ct.npz" --out "$R/predictions" --workers 2
python w029_check.py "$R/predictions"
```

The [view table](sweep_views.py) indexes 0°, 180°, 90° and 270° counterclockwise, then the same four rotations after reversing columns. Turn each output back and undo the flip before averaging sigmoid probabilities. Within each window, each chosen orientation contributes equally. Across windows the weights are the outer product of two nonperiodic Hann windows, peak-normalized and floored at 0.001. Renormalize by the available weight. A location with four overlapping windows can still get most of its weight from just one.

The study reuses the same 1,040 forward evaluations for all subsets. Running one four-view method alone costs 520 evaluations. The standalone tool computes only the requested views. The [ledger](results/w029/scores.json) fixes each window’s origin and hashes. A second CPU run with two workers reproduced both output archives from the first three-worker run byte for byte. Exact hashes are for the stated CPU path. Device, versions and batching can change low-order bits.

An independent [float64 checker](w029_check.py) places predictions by coordinate intersections and checks counts even off support. Maximum difference from the study was below 2.14 × 10⁻⁷. Averaging Weave and Reverse **maps** must recover Full within float tolerance. That identity does not apply to AP.

## Evaluate marks and recreate the figures

The PNGs require DejaVu Sans, Sans Bold and Serif. We used Ubuntu `fonts-dejavu-core` 2.37-8build1. The [font loader](bridge_figure.py#L28-L59) checks their exact hashes. The numerical checks and HTML inspector do not require those fonts.

```sh
python w029_eval.py --predictions "$R/predictions" --labels "$R/labels" --fetch
python w029_review.py --predictions "$R/predictions" --labels "$R/labels"
python w029_figure.py --ct "$R/ct.npz" --predictions "$R/predictions" \
  --labels "$R/labels" --verify
python sweep_view.py --ct "$R/ct.npz" --predictions "$R/predictions" \
  --labels "$R/labels" --verify
```

The [annotation receipt](results/w029/marks.json) records 86,674 values of 255 and 294,136 zeros on support. We count any nonzero value as marked. [Rank checks](results/w029/metrics.json) group tied predictions together for average precision and use half credit for AUROC ties. Two independent implementations agreed on all 486 defined values. The other 378 are null because at least one class is absent. The two annotation areas use four-neighbor connectivity. The 127-pixel exclusion is a square around each supervised position outside validation. No 128-square input covering a retained center can include such a position.

We measured the absolute score difference across lines at 0, 32, 64 and 96 modulo 128 on both axes and compared with parallel lines 16 pixels to each side. Each comparison requires all six positions on shared support. The table records sums, counts and their ratio. This tests abrupt jumps at fixed phases. Smooth artifacts or biological structure can also affect the ratio. The comparisons have spatial correlation throughout. We do not treat pixels as independent trials.

## Optional device check

With a CUDA-enabled PyTorch environment in `GPU`, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch. The [CUDA receipt](results/w029/cuda.json) is specific to one RTX 3060 Ti with PyTorch 2.6.0+cu124 and NumPy 2.5.5. Using batches of four, the largest absolute difference from CPU across all 130 windows and eight views was 3.82 × 10⁻⁶ or less. Every final map differed by less than 2.33 × 10⁻⁶. The CPU results remain the reference.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$GPU" sweep_parity.py --ct "$R/ct.npz" --predictions "$R/predictions" \
  --device cuda --batch-size 4
```

On the [384 × 384 TIFF example](SWEEP.md), the nine CPU center crops matched the study exactly. The nine CUDA center crops differed by at most 1.08 × 10⁻⁶. For Weave, Diagonal and Full, the 128-square region matched the same crop from scoring the whole TIFF exactly within each tested backend. On one single-thread i7-11700K CPU run, the center took 8.04 s for Weave, 8.19 s for Diagonal and 16.65 s for Full. The full image took 22.71, 22.75 and 47.72 s. These are individual inference-and-blending measurements excluding file reads, model setup and writing. Use the local `sweep.json` to check your workload. The crop preserves relevant parent windows but still reads the input stack into memory.

## Optional retrospective replay

Reuse the current `R`, `CPU` and `INK_REFERENCE_CHECKPOINT` variables. In the [previous input preparation](P2_METHODS.md), skip the new temporary directory and environment setup. Set the three cache paths below. Run the geometry, CT and prediction steps through `p2_cpu.py`, then `p2_eval.py` with `--fetch` to get the mark shard. The support-only reader does not fetch it. In that guide’s optional retrospective section, run `eight_grid.py`, `eight_study.py` and the four `nine_labels.py`, `nine_classes.py`, `eight_labels.py` and `eight_classes.py` fetch commands. The PHerc0009B CT fields are already in the tree.

```sh
export SCROLL_CACHE="$R/ct-cache"
export P2_GRID_CACHE="$R/geometry" P2_LABEL_CACHE="$R/p2-labels"
```

After those inputs are ready, run the following from the release root.

```sh
"$CPU" sweep_previous.py predict --p2-ct "$R/study" --eight-ct "$R/eight-study" \
  --out "$R/previous"
python sweep_previous.py evaluate --inputs "$R/previous" --p2-cache "$P2_LABEL_CACHE" \
  --nine-cache "$R/nine-labels" --eight-cache "$R/eight-labels"
python sweep_scrolls.py --inputs "$R/previous" --nine-cache "$R/nine-labels" \
  --eight-cache "$R/eight-labels" --output "$R/scrolls.png"
```

The 3,858 earlier windows used CUDA float32 logits at batch size four, then CPU sigmoid and blending. To use that path, replace `"$CPU"` in the prediction command with `"$GPU"`, set the cuBLAS environment above, and add `--device cuda --batch-size 4`. Use a separate output directory per device and batch configuration. Resume a stopped run with the same settings. The evaluator allows absolute AP and AUROC differences below 10⁻⁵ for [the prior results](results/w029/previous.json). Figures can differ at pixel boundaries across devices.

Independent checks matched all 63 reconstructed maps from the stored logits. Single and paired maps differed from their earlier CPU counterparts by less than 2.81 × 10⁻⁶ and 1.58 × 10⁻⁶ respectively. Fresh CPU checks of the first complete window of each input covered 56 views. Their maximum probability difference was below 2.33 × 10⁻⁶. These are exploratory data that informed the choice of schedules. The PHerc0500P2 scans share one annotation source. PHerc0009B and PHerc0841 use the previously published common masks on the guarded transfer.

## Credit and scope

All PHerc1667 CT, validation, supervision and annotation inputs here come from the Vesuvius Challenge [open-data collection](https://scrollprize.org/data). The 20260918 masks are already on the published canvas. The measurements, rendered examples and pooled CT are derived work. Credit Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales, *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, and the Vesuvius Challenge annotation contributors. Keep [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) attribution, change notes and provenance with derivatives. The [earlier credits](DATA.md), [model and Villa references](CROSS_MODEL.md) and [MIT software license](LICENSE) apply separately. OpenAI Codex agents implemented and conducted this study.
