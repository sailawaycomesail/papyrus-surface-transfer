# A paired test for ink models on PHerc0139

For a separate experiment with a public detector on a high-resolution trace, see [the w016 transfer](CROSS.md). Its public validation mask was monitored in training. The study below instead holds out entire segments when fitting its own models.

**Does moving a traced surface help an ink model?** The transfer recovered more similar CT texture on all 59 new patches. The detector still struggled. Mean average precision rose from 0.390 to 0.399, while mean ROC area fell from 0.504 to 0.428. Three of five segments lost average precision. These measurements give no reliable evidence of better ink detection.

Researchers can test another detector on **exactly the same annotated locations under five sets of sampling conditions**. The five downloads below include the CT stacks, supervision and labels. The [score maps](results/ink_transfer/scores/), [ten sets of model weights](results/ink_transfer/weights/) and [evaluation code](INK_METRICS.md) are also available. No scan service or GPU is needed to use these files.

[Download the offline comparison · 5.9 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/views/index.html) · [All scores and controls](results/ink_transfer/summary.json) · [Fixed protocol](results/ink_transfer/protocol.json) · [Reproduce the split](INK_SELECTION.md)

Save the HTML as a file and open it locally. Choose a segment, tile and input, then select the same pixel across the three panels. Each CT preview is the rounded mean of planes 9–11, counting from zero. Colors encode the sigmoid of the uncalibrated score with one scale across all methods. Rankings use the full logits.

![Average precision and ROC area across five held-out segments, with the first patch per segment, its source annotation and the five score maps](results/ink_transfer/views/summary.png)

## Download a test segment

Each link gives a compressed NumPy archive. A segment is one traced surface here. Hold out **the entire segment** and use one fixed detector for all five views. Every row of the table comes from the same scroll. The two smallest segments contribute only five tiles between them.

| Download | Wrap | Tiles | Supervised pixels | Marked ink | AP unchanged | AP smooth | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| [20250831000000 · 33.0 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/test/20250831000000.npz) | w040 | 24 | 346,539 | 150,129 | 0.458 | 0.430 | −0.028 |
| [20260108000000 · 4.2 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/test/20260108000000.npz) | w041 | 3 | 32,492 | 22,874 | 0.716 | 0.595 | −0.121 |
| [20260115000000 · 24.1 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/test/20260115000000.npz) | w044 | 17 | 232,865 | 97,000 | 0.414 | 0.536 | +0.122 |
| [20260302000000 · 3.0 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/test/20260302000000.npz) | w039 | 2 | 21,741 | 2,569 | 0.106 | 0.064 | −0.042 |
| [20260317000000 · 18.6 MiB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.2.0/results/ink_transfer/test/20260317000000.npz) | w035 | 13 | 192,044 | 48,060 | 0.258 | 0.368 | +0.110 |

For the first tile, the following example retrieves the corresponding source and transferred stacks, the supervision mask and the supervised class values.

```python
import numpy as np

with np.load("results/ink_transfer/test/20250831000000.npz", allow_pickle=False) as f:
    origin = f["origin_rc"][0]          # [640, 7392] on the historical UV canvas
    source = f["native"][0]            # 21 × 128 × 128, depth first
    transferred = f["smooth"][0]
    y = f["truth"][0]                  # int8, −1 ignored, 0 background, 1 marked ink
    valid = y >= 0
    print(valid.sum(), y[valid].sum())  # 9891 supervised, 1902 positive
```

The five stack keys are `native`, `identity`, `axial`, `affine` and `smooth`. Each is a uint8 array with axes tile, depth, row and column. The two origin columns are zero-based row and column in the original [historical label canvas](LABELS.md). The corresponding score archive has the same keys for float32 logits, the same `truth` and `origin_rc`, and five `display_*` previews. Across all files 320,632 pixels were marked ink, 505,049 supervised background and 140,975 ignored. The existing [40 development tiles](INK.md) are separate.

## What changed when only the CT input changed?

We trained a small convolutional network on archived source layers from the other four segments in each fold. We applied the same weights to all five views of the held-out segment. Source uses the earlier volume. Unchanged samples the December volume with the old coordinates. The other methods transform those coordinates before sampling December CT.

| Input | CT correlation with source | Score correlation with source | Mean AP | Mean ROC area | Within-tile ROC area |
|---|---:|---:|---:|---:|---:|
| Source | 1.000 | 1.000 | 0.401 | 0.421 | 0.480 |
| Unchanged | 0.348 | 0.413 | 0.390 | 0.504 | 0.525 |
| Axial | 0.888 | 0.786 | 0.400 | 0.432 | 0.481 |
| Affine | 0.825 | 0.735 | 0.400 | 0.449 | 0.501 |
| Smooth | 0.919 | 0.770 | 0.399 | 0.428 | 0.480 |

CT correlation uses all voxels in each paired 21-plane stack. Score correlation uses supervised pixels within each tile. Both columns report medians across the 59 tiles. The smooth map led on texture agreement. The axial map most closely preserved the model's output by this measure. Both can preserve errors.

Average precision (AP) and area under the ROC curve (AUROC) pool all supervised pixels of one held-out segment before averaging the five segment scores equally. A constant prediction gives mean AP 0.384 and AUROC 0.5. Single-class tiles remain in those analyses. Within-tile AUROC uses the 53 two-class tiles, averaging first within segment. It asks whether the network ranks positives above negatives in the same neighborhood.

### Why the small AP gain is inconclusive

- The prespecified primary difference was **+0.0082 AP** for smooth versus unchanged. Omitting one segment at a time without retraining changes the estimate to between −0.020 and +0.040. The difference was −0.0011 against axial and −0.0016 against affine.
- On the three segments with at least eight test tiles, the prespecified sensitivity analysis gave +0.068 AP and +0.066 AUROC against unchanged. The other two segments carry 40% of the primary weight and both deteriorated. In particular, w039 has just 2,569 positives and the network ranked badly even on the source CT. We kept all five folds.
- As a localization check we circularly shifted each score map 64 pixels along each axis while keeping the labels fixed. Smooth AP fell to 0.362 but within-tile AUROC barely moved, from 0.480 to 0.472. Such a shift preserves the full tile score distribution, though the subset inside supervision can change. This provides little evidence for consistent local discrimination.
- The earlier [native-only ridge models](LABELS.md), trained on fewer examples, scored 0.380 AP on unchanged and 0.398 on smooth. Their corresponding AUROCs were 0.495 and 0.493. Neither model provides a dependable ink reader here.

## Independence and provenance

The [official 9 µm model](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) lists these five PHerc0139 segments among its training data. In an [overlap audit](results/ink_transfer/native-overlap.json), all 655,360 earlier development pixels matched the [documented training corpus](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) exactly for both ink and supervision. That identifies shared labels. It cannot tell us which examples each checkpoint sampled. We trained from random weights to keep each test segment out of its corresponding fit.

We chose [59 test patches](results/ink_transfer/test.json) using historical geometry, the availability of supervision and prior spatial exclusions. No ink class, prediction or local CT intensity entered that selection. Source annotations had been published and previously processed for counts and packaging. The new measurements use different locations. Labels may reflect iterative model assistance as described in the [project label guide](https://scrollprize.org/data/datasets/ink-labels-README.md). They are a reference for agreement on one scroll, with no independent reading or infrared confirmation.

- The [selection replay](INK_SELECTION.md) finds 2,370 eligible 128 × 128 candidates on a 16-pixel lattice. The frozen set reaches the maximum of 59 disjoint sites. The solver's secondary preference for supervision fell six supervised pixels short of the attainable maximum. We retained the original cases.
- The test set uses 1,137 distinct 64³ chunk positions across both scans, with no intersection with known earlier native CT requests. The exclusions include the 1,124 PHerc0139 sites from the [2,873-site study across five scrolls](PROSPECTIVE.md) and the original ink regions. The sparse-cache audit is necessarily limited to recorded local history.
- Inclusive XYZ boxes with a 12-voxel sampling margin have at least 12 empty integer planes on a separating axis between test patches and between any test and training patch. Every evaluation patch also avoids the original 40 pilot boxes. The [161 training patches](results/ink_transfer/train.json) include those 40, plus 121 more. No evaluation patch enters any fit. Each fit also excludes every training patch on the held-out segment.
- The [local freeze commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/b7a3357a679c3d03c8728c977f9716e76d3e823e) fixed the plans, training data hashes, [methods](results/ink_transfer/freeze.json) and endpoints before sampling the new CT windows. It was published with the results. There was no independent preregistration.

## Sampling and model

We used volume `20250728140407` as source and `20261223220525` as destination. The [same renderer](ink_patches.py) generated all five test stacks. At pixel centers `(row + 0.5, column + 0.5) / 20`, it samples depths 4 through 24 of the 28-layer convention along the row-tangent cross column-tangent normal, offset by −13.5 voxels. It uses trilinear interpolation followed by rounding. As a post-measurement check, we assembled the same 59 source patches from 198 archived surface chunks. [Correlation with those independent renders](results/ink_transfer/source-check.json) ranged from 0.9886 to 0.9996, median 0.9980. Reversing depth gave median −0.0427. This supports the sampling convention only.

The [network](ink_model.py) is a 2-D encoder and decoder with 17 ordered depth planes as channels. Training used 128 × 128 source patches, random in-plane symmetries, depth jitter within the 21 layers, intensity changes and masked binary cross-entropy with soft targets of 0.1 and 0.9. Every fold uses the final update at step 900, two initializations (43 and 137) and batches of eight. Testing averages logits over both models and eight symmetries on the central 17 planes. The only network input is CT. No label mask, position or segment ID is an input. These are experimental baseline weights.

## Reproduce or compare a new detector

From the project root in the [core environment](USAGE.md#install), these commands work offline. The first two check the case allocation and recompute metrics, including the ridge and shifted-map controls. The third verifies the browser, chart and gallery report with the pinned libraries and DejaVu Sans. See the [scoring guide](INK_METRICS.md) for adding new predictions.

```sh
python ink_select.py
python ink_benchmark.py
python ink_gallery.py results/ink_transfer/scores results/ink_transfer/views --verify
python -m unittest test_ink_select test_ink_metrics test_ink_transfer test_ink_gallery
```

To reproduce the CNN scores, use a second Python 3.12 environment with NumPy 2.5.5 and PyTorch 2.6.0. The core research tools do not require PyTorch. CPU inference uses only the supplied arrays and [hash-checked weights](results/ink_transfer/models.json). Use a new directory for the replay.

```sh
uv venv --python 3.12 .ink-env
uv pip install --python .ink-env/bin/python numpy==2.5.5
uv pip install --python .ink-env/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
INK_TRANSFER_CACHE="$PWD/results/ink_transfer" .ink-env/bin/python ink_model.py score my-replay
python ink_benchmark.py --compare my-replay
```

The reference run used PyTorch 2.6.0+cu124 with CUDA during training and CPU for inference. CPU replay on the same system reproduced all logits exactly. Other CPU implementations can differ slightly. The comparison allows 0.0001 absolute logit error. Retraining on different hardware or libraries can give different fits.

For a full rebuild in a separate checkout, leave `INK_TRANSFER_CACHE` unset or point it to empty scratch space. Use the core environment for public data preparation. The raw CT, historical layers and training source cache used about 450 MiB in addition to the label and grid cache. Retain the [source pins](results/ink/inputs.json) and use a new output directory for weights.

```sh
python ink_split.py
python ink_select.py --rebuild
python ink_patches.py train
python ink_patches.py test
python ink_source_check.py
python ink_overlap.py --fetch
.ink-env/bin/python ink_model.py train my-weights
.ink-env/bin/python ink_model.py score my-scores --weights my-weights
python ink_gallery.py my-scores my-views
```

Training defaults to CPU. A matching CUDA build supports `--device cuda`. The optional overlap audit compares 80 public label chunks against the earlier package. The [training](results/ink_transfer/training.json) and [test](results/ink_transfer/testing.json) hashes cover downloaded inputs or decoded arrays as indicated.

CT, annotations and geometry come from the [Vesuvius Challenge contributors](DATA.md). Preserve their attribution and the [CC BY-NC 4.0 data terms](https://creativecommons.org/licenses/by-nc/4.0/) with the supplied research data, score maps and derived weights. Original software and text are [MIT](LICENSE). OpenAI Codex agents conducted the research, implementation and automated checks. There has been no independent human validation.
