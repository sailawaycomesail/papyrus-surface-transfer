# Regrade the four Villa TIFFs

[Native study](NATIVE.md) · [Machine-readable results](results/native/metrics.json) · [Original fields](W029.md)

Regrading uses the [standard requirements](requirements.txt), published TIFFs, [earlier byte maps](results/native/prior.npz) and original annotation cache. No CT download, model weights, PyTorch or Villa installation is needed.

## Check the published numbers

Run from the release root. If the [w029 cache](W029_METHODS.md) is complete, skip the line with `--fetch`. It fills missing annotation objects from the official Vesuvius Challenge S3 collection.

```sh
LABELS=../w029-labels
python native_eval.py --labels "$LABELS" --fetch
python native_eval.py --labels "$LABELS"
python -m unittest -v test_native_eval
```

The offline command checks [metrics.json](results/native/metrics.json). Use `--out ../grades.json` to save a new file instead. The evaluator verifies input hashes before decoding the [masks](w029_support.py) and [marks](w029_eval.py). An incorrect cache entry stops the run. Tests use synthetic classes.

## Compare a local Villa replay

Put the four tiled LZW byte TIFFs and matching `.tif.roi.json` files in one directory. Coordinates are zero-based on the original level-2 canvas.

| Files | Global row, column | Height × width | Earlier fields |
|---|---|---|---:|
| [mirror-area1.tif](results/native/mirror-area1.tif), [weave-area1.tif](results/native/weave-area1.tif) | 3072, 6912 | 768 × 384 | 17 |
| [mirror-area2.tif](results/native/mirror-area2.tif), [weave-area2.tif](results/native/weave-area2.tif) | 4352, 4864 | 896 × 512 | 25 |

```sh
python native_eval.py --labels "$LABELS" --maps ../replay --out ../replay-grades.json
python native_eval.py --labels "$LABELS" --maps ../replay
```

The first command saves grades even if pixels differ. In `files` → filename → `vs_published`, counts span the entire rectangle, including pixels outside the 42 graded fields. Positive differences mean the replay is higher. The second command requires identical decoded pixels and grades.

Sidecars can refer to absolute or relative paths ending in `area1.zarr` or `area2.zarr`. The evaluator checks the region against the [parent manifest](results/native/inputs.json), the 128-pixel margin, retained parent lattice, layers 2 through 18, forward direction, stride 64 and Hann blending. It never follows these paths. Metadata alone cannot establish which model ran.

## Read the result

Each difference below is **weave minus mirror**. Weave alternates the mirror group with its quarter-turn on neighboring windows. Both methods use four views per window. Old and new maps are compared at the same 8-bit precision.

| Subset | Eligible | Marked | Earlier AP difference | Native AP difference | Native AUROC difference |
|---|---:|---:|---:|---:|---:|
| All fields | 380,810 | 86,674 | +0.01258 | +0.01256 | +0.00788 |
| Area 1 | 145,834 | 41,649 | +0.00471 | +0.00356 | −0.00236 |
| Area 2 | 234,976 | 45,025 | +0.02938 | +0.03319 | +0.01611 |
| Four windows | 345,590 | 85,736 | +0.00733 | +0.00733 | +0.00399 |
| One to three windows | 35,220 | 938 | −0.09484 | −0.09416 | −0.00147 |

**The loss persisted at the original boundary.** Every eligible position in the new run used four windows. Weave won AP in 7 mixed fields and lost in 14, with no ties. The other 21 fields have null AP and AUROC. A pooled gain need not describe a typical field.

- The two areas and the two coverage groups partition the original validation and supervision intersection in different ways. Every pixel in the 42 fields had valid signal, as checked against the [original digest](results/w029/ct.json).
- `prior_byte` holds the earlier results. `native` grades the TIFFs. `native_minus_prior` gives each method's change. `within` weights mixed fields equally and counts exact ties.
- `byte_comparison` compares TIFFs with earlier maps. Its `all_old_fields` groups also include unannotated positions. `shared_differences` lists changes where four windows contributed originally. Local replays list up to 16, with full counts under `byte_comparison`.

Across the **393,216** earlier four-window positions per method, all mirror bytes matched. Weave agreed at 393,214 positions. At row 4480, column 4963 the earlier 71 became 70. At row 4902, column 4964 the earlier 85 became 86. Both positions were eligible. A larger discrepancy would fail the published shared-context check.

Average precision (AP) weights the precision at the **end of each score tie** by that group's share of positive marks. AUROC gives positive-negative pairs with equal scores half credit. The [regrader](native_eval.py) compares counts in 256 byte bins with both [class-wise ranks](p2_rank.py) and [descending threshold blocks](ink_metrics.py). The maximum absolute difference across 208 numeric checks was below 2.3 × 10⁻¹⁶. Single-class panels contribute a further 168 null checks.

## Rebuild the prior archive

The archive stores 42 integer row-column pairs in `origins` and 42 × 128 × 128 bytes each in `mirror` and `weave`. Final float32 scores are multiplied by 255 in float32, then truncated. The archive contains no labels, weights or CT.

Use a [v2.14.0 CPU prediction directory](W029_METHODS.md) containing `scores.json`, `maps.npz` and `windows.npz`. The first command replays the blends and checks the decoded maps. The second rebuilds the archive without labels.

```sh
python native_eval.py --labels "$LABELS" --predictions ../predictions
python native_eval.py --predictions ../predictions --pack-prior ../repacked.npz
```

The [v2.14.0 prediction receipt](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.14.0/results/w029/scores.json) pins the original arrays. Repacking checks the compressed file hash as well as the source data. A different deflate implementation can encode the same arrays differently. The first command compares the decoded arrays directly.

## Scope and attribution

This is a retrospective comparison on PHerc1667 w029. The model developers monitored this segment and the earlier outcomes were already known. Marks are supplied annotations. Nearby pixels and overlapping windows are correlated. The figures do not establish a new reading or performance on another specimen.

Credit the [Vesuvius Challenge data and annotation contributors](https://scrollprize.org/data#how-to-cite), [ScrollPrize detector authors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) and [Villa contributors](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). Keep [DATA.md](DATA.md) and the change description above with redistributed derived images and scores under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code uses the [MIT license](LICENSE). OpenAI Codex agents carried out the analysis and automated checks. The data providers have not endorsed these findings.
