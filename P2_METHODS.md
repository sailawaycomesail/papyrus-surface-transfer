# Reproduce the PHerc0500P2 comparison

[Protocol](results/p2/protocol.json) · [Field plan](results/p2/plan.json) · [CT replay](P2_CHECK.md) · [Rankings](results/p2/metrics.json) · [Try your own stack](PAIR.md)

The primary question is whether averaging the detector’s two orientations changes average precision on the **9.362 µm scan**. The other acquisition and sampling comparisons use a separate common set of centers. All three scans show the same fragment. The marks were transferred from an unknown source scan. Agreement with them cannot establish a new reading or an independent human validation.

## Set up a fresh replay

Run from the root of the full v2.13.0 checkout on Linux. Keep the same shell throughout. The reference environments used CPython 3.14.4 for the study and 3.12.15 for CPU inference. The commands below create a new working directory beside the checkout. Keep its path for later use.

```sh
R=$(mktemp -d "$PWD/../p2-replay.XXXXXXXX")
echo "$R"
export SCROLL_CACHE="$R/ct-cache"
export P2_GRID_CACHE="$R/geometry" P2_LABEL_CACHE="$R/labels"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv venv --python 3.14 "$R/project"
uv pip install --python "$R/project/bin/python" -r requirements.txt
. "$R/project/bin/activate"
```

Use fresh output paths for each run. After setup and the separate model download, only commands with `--fetch` can retrieve missing study inputs. Omit that flag to require cached files. Stop at a failed check. The [study freeze](results/p2/freeze.json) and [prediction hashes](results/p2/predictions.json) check local files. They supply no external timestamp.

## Verify geometry and select fields without mark values

```sh
python p2_grid.py --cache "$P2_GRID_CACHE" --fetch --verify
python p2_labels.py --cache "$P2_LABEL_CACHE" --fetch --verify
python p2_plan.py --grid-cache "$P2_GRID_CACHE" --label-cache "$P2_LABEL_CACHE"
python p2_check.py --geometry-only
```

The [two transferred grids](P2_GRID.md) keep the original 6,190 × 3,470 fine surface canvas. The [mask audit](P2_LABELS.md) reads validation, supervision and headers. Their intersection selects 2,830,770 centers across 248 complete 128 × 128 fields. The four planned examples maximize shared geometric coverage within each connected region, breaking ties by row then column. This rule precedes CT scoring and class access.

## Check depth and rebuild the CT

```sh
python p2_pilot.py --grid-cache "$P2_GRID_CACHE" --fetch --workers 3
python p2_study.py "$R/study" --grid-cache "$P2_GRID_CACHE" --fetch --workers 3
python p2_check.py --fields "$R/study/fields" --cache "$SCROLL_CACHE" \
  --study "$R/study/study.json" --verify
```

The [three pilots](results/p2/pilot.json) are outside the evaluation fields. Each central fine-scan correlation must exceed 0.90 and every forward correlation must exceed its reversed-depth control. The study requests 248 fine tiles and 11,808 distinct mid and coarse chunks, in addition to pilot inputs. The uncompressed CT and validity arrays alone take 341 MiB. Allow several GB for downloads, environments and outputs.

| View | Input at the same surface address |
|---|---|
| `fine` | Published 2.215 µm surface volume at XY level 2. Average pages 17–100 in consecutive groups of four. |
| `mid` | 4.317 µm CT. Average the eight trilinear samples at ±¼ bin in row, column and depth. |
| `coarse` | 9.362 µm CT. One trilinear sample at the bin center. |
| `point` | Center-only control on the same 4.317 µm acquisition as `mid`. |

Each numbered field stores `ct[view, page, row, column]` and `valid[view, row, column]` in this order. Page `j` has nominal depth `(j − 10) × 8.86 µm` along the row tangent crossed with the column tangent. A usable center needs signal on at least one of pages 2–18. Transferred rays also require geometric support and an orientation check on all four adjacent cells. The [four-field audit](P2_CHECK.md) independently rebuilds the planned examples from cached inputs.

## Predict before opening the marks

The CPU environment needs NumPy 2.5.5 and PyTorch 2.6.0+cpu. Obtain the [pinned ScrollPrize checkpoint](CROSS_MODEL.md) separately. If you have it, set `INK_REFERENCE_CHECKPOINT` to its absolute path and skip the download.

```sh
python3.12 -m venv "$R/cpu"
CPU="$R/cpu/bin/python"
"$CPU" -m pip install numpy==2.5.5
"$CPU" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$R/step-075000.pth"
curl --fail --location --output "$INK_REFERENCE_CHECKPOINT" \
  https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $INK_REFERENCE_CHECKPOINT" | sha256sum --check
"$CPU" p2_cpu.py "$R/study" "$R/scores" --workers 2
```

The detector uses the middle 17 of 21 pages. The 842 windows start on the 64-pixel lattice and fit wholly inside the union of the retained fields. Each populated input gets two passes. `base` blends sigmoid responses with normalized Hann weights floored at 0.001. `turn` rotates the image axes by 180°, restores each prediction to its original coordinates and blends the same way. `paired` averages both maps. `isolated` uses the original pass on each unshifted parent field. The [score receipt](results/p2/scores.json) checks exact numeric hashes. CPU and library differences can affect float32 outputs.

## Score and check the release

```sh
python p2_eval.py --scores "$R/scores" --ct "$R/study" \
  --label-cache "$P2_LABEL_CACHE" --out "$R/evaluation" --fetch
python p2_rank.py --scores "$R/scores" --label-cache "$P2_LABEL_CACHE" --verify
python p2_maps.py --scores "$R/scores" --label-cache "$P2_LABEL_CACHE"
python p2_view.py --extremes --ct "$R/study" --scores "$R/scores" \
  --label-cache "$P2_LABEL_CACHE"
python p2_view.py --verify
python p2_figure.py --verify
python p2_regions.py --verify
```

The evaluator checks the predictions before fetching the level-2 marks. A positive value counts as marked only within validation and supervision. The primary comparison uses coarse-valid centers. The four secondary panels require validity in all four views. Empty or single-class sets have undefined AP and AUROC. The [rank audit](results/p2/rank.json) reuses the checked arrays, rebuilds region and window membership, and uses ascending class-specific ranks with ties. It checks pooled, per-field, per-region and leave-one-region-out results, including the direction of each change.

The map command verifies four TIFF archives. Add `--output "$R/maps"` to export separate copies. Keep the masks and use the original float32 predictions for scoring. The basic viewer and two figure checks can run independently on the bundled examples and summaries, which contain mark information. PNG verification requires matching Pillow and [pinned DejaVu fonts](bridge_figure.py).

The optional `--out-cases NEW_DIRECTORY` on the extremes command exports E and F. The selector takes the largest and smallest signed differences in coarse AP among fields with both classes, breaking ties by first appearance in the row-major plan. The six-field viewer packs these two post hoc examples alongside A–D. The complete-region graphic uses the common masks and the exported TIFF bytes for color. Its AP values use the original floating-point results.

## Extra orientations on the coarse scan

This follow-up was added after seeing the primary result. Keep the primary mask and the 842 windows. The two extra conditions use all four in-plane rotations or all four with and without a left-right reflection. Each transform is undone before averaging. For four and eight passes, average sigmoid responses per window in float32 before blending. The two-pass protocol blends each map before taking the mean. These linear operations agree in exact arithmetic. This differs from the eight-way **logit** mean in `ink_reference.score(d4=True)`. It is a comparison of inference budgets within this study.

```sh
"$CPU" p2_budget.py predict --ct "$R/study" --out "$R/budget.npz" --workers 2
python p2_budget.py evaluate --inputs "$R/budget.npz" --scores "$R/scores" \
  --label-cache "$P2_LABEL_CACHE"
```

The comparison rebuilds both original orientations and requires identical baseline, half-turn, validity and context count arrays. It checks the pooled and regional results against [the saved follow-up](results/p2/budget.json). The pass counts exclude I/O and other fixed costs. No wall-clock speed ratio is implied.

## Optional retrospective comparison

[PHerc0009B](NINE_METHODS.md) includes its CT fields. Rebuild [PHerc0841](EIGHT_METHODS.md) below or reuse an existing study folder containing `fields/`. The prediction step uses the guarded input on each prior scroll. The evaluator checks its original scores against the earlier releases and compares on each study’s common support. The [prior results](results/p2/prior.json) remain separate from PHerc0500P2.

```sh
python eight_grid.py --fetch --verify
python eight_study.py "$R/eight-study" --fetch --workers 3
"$CPU" p2_prior.py predict --eight-ct "$R/eight-study" --out "$R/prior" --workers 2
python nine_labels.py --cache "$R/nine-labels" --fetch
python nine_classes.py --cache "$R/nine-labels" --fetch
python eight_labels.py --cache "$R/eight-labels" --fetch
python eight_classes.py --cache "$R/eight-labels" --fetch
python p2_prior.py evaluate --inputs "$R/prior" \
  --nine-cache "$R/nine-labels" --eight-cache "$R/eight-labels"
python p2_scrolls.py --inputs "$R/prior" --nine-cache "$R/nine-labels" \
  --eight-cache "$R/eight-labels" --verify
```

Credit the Vesuvius Challenge data, model and annotation contributors. Keep the [attribution and CC BY-NC 4.0 terms](DATA.md) with redistributed research outputs. OpenAI Codex agents implemented the replay and automated checks.
