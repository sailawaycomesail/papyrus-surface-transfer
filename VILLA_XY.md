# Try the four-view comparison in Villa

[Download the patch](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.14.0/results/w029/villa-xy.patch) · [Inspect the changes](results/w029/villa-xy.patch) · [View the study](W029.md) · [Use the standalone TIFF tool](SWEEP.md)

This optional patch adds one flag, `--tta-xy`, to the [Villa flat surface-volume command](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py). It uses Villa’s existing model, patch loader, mask handling, overlap weights and TIFF writer. It is a local patch for one Villa revision. There is no upstream endorsement or merge.

| Flag | Evaluations per window | What changes |
|---|---:|---|
| Neither | 1 | Original default |
| `--tta-mirror` | 4 for the 17 × 128 × 128 input | Original optional axial reflections |
| `--tta-xy weave` | 4 | Rotate the mirror group on alternate windows |
| `--tta-xy diagonal` | 4 | Identity, half-turn and both diagonal reflections |
| `--tta-xy full` | 8 | Both groups of four square symmetries |

The three new options keep the depth order fixed. Each restores predictions to their original XY positions before averaging probabilities. The two flags are mutually exclusive. The optional `--tta-batch-size` limits the number of views per model call. Start at one to keep memory down.

## Apply to a separate worktree

Use a checkout that already contains the [tested commit](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). Start these commands at the root of this research release. Set `VILLA` to the absolute location of your existing Villa checkout. The temporary worktree keeps any local changes there untouched.

```sh
PATCH="$PWD/results/w029/villa-xy.patch"
PIN=54e1f07ad8097953035351f4b1db834ee1d59c99
TEST="$(mktemp -d)/villa"
git -C "$VILLA" worktree add --detach "$TEST" "$PIN"
echo "f1e88c5e01587b6cab4d05394587d4fde1836f867f7c9744caf0db24de68ef54  $PATCH" | sha256sum --check
git -C "$TEST" apply --check "$PATCH"
git -C "$TEST" apply "$PATCH"
git -C "$TEST" diff --check
git -C "$TEST" diff --stat
```

Only `vesuvius/src/vesuvius/ink_detection/inference/infer.py` changes. To undo it, first inspect the diff, then use `git -C "$TEST" apply --reverse --check "$PATCH"` followed by `git -C "$TEST" apply --reverse "$PATCH"`. We checked forward application, exact restoration and a second application on the pinned source.

## Check the numerical path without a Villa installation

Use the [CPU environment and replay inputs](W029_METHODS.md) from this project. The first command needs no checkpoint or research data. The second compares a real 128 × 128 crop inside the 384-square publication example to the five corresponding maps from the 42-field study.

```sh
"$CPU" villa_sweep_check.py --villa "$TEST" --synthetic
"$CPU" villa_sweep_check.py --villa "$TEST" --ct "$R/ct.npz" \
  --maps "$R/predictions/maps.npz" --checkpoint "$INK_REFERENCE_CHECKPOINT"
```

The [checker](villa_sweep_check.py) verifies the SHA-256 of three source files, then executes only the selected definitions from those checked bytes. It exercises the patched argument parser, flat inference driver, reader, batching, augmentation, overlapping windows, ROI clipping and conversion to bytes. It supplies a NumPy volume, our normalization routine, the pinned data-only CPU model and an in-memory output sink. **We did not run the full installed Villa application, its native Zarr reader, the stock checkpoint loader or TIFF compression.**

On the real crop all **81,920 output bytes** agreed with the converted score maps. Maximum absolute probability error was **1.79 × 10⁻⁷**. The synthetic case used 20 irregularly ending windows, one blank window and uneven batches. Four of 280,800 byte comparisons differed by one at rounding boundaries. All were on the two original paths. See the [complete check](results/w029/villa-check.json).

## Use an existing flat inference setup

In an environment that already runs Villa flat inference, point the same command at the patched source and add one flag. For example, with a compatible input Zarr and trusted flat checkpoint, the following compares two schedules on the same rectangle. Use fresh output paths outside the worktree. Villa can replace an existing TIFF. The Zarr should have the depth and physical spacing expected by your checkpoint. Use actual model-ready input, not the unpooled 109-plane source from the replay.

```sh
export PYTHONPATH="$TEST/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
python -m vesuvius.ink_detection.inference.infer --help
python -m vesuvius.ink_detection.inference.infer "$ZARR" "$CHECKPOINT" mirror.tif \
  --tta-mirror --tta-batch-size 1 --roi 128 256 128 256
python -m vesuvius.ink_detection.inference.infer "$ZARR" "$CHECKPOINT" weave.tif \
  --tta-xy weave --tta-batch-size 1 --roi 128 256 128 256
```

Villa’s ROI arguments are row start, row stop, column start and column stop. The [standalone tool](SWEEP.md) takes top, left, height and width. Verify `--help` lists `--tta-xy`, particularly if another copy of Villa is installed. For a real comparison keep the normalization, model, input direction, stride, precision, mask and crop fixed. The upstream [checkpoint loader](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/models/checkpoint.py#L30-L40) expects a trusted source.

The checkerboard uses the ceiling of the original start divided by the stride along each axis. That recovers the window number even for a short final step. Dropping an empty window or clipping to an ROI does not renumber later windows. A location near a gap can still see fewer orientations. On PHerc0009B, the original mirrors beat each new option in pooled AP. Compare the maps on a small representative area before extending the run.

The patch includes the [Villa MIT notice](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/LICENSE). [Data credits and terms](DATA.md) apply separately. OpenAI Codex agents implemented and tested these local changes.
