# Reproduce the two-scroll Villa comparison

[Findings and limits](NATIVE.md) · [Review your own TIFFs](NATIVE_VIEW.md) · [PHerc1667 scoring details](NATIVE_SCORES.md)

There are three independent ways to check this work. Start in the root of the research repository. Use new output paths outside it. The examples use Bash.

## 1. Check the images without Villa

[Unzip the example](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.15.0/results/native/compare.zip) and open `example.html`. In the **parent** coordinate system, row 366 and column 217 should read 93 and 114. The two maps cover the same region. Follow the [viewer guide](NATIVE_VIEW.md) to crop your own maps and export a list of locations to revisit. The [study inspector](results/native/context.html) also shows the original CT and marks for all 42 w029 fields.

## 2. Regrade all ten TIFFs without a model

Only the standard dependencies and the official labels are needed. Use a separate cache per surface. Allow about 1 MiB on disk for the two annotation caches. The figure also needs [DejaVu fonts](bridge_figure.py). The first two scoring commands fetch missing annotation data. Omit `--fetch` on repeat runs.

```bash
CHECK="$(mktemp -d)"
uv venv --python 3.14 "$CHECK/env"
PY="$CHECK/env/bin/python"
uv pip install --python "$PY" -r requirements.txt
"$PY" native_eval.py --labels "$CHECK/w029" --fetch
"$PY" native_transfer_eval.py --labels "$CHECK/nine" --fetch
"$PY" native_figure.py --w029-labels "$CHECK/w029" --nine-labels "$CHECK/nine" --verify
"$PY" native_kit.py --verify
```

Both regraders validate the reference data and compare the recomputed results with the published JSON. Tied scores enter the precision calculation as a group. AUROC gives ties half credit. Three implementations cross-check these statistics, including single-class cases.

- **PHerc1667** — [Full scores](results/native/metrics.json) and [byte audit](NATIVE_SCORES.md). Eligible positions are the intersection of validation, supervision and valid signal. We kept the original 42 fields.
- **PHerc0009B** — [Full scores](results/native/transfer/metrics.json). The [original mask and validity gates](nine_eval.py) retain 785,607 of 786,840 positions. The extra 11 tiles add context only. `areas` and `fields` are in surface order as recorded by [the grid](results/native/transfer/inputs.json) and [original study](results/nine/study.json). `coverage` counts limited positions and `changes` includes ungraded locations in its `all_` rows. Added coverage is checked twice, by enumerating new windows and by counting how many overlap each 64 × 64 quadrant.

The archives `prior.npz` contain the original schedule scores truncated to bytes after multiplication by 255 in float32. For PHerc1667 see [repacking the original scores](NATIVE_SCORES.md#rebuild-the-prior-archive). For PHerc0009B use the [earlier prediction workflow](W029_METHODS.md) with its CUDA option, batch size four and CPU sigmoid and blending. The example expects that prediction directory in `PREVIOUS`.

```bash
"$PY" native_transfer_eval.py --labels "$CHECK/nine" --predictions "$PREVIOUS" \
  --pack-prior "$CHECK/transfer-prior.npz"
```

The last step requires identical prior scores after quantization and an identical compressed archive. Omit `--pack-prior` to check the arrays alone. Across the 1,138,688 PHerc0009B positions per method with unchanged windows, the old and native byte maps differ at 20 mirror and 19 weave positions. Each difference is one level. Small numerical differences can cross a byte boundary. On this surface a change from earlier scores to current scores includes a change of numerical execution path as well as extra CT. Compare schedules *within* a run to avoid that confound.

## 3. Run both real Villa commands on CPU

Complete the [build and offline preflight](NATIVE_SETUP.md). Use the same shell, with `PROJECT`, `LAB`, `VILLA`, `BINDINGS` and `VILLA_PY` set there. This section can run independently of sections 1 and 2. For a saved public model, set `CHECKPOINT` to its local path and omit the download. Keep all model files and logs private.

```bash
cd "$PROJECT"
use_villa "$VILLA"
CHECKPOINT="$LAB/step-075000.pth"
curl --fail --location --output "$CHECKPOINT" \
  https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $CHECKPOINT" | sha256sum --check
"$VILLA_PY" villa_context.py results/native/inputs.json \
  --cache "$LAB/ct" --out "$LAB/rect" --fetch
"$VILLA_PY" villa_transfer.py --out "$LAB/inputs-nine"
```

The first builder fetches the [w029 chunks](results/native/inputs.json) and assembles 94 real CT tiles. Our local cache used about 161 MiB. The second works offline, combining the `guard` channel from 78 released fields with [eleven December CT tiles](results/native/transfer/context.npz). To independently render those eleven from the public volume, run the optional command below. It checks the [decoded chunk ledger](results/native/transfer/context.json) and every rendered byte. Our cache used about 53 MiB.

```bash
SCROLL_CACHE="$LAB/volume" "$VILLA_PY" villa_transfer.py --replay --fetch
```

The [runner](villa_pair.py) checks the source list, patch, checkpoint digest, Zarr metadata and every chunk. It uses two consecutive states of a temporary source copy. The first runs Villa unmodified with `--tta-mirror`. Only then does it apply the [published patch](results/w029/villa-xy.patch) and run `--tta-xy weave`. The source checkout stays untouched.

```bash
shared=(--villa "$VILLA" --bindings "$BINDINGS" --checkpoint "$CHECKPOINT")
for study in w029 nine; do
  src="$LAB/rect"
  if [ "$study" = nine ]; then src="$LAB/inputs-nine"; fi
  run=(--study "$study" --inputs "$src" --out "$LAB/$study-scores")
  "$VILLA_PY" villa_pair.py "${shared[@]}" "${run[@]}" --check
  nice -n 19 "$VILLA_PY" villa_pair.py "${shared[@]}" "${run[@]}"
done
"$VILLA_PY" native_eval.py --labels "$LAB/labels-w029" --fetch --maps "$LAB/w029-scores"
"$VILLA_PY" native_transfer_eval.py --labels "$LAB/labels-nine" --fetch --maps "$LAB/nine-scores"
```

`--check` skips prediction. A normal run creates a fresh output directory with each TIFF, Villa region sidecar, log and digest receipt. Use `--method mirror` or `--method weave` for a single schedule in a new directory. Local sidecars can contain absolute paths. The regraders check frame geometry and decoded scores while allowing path changes. To inspect hardware-dependent differences, add `--out` with a new JSON filename to a regrader. That writes a local measurement without requiring equality to the reference.

### What the replay verifies

- [villa_checkpoint.py](villa_checkpoint.py) uses [the numeric reader](ink_reference.py) to recover 264 learned tensors without unpickling the source checkpoint. It checks 244 additional names for shared tensors in the pinned architecture. The 508 entries load strictly with no missing or unexpected keys. Only a freshly serialized local checkpoint is passed to Villa, with restricted weight loading forced. This covers the documented model alone.
- Region bounds are half-open. The ROI of each w029 parent omits the 128-pixel border while inference keeps the original parent lattice. PHerc0009B uses full rectangles. All parents start on the same 128-pixel lattice. Each input uses layers 2 through 18 of 21, forward direction, 128 × 128 windows, stride 64, Hann weights and batch size one. Both methods write tiled 8-bit LZW TIFFs.
- These are flat local CPU runs. The graphical application, training, remote storage and other model revisions remain outside this test. Validation with the original marks is retrospective.

See [source credits and conditions](DATA.md) and [study scope](NATIVE.md). The derived CT, score data and displays use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original software is [MIT licensed](LICENSE). OpenAI Codex agents carried out the work.
