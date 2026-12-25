# Reproduce the continuous maps

[Open the maps](CONTINUOUS.md) · [Check location selection](CONTINUOUS_HISTORY.md) · [Compare Villa inference](CONTINUOUS_REFERENCE.md) · [Check earlier tile edges](CONTINUOUS_EDGES.md)

The v2.3 and v2.4 score maps exposed abrupt changes at 128-pixel boundaries. We fixed the [protocol](results/continuous/protocol.json), [implementation hashes](results/continuous/freeze.json), CT history and [five fields](results/continuous/plan.json) in a [local commit](https://github.com/sailawaycomesail/papyrus-surface-transfer/commit/f45f9dc48611abd5e57432335346422b9015b65c) before reading the new field CT or calculating its predictions. The commit was published together with the results. The later eight-symmetry run is exploratory.

## Start offline

From the release root with the [core dependencies](USAGE.md#install), run the commands below. No checkpoint or annotations are required. The last command repeats the entire geometry search and takes longer than the others.

```sh
python continuous_check.py
python continuous_view.py --verify
python continuous_figure.py --verify
python continuous_audit.py
python continuous_plan.py --verify
```

The [checker](continuous_check.py) verifies field digests, converts the float maps back to their TIFF intensities and recomputes every primary and secondary comparison. Figure replay uses DejaVu Sans. The [reports](results/continuous/reports.json) include raw jumps and denominators for each line, array hashes and CT footprints. The [index](results/continuous/index.json) gives global origins and archive names. Read an archive with NumPy using `allow_pickle=False`.

* Each field’s `.npz` contains CT plane 10 as uint8, the Boolean support mask, isolated and blended float32 scores and the weighted population standard deviation of the contributing scores.
* Its `-controls.npz` contains uniform weights’ output and the isolated, blended and uniform maps after shifting both grid axes by 32 pixels. The blur control is recomputed from the isolated output. Each 2D array is indexed by local row and column.
* The four `-forward.npz` and `-d4.npz` archives contain only detector scores for the 40 previously monitored tiles. Each has four arrays named `isolated`, `uniform`, `blur`, and `blended` in [w016](results/cross/origins.json) or [46527](results/replica/origins.json) order. See [array digests](results/continuous/scores.json). Missing predictions are NaN. No original label masks or model weights are redistributed.

## Run the detector

Set up the [pinned checkpoint](CROSS_MODEL.md#local-reproduction) outside this repository and pass its absolute path through `INK_REFERENCE_CHECKPOINT`. The core programs launch the CPU interpreter for inference only. We used Linux x86-64, CPython 3.14 for CT and measurements, and CPython 3.12 for CPU PyTorch. To create the optional environment and inspect a partial field on PHerc0814, run the following with new destination paths.

```sh
uv venv --python 3.12 .ink-env
uv pip install --python .ink-env/bin/python numpy==2.5.5
uv pip install --python .ink-env/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SCROLL_CACHE="$HOME/.cache/continuous-ct"
cpu="$PWD/.ink-env/bin/python"
"$cpu" -m unittest -v test_continuous_parity
python continuous.py 46527 1920 640 ../edge-map --context \
    --checkpoint "$INK_REFERENCE_CHECKPOINT" --python "$cpu"
```

On this 128 × 128 patch, 9,845 centers were supported and 6,539 were masked. The 12 full windows include an irregular end step. The mask agreed with the [previous example](REPLICA.md#open-a-patch). All interior CT values agreed. The outermost rows and columns contained 924 changed samples across 21 planes because normal estimation now reads neighbors outside the patch. A cached CPU run here took about 7.5 seconds. The slowest process peaked at about 477 MiB of resident memory as reported by GNU time for the command. This is a single example on a shared machine, with no guarantee for other hardware or field sizes.

`--context` keeps the padded 21-plane input, its support and the exact window origins. Its first pixel is at the first two coordinates of `input.context_rc` in `map.json`. The final two numbers are the context height and width. Predicted TIFFs use the requested rectangle. `--workers` selects one to four CT readers. The live path needs network access for uncached byte ranges. Even a subcrop can need additional chunks because sampling batches have different bounding boxes. Use `--published` for guaranteed offline cropping of released fields.

## Repeat the five fields and three monitored regions

The smooth transferred surface and anchor coordinates stay fixed throughout. Sample in global blocks with neighboring geometry for tangents. Read 21 planes at a pitch of 9.596 µm along the normal. The 9.362 µm volume is sampled by trilinear interpolation. With zero-based indexing, plane 10 is offset by 0.5 × 2.399 µm from the surface center. XYZ refers to the center itself. The hybrid uses planes 2 through 18 inclusive. The [reference notes](CONTINUOUS_REFERENCE.md) specify normalization, window placement, sigmoid and Hann weighting.

```sh
base=../replay-forward
python continuous_study.py "$base" --workers 2 \
    --checkpoint "$INK_REFERENCE_CHECKPOINT" --python "$cpu"
python continuous_check.py --base "$base"
```

The two grid phases require 205 and 268 windows over the five study fields. At each phase we reuse the same per-window scores for the old layout, equal-weight overlap and Hann overlap. The old layout takes just one prediction per center. Uniform and Hann use a 64-pixel stride. The blur control uses a Gaussian with standard deviation 3 pixels on the isolated scores, normalized by the same blur of their finite mask. No thresholds were tuned. The three controls prevent attributing all improvement to simply smoothing the output.

A second CPU replay with one CT reader reproduced all 78 files byte for byte, including the optional label summary below. Exact score hashes may vary with numerical libraries or hardware. A separate [reference check](results/continuous/villa.json) used the pinned Villa scheduling, clipping, weighting, accumulation and byte conversion functions on the stored per-window probabilities. All 3,735,552 score comparisons across six layouts matched. All 622,592 default output bytes matched. This checks processing after sigmoid. It excludes CT preparation and the network. To replay in the [pinned Villa installation](CONTINUOUS_REFERENCE.md#offline-numerical-check), run `python continuous_villa.py ../replay-forward`. The original check isolated the reviewed functions from the same hash-verified source file.

## Change the window origin

The first four numerical columns give the mean absolute score difference after a 32-pixel shift in both axes on the same CT. The last column compares mean absolute eight-pixel changes for Hann versus isolated scores at least 16 pixels inside the original tiles.

| Field | Isolated | Uniform | Blur | Hann | Interior variation retained |
|---|---:|---:|---:|---:|---:|
| w016 reserved 1 | 0.0959 | 0.0506 | 0.0914 | 0.0412 | 101.3% |
| w016 reserved 2 | 0.0597 | 0.0401 | 0.0568 | 0.0344 | 102.8% |
| w016 fresh 1 | 0.1095 | 0.0763 | 0.1059 | 0.0904 | 92.9% |
| w016 fresh 2 | 0.1554 | 0.1075 | 0.1463 | 0.1038 | 86.4% |
| 46527 reserved 1 | 0.0952 | 0.0463 | 0.0929 | 0.0461 | 110.8% |

Hann reduced the mean phase difference in every field relative to isolated scoring. Uniform did better on the first small w016 field. The standard deviation of the entire image fell in all five fields with Hann, so some large-scale variation was lost. The intermediate grid lines introduced by a 64-pixel stride had jump ratios of 0.93, 1.00 and 1.15 with Hann in the three larger regions, versus 16.81, 13.65 and 11.85 with uniform weights. The small fields have no eligible intermediate line. Their only interior crossing is on the original grid. All these measurements describe stability and contrast. They cannot distinguish preserved ink from preserved texture.

## Recompute the annotated results

Read the [w016](W016_LABELS.md) and [46527](REPLICA_LABELS.md) annotation guides first. Obtain the original annotations separately. With the project environment active, use new private destinations. Only the first two commands contact the source. The last command uses released scores for both inference rules.

```sh
left="$HOME/.cache/continuous-w016"
right="$HOME/.cache/continuous-46527"
python cross_labels.py "$left" --fetch --write "$left/local-labels.npz"
python replica_labels.py "$right" --fetch --classes --write "$right/local-labels.npz"
export W016_LABELS="$left/local-labels.npz"
export REPLICA_LABELS="$right/local-labels.npz"
python continuous_check.py --labels "$W016_LABELS" "$REPLICA_LABELS"
```

All 339,197 supervised centers had scores. AP is pooled within each row using the [existing tie-aware scorer](ink_metrics.py). Border means within eight pixels of any side of a 128 × 128 tile. The unit of reporting is the scroll and region. Pixels within a tile share information. We make no independence or significance claim.

| Region | Ink / supervised | Isolated AP | Uniform AP | Blur AP | Hann AP |
|---|---:|---:|---:|---:|---:|
| w016 all | 41,253 / 178,146 | 0.6225 | 0.6627 | 0.6339 | 0.6750 |
| w016 border | 8,987 / 41,483 | 0.6506 | 0.7531 | 0.6864 | 0.7471 |
| w016 interior | 32,266 / 136,663 | 0.6195 | 0.6341 | 0.6251 | 0.6528 |
| 46527 all | 60,127 / 161,051 | 0.7413 | 0.8094 | 0.7434 | 0.8193 |
| 46527 border | 11,856 / 36,259 | 0.6053 | 0.7415 | 0.6169 | 0.7866 |
| 46527 interior | 48,271 / 124,792 | 0.7718 | 0.8261 | 0.7737 | 0.8280 |

[Every forward result](results/continuous/known.json) includes pooled ROC area and the mean ROC area over two-class tiles. On w016, pooled ROC area rose from 0.7888 to 0.8165 with Hann, below the 0.8237 from uniform averaging. Mean within-tile ROC area fell from 0.7861 to 0.7777 over 12 mixed tiles. On 46527 it rose from 0.7173 to 0.8482 over 11 mixed tiles. Uniform averaging reached 0.8541.

## Exploratory eight-symmetry run

The older detector reports used eight spatial symmetries. After inspecting the unaugmented results, we replayed only the monitored regions with that logit average before sigmoid. This also differs from Villa’s optional four-mirror setting. We changed no masks or input arrays. A single live export supports the same rule with `--d4`.

| Region | Isolated AP | Uniform AP | Blur AP | Hann AP |
|---|---:|---:|---:|---:|
| w016 all | 0.7173 | 0.7496 | 0.7243 | 0.7851 |
| w016 border | 0.7093 | 0.8000 | 0.7440 | 0.8138 |
| w016 interior | 0.7211 | 0.7353 | 0.7225 | 0.7780 |
| 46527 all | 0.7769 | 0.8114 | 0.7811 | 0.8231 |
| 46527 border | 0.6781 | 0.7858 | 0.7053 | 0.8108 |
| 46527 interior | 0.7994 | 0.8211 | 0.7996 | 0.8287 |

[All exploratory outcomes](results/continuous/symmetry.json) include the slight decrease in w016 mean within-tile ROC area, 0.8468 to 0.8434. [The older isolated scores differ slightly](CONTINUOUS_EDGES.md) because each old CT patch was rendered separately. Compare the columns within each run.

To regenerate these scores with no new CT reads, reuse the previously generated `base`, `cpu` and label variables in Bash. Each output directory must be new. The first line also creates the optional forward summary.

```sh
python continuous_study.py "$base" --labels "$W016_LABELS" "$REPLICA_LABELS"
export D4_RUN=../replay-symmetry
for id in w016-left w016-right 46527-known
do
    out="$D4_RUN/$id"
    mkdir -p "$out"
    cp "$base/$id"/{inputs.json,stack.npy,top.npy,support.npy,xyz.npy,origins.npy} "$out/"
    "$cpu" continuous_symmetry.py "$out" "$INK_REFERENCE_CHECKPOINT"
    python continuous_study.py "$D4_RUN" --step combine --id "$id"
done
python continuous_check.py --base "$base" --symmetry "$D4_RUN" \
    --labels "$W016_LABELS" "$REPLICA_LABELS"
```

See the [data credits and terms](DATA.md). Keep upstream annotations and model files separate from releases.
