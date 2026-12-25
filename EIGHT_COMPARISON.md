# Four scrolls, one change in window spacing

[View the full figure](results/eight/comparison.png) · [Inspect the crop and score receipt](results/eight/comparison.json)

Each row holds the CT rendering and detector fixed. The center column blends overlapping 128 × 128 predictions at 64-pixel steps using Hann weights. At right, teal shows where this raises the score and rust shows where it lowers it. White means no change. Scores use the same linear 0–1 scale throughout. The signed display saturates at ±0.25. Gray shows missing model support. The 3,165 gray pixels in the PHerc0814 crop have no score in either view. No annotation mask is applied to the pictures.

**This is a later illustration.** The comparison script considers every square of four adjacent, present 128 × 128 parent fields within each segment. Its selector receives only locations and eligibility flags. It takes the square with the most eligible centers per scroll, resolving ties by segment ID, row, then column. The corners below are zero-based row and column on the study raster. Every crop retains its full rectangular footprint.

| Scroll | Area and top left | Tied maxima / candidates | Full eligible pixels | Isolated AP | Overlap AP |
| --- | --- | ---: | ---: | ---: | ---: |
| PHerc0139 | w016 · 4992, 1792 | 1 / 10 | 178,146 | 0.6225 | 0.6750 |
| PHerc0814 | 46527 · 1792, 384 | 1 / 9 | 161,051 | 0.7413 | 0.8193 |
| PHerc0009B | 20250919125754 · 5248, 3072 | 2 / 48 | 785,607 | 0.6950 | 0.7934 |
| PHerc0841 | 20260220213127 · 640, 3328 | 43 / 222 | 3,655,473 | 0.5079 | 0.5721 |

AP is average precision over each full eligible population. The script independently ranks unrounded predictions, combines tied thresholds and checks all eight AP values within 1e-12 plus exact support and positive counts. It never computes a crop AP or combines scrolls.

* **Monitored.** [PHerc0139 and PHerc0814](CONTINUOUS.md) use the original forward scores and all 23 and 17 validation fields. The detector authors monitored these areas during development.
* **Exploratory.** [PHerc0009B](NINE.md) uses Guard scores on the common valid population across methods. Overlap was examined after the original experiment.
* **Protocol fixed first.** [PHerc0841](EIGHT_METRICS.md) uses the prespecified Guard comparison, combining all three segments within this scroll. Fixing the comparison before opening classes does not establish independence from model development.

The [seven-region atlas](results/eight/atlas.png) separately shows PHerc0841 marks from the [open-data annotation pyramids](EIGHT_LABELS.md). The [w016](W016_LABELS.md) and [46527](REPLICA_LABELS.md) aligned validation files come from a different distribution. Keep those local. This figure contains model outputs and aggregate checks only. A score change alone cannot identify physical ink.

## Offline replay

Run in the project environment with Pillow and DejaVu Sans. Use the local caches created by the four studies. The following portable layout uses one path for each input.

```sh
base=../comparison-data
python eight_comparison.py --w016 "$base/cross/local-labels.npz" \
  --replica "$base/replica/local-labels.npz" \
  --nine-cache "$base/nine" --eight-cache "$base/eight" --verify
```

Replace `--verify` with `--out ../comparison-rebuild` to write a new directory. Verification compares both files byte for byte. Font and Pillow versions can affect PNG bytes. The JSON records source hashes and the SHA-256 of each pair of unscaled score crops in isolated, overlap order.

Only if the four caches are missing, prepare them separately using the pinned readers and the applicable source terms. The following commands can download label data. No CT or model replay is needed.

```sh
base=../comparison-data
mkdir -p "$base/cross" "$base/replica" "$base/nine" "$base/eight"
python cross_labels.py "$base/cross" --fetch --write "$base/cross/local-labels.npz"
python replica_labels.py "$base/replica" --fetch --origins
python replica_labels.py "$base/replica" --fetch --write "$base/replica/support.npz"
python replica_labels.py "$base/replica" --fetch --classes --write "$base/replica/local-labels.npz"
python nine_labels.py --cache "$base/nine" --fetch
python nine_classes.py --cache "$base/nine" --fetch
python eight_labels.py --cache "$base/eight" --fetch
python eight_classes.py --cache "$base/eight" --fetch
```

See [data credits and reuse terms](DATA.md) for Vesuvius Challenge derivatives.
