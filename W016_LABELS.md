# PHerc. 0139 w016 validation labels

Rebuild the published w016 online-validation mask and an additional distance-filtered subset on the same 23 fixed tiles. This step reads only annotation arrays. It does no imaging, prediction or scoring.

## Source and coordinates

Credit the **Vesuvius Challenge ink annotation contributors and the ScrollPrize 9 µm alignment team**. The [dataset description](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) describes the annotation transfer and case-specific alignment review using [Villa](https://github.com/ScrollPrize/villa). Follow the [project citation guidance](https://scrollprize.org/data#how-to-cite) for the underlying research and cite the dataset as well.

The [aligned case pherc0139-w016](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0139-w016) corresponds to public surface **20250108000004-w029_2025010827** and scan **20260102150214**. The annotation and surface names have different w-numbers. The annotation metadata describes level-2 XY and means of four source planes over the half-open interval [13, 97), giving a nominal 9.596 µm spacing in each dimension. This describes the published alignment only. The script never requests those source planes.

The three Zarr v2 annotation arrays are 21 × 7,020 × 7,220 in Z, row, column order. Each binary annotation is confined to zero-based plane 10. The script checks that all other annotation planes are empty. It uses the arrays exactly as published, with no resampling, filling or coordinate shifts.

- [origins.json](results/cross/origins.json) lists zero-based upper-left **[row, column]** pixels, equivalently **[v, u]**, sorted by row then column. Each pair starts a 128 × 128 window on the annotation grid, with the exclusive stop 128 pixels farther on each axis. The file contains no class information.
- Divide each coordinate by 128 using integer division to get the corresponding Zarr XY chunk indices in row-column order. Every tile intersects the validation mask. All tiles with any validation pixels are included once, regardless of class. The inclusive bounds of the validation pixels are rows 4,944–5,424 and columns 1,803–3,954.
- The optional local NPZ contains `origin_rc` (23 × 2, little-endian int32), `truth` and `strict_truth` (both 23 × 128 × 128, int8). Each truth array uses −1 for ignored pixels, 0 for annotated background and 1 for marked ink. An unannotated pixel can never become a negative example.

## Mask definitions and checks

`truth` takes the binary `inklabels` value wherever `validation_mask` is set. The published `supervision_mask` is disjoint from validation and has 500,381 training pixels, including 116,584 marked ink. The three arrays contain 157,837 marked ink pixels in total, all covered by training or validation.

`strict_truth` additionally excludes each validation pixel for which **any** training supervision lies within 127 pixels along both axes, including diagonal neighbours. Every retained pixel is at least 128 pixels from training supervision in the Chebyshev metric. This is a derived sensitivity check. A 128 × 128 axis-aligned crop of this grid cannot include both a retained pixel and any pixel of the published training mask. The code uses the whole training mask, including neighbouring tiles outside the validation roster. This is a pixel-wise exclusion, so a partially retained tile still has its full 128 × 128 context.

| Mask | Labelled pixels | Marked ink | Background | Nonempty tiles | Both classes |
|---|---:|---:|---:|---:|---:|
| Published validation | 178,146 | 41,253 | 136,893 | 23 | 12 |
| Minimum distance 128 | 56,085 | 15,300 | 40,785 | 12 | 6 |

The same ordered stack contains all 23 tiles for both masks. Eleven distance-filtered tiles are entirely ignored. The smaller subset is nested in validation. These observations share one surface and may have correlated texture, overlapping context or other sources of dependence. The authors identify w016 as an online-validation case for their [released models](https://huggingface.co/scrollprize/ink_9um). Neither mask is evidence of a previously unseen scroll or an independent blind test. The distance check applies only to the supplied supervision mask at this scale. It does not audit all training inputs, augmented crops, pretraining or checkpoint selection.

## Reproduce locally

Run from this directory using Python 3.10 or newer with NumPy, SciPy, numcodecs and requests. The offline build was checked with Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, numcodecs 0.18.0 and requests 2.34.2. Choose private paths outside the repository. The first command is optional if an existing compatible cache is available.

```sh
cache="$HOME/.cache/pherc0139-w016"
python cross_labels.py "$cache" --fetch --write "$cache/local-labels.npz"
python cross_labels.py "$cache" --origins | cmp results/cross/origins.json -
python cross_labels.py "$cache" --verify "$cache/local-labels.npz" | cmp results/cross/counts.json -
W016_CACHE="$cache" python -m unittest -v test_cross_labels
```

Only `--fetch` uses the network, reading the three annotation arrays directly from the publisher. It requires a new cache directory. `--write` creates a new local NPZ and refuses to overwrite an existing file. If a download is interrupted, use a new directory for a retry. With an existing cache, omit `--fetch` and use `--write` once if needed. `--origins` reads only the local validation mask. The API `cross_labels.plan(cache)` returns that same roster, while `arrays, report = cross_labels.build(cache)` reconstructs both masks offline. Load local NPZs with `allow_pickle=False`.

[w016_sources.json](w016_sources.json) pins the metadata, index and compressed content for all three annotation arrays as observed on 2026-12-25. Each full index covers 55 × 57 logical chunks, including all-zero chunks. The 9,405 logical chunks share 104 distinct stored objects. For each layer, the index digest covers a mapping of chunk key to [compressed bytes, Xet ID]. The object digest covers a mapping of Xet ID to the SHA-256 of the original compressed bytes. Both mappings use compact JSON, sorted keys and no trailing newline. The origin list includes one final newline. [w016_counts.json](results/cross/counts.json) records the source manifest digest and SHA-256 of the individual C-order uncompressed output arrays. The NPZ wrapper is excluded from these hashes.

A changed source causes a verification failure. Inspect the change before attempting a new analysis. The offline tests independently decode a continuous subcanvas and use a summed-area table to check every distance exclusion. A mock publisher replays paginated responses from the pinned cache and checks corruption handling. Without `W016_CACHE`, only the synthetic checks run. The network downloader was tested by replay, with no fresh download required.

## Data use

The [official tutorial](https://scrollprize.org/tutorial5) describes obtaining the annotations directly. The Hugging Face bucket README reviewed on 2026-12-25 listed no explicit licence for these aligned masks. The MIT tag on the model card covers a separate artifact. The [open data portal](https://scrollprize.org/data#licenses) describes a default noncommercial attribution licence for its data, while a [related ink-label guide](https://scrollprize.org/data/datasets/ink-labels-README.md) points to [terms requiring written approval for redistribution](https://dl.ash2txt.org/LICENSE.txt). The latter guide concerns a different collection. The applicability of those terms to this specific aligned bucket is unclear.

The reproducibility files include code, identifiers, tile origins, hashes and aggregate counts. Keep raw metadata, caches, derived pixel masks, local NPZs and label overlays private pending confirmation of the applicable terms. Obtain the source annotations directly and follow the publisher's current terms for the intended use.
