# PHerc0009B annotation support

The [published validation mask](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918/validation.zarr/zarr.json) marks **786,840 pixels** on the 6,340 × 5,130 level-2 canvas. All are also marked in the [supervision mask](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918/supervision.zarr/zarr.json). Mask membership describes where to evaluate. It gives no indication of ink class or what data a model has seen.

## Reproduce the census

Use the project Python environment and a cache outside the checkout. The first command retrieves missing public objects. All other commands run offline.

```sh
python nine_labels.py --cache ../nine-support --fetch
python nine_labels.py --cache ../nine-support
NINE_LABEL_CACHE=../nine-support python -m unittest test_nine_labels
```

By default the command recomputes and compares the entire [report](results/nine/support.json). Use `--output NEW.json` to write a new file instead. The [SHA-256 list](results/nine/label_sources.json) pins 12 JSON headers and six mask shards. The four [inklabels headers](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250919125754-auto_grown_20250919055754487_inp_hr/ink-labels/2.401um-volume-20250820154339/20260918/inklabels.zarr/zarr.json) check canvas compatibility. The allowlist excludes all ink class shards. A changed cached object fails the check even with `--fetch`.

```python
from nine_labels import masks
validation, supervision = masks("../nine-support")
```

These are Boolean arrays in zero-based row, column order. Each true entry corresponds to a stored mask value of 255. The reader checks for values outside {0, 255}, verifies the Zarr v3 sharding index CRC32C, checks byte extents and frame sizes, decodes Blosc-compressed 512-square chunks, and treats absent chunks as zero. It clips padding at the canvas boundary.

## Coverage and sampling phase

| Level | Shape in rows × columns | Pitch (µm) | Validation | Supervision | Both |
|---|---:|---:|---:|---:|---:|
| 0 | 25,360 × 20,520 | 2.401 | 12,588,598 | 44,309,156 | 12,588,598 |
| 1 | 12,680 × 10,260 | 4.802 | 3,147,112 | 11,077,184 | 3,147,112 |
| 2 | 6,340 × 5,130 | 9.604 | 786,840 | 2,769,311 | 786,840 |

For **each support mask**, level 2 equals level 0 sampled at `[::4, ::4]` and level 1 sampled at `[::2, ::2]`, over the full canvas. The report tabulates mismatches for every phase, including zero-filled regions. Only phase (0, 0) gives zero mismatches for each comparison. This checks the published masks. Ink classes, CT averaging and geometric ray centers each require separate justification. The three group headers record the same canvas offset of (−38.351, −44.944) in YX order. The reader uses the republished raster as supplied and applies no further displacement.

At level 2 the smallest inclusive validation rectangle spans rows 4,603–5,867 and columns 2,171–4,108. Of 1,960 complete, disjoint 128 × 128 fields starting at multiples of 128 in both axes, 78 contain validation pixels and 24 are entirely within validation. Supervision covers at least one pixel in 207 fields and fills 141. Neither mask marks any pixel in the incomplete bottom or right strip. The report lists each validation field's origin and counts before geometry checks or any model-specific filtering. The fields are parts of one annotated segment and may be spatially correlated.

The original masks and metadata come from the Vesuvius Challenge. See [DATA.md](DATA.md) for contributors, CC BY-NC 4.0 terms and research credits. This census derives counts and sampling checks without redistributing the raster values.
