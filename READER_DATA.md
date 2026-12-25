# Verify the reader fields

From the full release with the [core dependencies](USAGE.md#install), run these checks offline. They need neither weights nor labels.

```sh
python reader_data.py --verify
python -m unittest -v test_reader_data
```

The [index](results/reader/index.json) lists six archives totaling 23,599,696 bytes. Each file is named after its `id` plus `.npz`. Use `numpy.load(path, allow_pickle=False)`. SHA-256 values cover the file and the C-order bytes of each array separately. Each archive contains one unpadded output rectangle. Add its zero-based `origin` to a local row and column to recover the pooled canvas coordinates. See [the data credits](DATA.md) for the Vesuvius Challenge contributors and CC BY-NC 4.0 terms.

| Array | Order and storage | Interpretation |
|---|---|---|
| `stack` | depth, row, column · uint8 | 21 surface-normal CT samples per supported center. Missing rays contain zeros. |
| `xyz` | channel, row, column · little-endian float32 | X, Y, Z coordinates of the surface center in level-0 December scan voxels. |
| `isolated`, `blended` | row, column · little-endian float32 | Unaugmented sigmoid scores from one window or Hann-weighted overlap. |
| `spread` | row, column · little-endian float32 | Weighted population standard deviation across overlapping windows. |
| `support`, `count` | row, column · uint8 | 1 where available, 0 elsewhere. Count gives contributing windows. |

A pooled pixel center at global row and column `p` samples the released control grid at `(p + 0.5) / 5` componentwise. The signed normal follows the row tangent crossed with the column tangent. Increasing depth follows this normal. Plane `k`, indexed from 0 to 20, has offset `(4k + 14.5 − 54) × 2.399` µm. Divide by 9.362 to get December voxels. Thus plane 10 is **+1.1995 µm** from the XYZ center. These are curved surface samples, so their depth axis need not coincide with scan Z. The [detector](CONTINUOUS_REFERENCE.md) uses planes 2 through 18. Its score is uncalibrated and cannot establish the presence of ink.

All 622,592 centers of the [five study regions](results/continuous/plan.json) have four contributing windows. The extra 46527 edge example comes from a previously monitored region. Of its 16,384 centers, 9,556 have four contributions, 289 have six because of the final window placement, and 6,539 lack support. On these six fields every supported center has finite XYZ and scores. Missing float values are NaN. Use `support` to distinguish a missing CT ray from a valid zero.

## Rebuild locally

Follow the [continuous replay](CONTINUOUS_METHODS.md#run-the-detector) to prepare the CPU interpreter, checkpoint and scan cache. The first two commands below regenerate the underlying inputs and need network access for uncached CT. Use new output directories. The third command repacks the saved inputs locally.

```sh
python continuous_study.py ../replay-forward --workers 2 \
    --checkpoint "$INK_REFERENCE_CHECKPOINT" --python "$cpu"
python continuous.py 46527 1920 640 ../edge-map --context \
    --checkpoint "$INK_REFERENCE_CHECKPOINT" --python "$cpu"
python reader_data.py --rebuild ../replay-forward ../edge-map --out ../fields
python reader_data.py --verify --out ../fields
```

Repacking checks each complete source stack and map against the [study reports](results/continuous/reports.json). For the edge, the `source_stack_sha256` is for the original `46527-known` context. The smaller independent edge export has its own `context_rc` (row, column, height, width), `chunks_zyx`, `context_stack_sha256` and `source_export_sha256` (its `map.json`). Both crops must agree on all seven arrays. Inference differences across hardware or libraries can cause this exact check to fail. ZIP timestamps and member order are fixed, though DEFLATE output can depend on the compression library.

Offline verification checks pins for the saved stack crops, reproduces surface coordinates, support, window counts and the edge footprint, and compares plane 10 and scores with prior published fields. The prior monitored release contained only score arrays for the edge tile. Its CT plane and spread are checked against the separately pinned export values. Verification does not resample the CT or rerun inference.
