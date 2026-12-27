# Recover one missing PHerc0343P block

If your local copy of the historical masked scan `20250521134555` lacks level-zero block `26/17/26`, you can recover its exact bytes from a different public object. The original is the simplest source when available. This fallback works for **seven known keys** and checks each complete block against a [previously published native SHA-256](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.37.0/results/local/train_bytes.json). All seven originals were available for this experiment. We have no evidence that the service lost them.

Use Python 3.10 or later from the directory containing `range_recovery.py` and `results/range/recovery.json`. Only `--fetch` enables HTTPS GETs.

```sh
python3 range_recovery.py --list
python3 range_recovery.py --cache ranges --key 26/17/26 --fetch --out recovered
```

With an empty cache this downloads **8 MiB** into `ranges`. Expect one 2,097,152-byte object under the new directory `recovered` at

```text
PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/26/17/26
```

Its SHA-256 is `521265fafcaf3498010487934614bd88903cbbf038923b1a05e1024a42e9fdcc`. This is a partial mirror without metadata. The command leaves existing files alone. Omit `--out` to verify only. Omit `--fetch` for offline use. An unrecognized block, failed comparison, changed manifest, damaged range or wrong output digest stops recovery. For example, the neighbor `26/16/26` is refused even with the same range in the cache.

![The first 2 MiB produce a scrambled slice. Correct row offsets reproduce 26/17/26 exactly. The neighbor differs at 1,568 orange pixels on slice 14 and fails the whole-block check.](results/range/comparison.png)

## Read a point on the original surface

Try [mesh 20250905172054](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.37.0/results/local/source/PHerc0343P/20250905172054) at row 132, column 99. After the one-block example above, the first command needs only Python. It checks all 2 MiB before interpolating the eight neighbors of the original surface point. The second uses the [Villa CPU reader](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.38.0/READER_INSTALL.md) and NumPy to compare a deliberately empty local store and a restored one.

```sh
python3 range_points.py --cache ranges
python range_points.py --cache ranges --villa
```

Expect **94.1656** on the original intensity scale. Villa returned zero without the block and the original value with it. The example uses temporary copies with the [original grid settings](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.37.0/results/local/scans.json). It reads only the recorded neighborhoods.

After the full range download below, run `python range_points.py --cache ranges --all --villa` to test seven vertices on five meshes. Each point belongs to a different verified block. The [recorded vertices](results/range/vertices.json) identify the zero-based row in the [earlier training set](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.37.0/results/local/training.json), the mesh row and column, and the original XYZ values. We use the surface vertex itself, which can differ from the center of its training cube.

For each vertex, Villa reproduced the original zero-offset render and a 17 × 17 × 17 neighborhood of trilinear samples. All **34,391 values** matched the reference float32 bytes on the tested CPU build. They are spatially correlated. A different build may round differently. Omit `--villa` to run only the exact point and byte checks.

**A point match can hide a damaged block.** Of 20 failed whole-block comparisons, 12 still matched the exact intensity at their surface point. The tool refuses every one. These experiments used previously sampled locations and deliberate local omissions. They measure CT intensity, with no claim about ink or previously unread text.

## Why the offset matters

[Villa issue #1965](https://github.com/ScrollPrize/villa/issues/1965) and the [earlier inventory](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.37.0/LOCAL_METHOD.md) describe oversized objects. The [array header](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray) specifies uncompressed 128³ unsigned bytes in C order. We tested whether objects with 256³ or 512³ bytes contain duplicates at a different grid spacing. Never truncate them or replace a block at the oversized object's own address.

For a zero-based Z/Y/X chunk index `q` and trial edge `128m`, try the object at `floor(q / m)`. Read 128 planes starting at plane `128 × (qz mod m)`. In each plane copy 128 rows of 128 bytes at offsets `128 × (qy mod m)` and `128 × (qx mod m)`. The example uses the first half of `0/13/8/13`, rows 128–255 and columns 0–127.

## Replay all comparisons

```sh
python3 -m unittest test_range_recovery
python3 range_recovery.py --cache ranges --all --fetch
python3 range_recovery.py --cache ranges --all --json
```

The [pinned report](results/range/recovery.json) covers 12 ranges from 11 objects, 168 MiB total. We used earlier training keys, excluding parents overlapping prior test keys and two pilot addresses. We selected ranges containing the most eligible keys, breaking ties by ascending SHA-256 of the ASCII slab index `z/y/x` in native Z and parent Y/X units. This exploratory sample cannot estimate a scan-wide recovery rate.

| Trial edge | Ranges | Exact | Rejected |
| --- | ---: | ---: | ---: |
| 256 | 9 | 7 | 12 |
| 512 | 3 | 2 | 8 |

Two successes repeat across sizes, leaving **7 of 23 distinct keys**. Neither the first 2 MiB nor the adjacent X slot with wraparound matched any reference. All 19,056,608 differing positions had zero on exactly one side. Never infer missing data from zeros alone.

With the earlier local training cache above `PHerc0343P`, recompute voxel counts and render the comparison offline. Only the last command needs Pillow (tested with 13.0.0).

```sh
python3 range_recovery.py --cache ranges --all --reference ct-train
python3 range_recovery.py --cache ranges --reference ct-train --plate comparison.png
```

Scan and derivatives © Vesuvius Challenge and contributors, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The figure crops, enlarges and compares native slices with differences highlighted. [Data credits](DATA.md) · [MIT code](LICENSE). Prepared and tested with OpenAI Codex.
