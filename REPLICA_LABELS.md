# PHerc. 0814 case 46527

Use the [ScrollPrize aligned 9 µm annotations](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um/labels/aligned-scrollprizeorg-21slices/pherc0814-46527) and credit the Vesuvius Challenge annotation contributors and alignment team. See the [dataset card](https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um) and [citation guidance](https://scrollprize.org/data#how-to-cite). This is a published online-validation case. Keep the cache, derived masks and label overlays private pending confirmation of redistribution rights.

The class-free stage pins the two support arrays and their complete 17 × 27 chunk indices. It reads the centre annotation plane 10 of 21. There are 17 aligned tiles touching the 161,051 validation pixels on the 2,130 × 3,455 canvas, all within its bounds. No validation pixel overlaps the 428,993 supervised training pixels. The distance check retains 77,225 validation pixels in 10 tiles at least 128 pixels from training supervision in the Chebyshev metric. All 17 tiles retain their positions in both stacks. A complete tile in this annotation canvas may still have holes in its surface geometry.

Run with Python, NumPy, SciPy, numcodecs and requests. The default mode and origins check require no ink values. Only `--fetch` accesses the publisher. Paths for arrays must be new and private.

```sh
cache="$HOME/.cache/pherc0814-46527"
python replica_labels.py "$cache" --fetch --origins
python replica_labels.py "$cache" --fetch --write "$cache/support.npz"
REPLICA_SUPPORT_CACHE="$cache" python -m unittest -v test_replica_labels
python replica_labels.py "$cache" --fetch --classes --write "$cache/local-labels.npz"
REPLICA_INK_CACHE="$cache" python -m unittest -v test_replica_labels
```

The separate `--classes` step requires the class pins in `46527_ink.json`. It verifies the support geometry first. `origin_rc` lists the zero-based top-left row and column of each 128 × 128 tile. `support(cache)` returns the origins, Boolean `validation` and `strict` masks, and an aggregate receipt. `build(cache)` returns the origins, int8 `truth` and `strict_truth` and class counts. Values −1, 0 and 1 mean ignored, annotated background and marked ink. The optional tests check the entire support against a dense chessboard distance transform and independently reindex the class plane.

The local roster and protocol were frozen at 15:47:39 UTC on 25 December 2026. Ink retrieval began at 15:47:50 UTC. The full mask has 60,127 marked ink pixels and 100,924 annotated background pixels across 17 tiles, 11 of which contain both classes. The distance-filtered subset has 38,061 marked ink pixels and 39,164 background pixels, with 8 two-class tiles. The original source has 127,043 marked training pixels. The masks are nested and share one surface.

To verify an existing archive offline, run `python replica_labels.py "$cache" --classes --verify "$cache/local-labels.npz"`. Compare the output to `results/replica/counts.json`. The hashes cover the uncompressed arrays in row-major order.
