# Build a training mask around a fixed reserve

[Overview](CLEARANCE.md) · [Real CPU example](DISTANCE_EXAMPLE.md) · [Full supervision map](DISTANCE_MASK.md) · [Historical comparison](GEO_REPLAY.md)

Use this when both masks are registered to the **same** isotropic CT volume. Separate surfaces, different grid origins and different crop extents are allowed. Keep all original data. The tools write into new folders and never edit input masks.

## Choose a rule

Suppose a training patch includes one labeled position and thousands of unlabeled neighbors. Screening just the label can leave a nearby neighbor in the input. The table uses September PHerc1667 level 2 supervision outside validation on w023 as potential training support. The entire w028 validation ∩ supervision is reserved. We chose this pair after a [historical proximity check](GEO_REPLAY.md). The 100 µm distance is illustrative.

| Mode | Eligible w023 centers removed | Training patches | Of those, within 100 µm of a reserve patch |
|---|---:|---:|---:|
| Original | 0 | 1,662 | 69 |
| Centers | 23,563 | 1,661 | 68 |
| Every 128 × 128 shift | 411,162 | 1,537 | 0 |
| Aligned 128 × 128, step 64 | 363,264 | 1,555 | 0 |
| Actual Villa origins | 238,419 | 1,593 | 0 |

Columns three and four always use the **same** Villa discovery rule and 121 fixed reserve patches. Counts refer to unique training origins. Center-only screening removes no positions at 50 µm and 113,850 at 250 µm. In the 100 µm run the closest pair of labeled centers was 56.95 µm apart. The closest pair among *all possible shifted inputs* was 0.35 µm apart. These are interpolated nominal coordinates. Subvoxel separation does not demonstrate subvoxel measurement accuracy.

**Use every shift when the origin is uncertain** and the input stays within a 128-square axis-aligned window containing its supervised label. The aligned rule assumes origins are multiples of 64 from each original canvas zero. The exact-origin specialization is valid only with the discovery settings below. The two grid-specific alternatives followed the initial centers and unrestricted-window experiment. All four results are retained in the [comparison archive](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/w023-mask.zip).

## Run on your own masks

Use either the [CPU kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.17.0/results/clearance/mask-kit.zip) with its included dependencies or the [core environment](requirements.txt). Make two JSON files like this w023 crop descriptor. Paths are relative to the descriptor.

```json
{
  "name": "w023",
  "volume": "PHerc1667/20251217075048",
  "voxel_um": 2.399,
  "stride": 4,
  "canvas": [10465, 25590],
  "origin": [7040, 2688],
  "control_origin": [1381, 511],
  "grid": "w023.tifxyz",
  "mask": "train.tif"
}
```

- Supply **binary support** in each `mask`. Use one upright, single-plane, grayscale TIFF, boolean or uint8 with zero background and 1 or 255 foreground. Supply the positions eligible for training and the reserved positions separately. Do not substitute class values. Include both marked and unmarked supervision. Each input must contain some support.
- `canvas` is the complete mask height and width. `origin` is the upper left of this mask in absolute pooled row and column units. `control_origin` locates the upper left of the supplied control grid in **control indices**. Use `[0, 0]` for an uncropped file. Include enough real controls to cover the window halo on both sides.
- Supply matching single-plane float32 `x.tif`, `y.tif`, `z.tif` and `meta.json` in each grid directory. The two scale components must be equal with an integral reciprocal. Here `"scale": [0.05, 0.05]` means 20 full-resolution surface pixels per control interval. Use a consistent volume identifier, including in grid metadata if present. Verify the scan registration and pooling convention yourself. Metadata equality cannot detect a misregistered grid.
- `voxel_um` is the physical scan pitch. `stride` is the integer number of full-resolution surface pixels per mask pixel. It is unrelated to `--step`, the spacing between candidate patch origins.

```bash
python surface_distance.py train.json reserve.json result --radius-um 100 --window 128 --villa
python surface_distance.py train.json reserve.json fixed --radius-um 100 --window 128 --step 64
```

The default window is one pixel and the default step is one. Square sides can be 1–1024. The step must divide the side. The output is described in [the example](DISTANCE_EXAMPLE.md). `report.json` includes both mask and geometry hashes, excluded counts, the closest in-radius pair if present, and digests of the decoded maps. Hashes use contiguous row-major bytes. `closest_hit` describes **input** positions, which need not have labels when context is enabled. An empty retained mask is a valid result. Do not use it for training.

### How the screen works

For an absolute pooled row `r`, evaluate the grid at `(r + 0.5) × stride / grid_step` and subtract the control origin. Apply the same calculation in columns. Interpolate XYZ bilinearly with four finite, nonnegative controls, then multiply by the scan pitch. No extrapolation. This center convention is a model of the pooling geometry. See the [historical sensitivity check](GEO_REPLAY.md) for other possible phases.

Build a three-dimensional nearest-neighbor tree for the union of all inputs reachable from the reserve. On the training side, process nonempty 512-square blocks with a halo. Mark each input with a neighbor at Euclidean distance **≤ radius**. Exclude each supervised position sharing any allowed window with a marked input. Missing training geometry causes exclusion in the same way. Missing reserve geometry stops the run.

For step one, the union of windows touching a position extends by side minus one along each axis. With step `s`, two pixels share some window if their absolute `s`-cell indices differ by at most `side / s − 1` along both axes. Clip to the original canvas. This includes partial boundary windows and can be conservative. End-aligned windows at arbitrary offsets require the full-shift rule.

## Rebuild from the original TIFXYZ

From the complete release on Linux, use a new work directory. The first preparation downloads six pinned planes, approximately 156 MiB, unless already cached. The September shards ship with the release. The screen itself requires no network.

```bash
LAB="$(mktemp -d)"
uv venv --python 3.14 "$LAB/core"
PY="$LAB/core/bin/python"
uv pip install --python "$PY" -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" clearance_pair.py --cache "$LAB/grids" --fetch --out "$LAB/study"
"$PY" clearance_pair.py --cache "$LAB/grids" --out "$LAB/sample" --sample
"$PY" clearance_pair.py --verify "$LAB/sample" --sample
"$PY" clearance_pair.py --verify "$LAB/study"
"$PY" distance_pack.py --verify
"$PY" distance_figure.py --verify
"$PY" -m unittest test_surface_distance test_distance_release
```

The first two verifications recompute every status pixel against the [crop ledger](results/clearance/sample.json) and [full ledger](results/clearance/study.json). The kit check compares the bundled files and regenerates the Zarr chunks. Exact compressed bytes use the pinned packages and matching compression libraries. The figure needs the [pinned DejaVu fonts](bridge_figure.py). The full checks need several GB of free RAM. Use the smaller CPU kit if resources are tight.

## Check the exact Villa path

Use the [stock Villa environment](NATIVE_SETUP.md) at [54e1f07a](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/data/patch_finding_default.py). Keep `LAB` from above or set it to the same working directory. No network, detector or CT is needed for these commands.

```bash
use_villa "$VILLA"
"$VILLA_PY" distance_villa.py "$LAB/study" --verify --out "$LAB/origin"
"$VILLA_PY" distance_villa.py "$LAB/study" --only-origins --radius-um 100 --out "$LAB/fast"
```

The second command skips the other three filters. Substitute a directory with your own `train.json` and `reserve.json` for that run. The specialized tool rejects incomplete geometry, patches crossing canvas edges and a result with no surviving training origins. Use the general tool if these assumptions do not fit.

1. Write a 21-layer level-zero Zarr for each support, only layer 10 active. Read it with Villa’s `open_volume` and verify the center plane, offset and zero background.
2. Run `find_segment_patches` separately for each side with scale 0, default labeled discovery, size 17 × 128 × 128, overlap setting 0.5 and minimum labeled coverage zero. The image path supplies only shape. A separate all-zero ink fixture satisfies the API. No validation mask is merged into discovery.
3. Each occupied 64-square cell starts a 128-square patch at that cell’s top left. Check the actual list. Compare the union of reserve windows against every training input on the central surface. Mark all origins whose windows contain even one close input. Removing the support in just the originating cell disables that origin. Keep the other cells.
4. Reopen the output and run unmodified discovery again. Require exact equality to the original list minus the flagged origins. The [Villa ledger](results/clearance/villa.json) names all 69 and records hashes of every origin list as row-major little-endian int32 pairs. An independent implementation reproduced those origins and all four full status maps.

For an exact kit rebuild, run the following after both environments are available. Use `PY` from the core environment. Give each run a new destination.

```bash
mkdir "$LAB/statuses"
cp "$LAB/origin/status.tif" "$LAB/statuses/origin.tif"
for mode in center context lattice; do
    case "$mode" in
        center)  set -- 1 1 ;;
        context) set -- 128 1 ;;
        lattice) set -- 128 64 ;;
    esac
    "$PY" surface_distance.py "$LAB/study/train.json" "$LAB/study/reserve.json" "$LAB/$mode" --radius-um 100 --window "$1" --step "$2"
    cp "$LAB/$mode/status.tif" "$LAB/statuses/$mode.tif"
done
"$PY" distance_pack.py --sample "$LAB/sample" --statuses "$LAB/statuses" --out "$LAB/zips"
```

This is a real mask-reader and discovery test with stand-in image and class inputs. It cannot tell us whether the checkpoint used these windows. A different coverage threshold, joint validation discovery, different geometry, jitter, depth, interpolation kernel, augmentation or retraining changes the question. Maintain independent scroll-level holdouts where required. No score improvement or reading follows from this filter.

Vesuvius Challenge data and derivatives are [CC BY-NC 4.0](DATA.md). The [input ledger](results/clearance/audit/sources.json) credits the underlying assets. OpenAI Codex agents implemented and tested the tools. No independent human verification or endorsement. Original code and text use [MIT](LICENSE).
