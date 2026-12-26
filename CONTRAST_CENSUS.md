# Where a fine CT sample cannot change

**Checking only the center misses 41 of 56 fields with a constant neighborhood.** On PHerc0343P segment `20250511003658`, the control at (125, 80) has nearby contrast. Ten neighbors in its editable 5 × 5 field return exactly 31 for **every** point displacement up to four fine voxels. Inspect the whole field before using local CT changes to judge a stroke.

## Try it offline

Run these commands from an [installed checkout](USAGE.md#install). They need no CT cache or network access.

```sh
python contrast_census.py --field 20250511003658 125 80
python contrast_census.py --field 20250904233748 21 70
python contrast_census.py --list
```

Rows and columns are zero-based parent controls. The first command shows this field.

```text
        78   79   80   81   82
 123     +    +    +    +    +
 124     +    +    +    +    +
 125     +    +    +    +   31
 126    31   31   31   31   31
 127    31   31   31   31    +
```

`31` means the sample stays at 31 throughout the motion range. `+` means two integer locations within that range have different CT values. The second example has 25 plus signs. The [December placements](PAIRED_GAP.md) disagree at **both** example fields. Nearby contrast cannot tell you which placement follows the sheet.

## What was measured

We took all 82 fields flagged by the earlier [placement check](results/paired/gap.json) across 59,682 [eligible centers](FIELDMAP_INDEX.md). Each contains at least one of 12 controls whose lower separation bound exceeds 20.93 µm. We measured **unedited fine CT** at all 25 controls of each field. A flat neighborhood has the same value at all 2,197 native voxels of a 13 × 13 × 13 cube.

| Segment | Fields | Flat center | Any flat | All flat | Flat control visits | Distinct flat controls |
|---|---:|---:|---:|---:|---:|---:|
| `20250511003658` | 66 | 15 | 56 | 0 | 308 / 1,650 | 19 / 154 |
| `20250904233748` | 16 | 0 | 0 | 0 | 0 / 400 | 0 / 68 |
| **Total** | **82** | **15** | **56** | **0** | **308 / 2,050** | **19 / 222** |

All 19 flat controls have value 31. Four of the 12 controls that triggered the placement warning are flat. The largest counts are 11 of 25 at (126, 80) and (127, 80) on the first segment. These overlapping fields form two deliberately selected clusters. The counts cannot estimate prevalence elsewhere, even on the same segments.

This was a targeted follow-up. Nine flat controls were known among 92 already covered. We fixed the addresses and request list before completing the other 130 controls, finding ten more flat. Of 30 previously unresolved fields, nine contained a flat control and 21 varied at all 25 controls. All 82 now have complete data. The census covers these fields only. For another planned center see [the on-demand probe](contrast_probe.py).

## Why four voxels?

The [return workflow](FIELDMAP_RETURN.md) limits displacement to four fine voxels (8.86 µm). Let `p` be the unrounded stored control and `v` an integer CT address, both in fine voxels. A trilinear sample gives `v` positive weight only inside the open box within one voxel of `v` on each axis. Some point in the closed four-voxel ball around `p` reaches that open box exactly when

```python
sum(max(abs(v[i] - p[i]) - 1, 0)**2 for i in range(3)) < 16
```

At equality the box just touches the ball and the weight is zero. Since each axis of `p` lies at most half a voxel from its rounded center, all contributing corners fit within five integer steps of that center. Our cubes extend six. The check uses integer arithmetic scaled by 65,536, exact for these coordinates. It independently enumerates the unit cells meeting the ball and compares their corner masks.

At all 19 flat controls every possible contributing value is 31. For all 203 remaining controls the record gives two reachable integer locations differing by at least 11 gray levels. A varying cube alone would be inconclusive. The code retains an undetermined outcome when neither proof holds.

These are bounds on a mathematical point sample in the supplied masked scan. They do not predict how a rendered image, a separately sampled gradient or a whole surface changes. A witness point may violate other mesh constraints. Neither a constant value nor a contrast change identifies tissue or ink.

## Reproduce the numbers

```sh
python contrast_census.py --verify
python contrast_census.py --roster | sha256sum
python -m unittest -v test_contrast_census
```

`--verify` recomputes the placement warnings, checks every control against its original grid and planned field, reproduces the availability masks and compares all measurements. The acquisition roster hashes to `1baaffbe6c6e87479b812c7b07dd6f8329fb95ba9655b82dee04649cf572978e`. Rebuilding it uses only previously covered intensities. Two archived digest strings identify broader earlier inventories. Public source pins independently recover every previously covered block in this selection. A local digest checks consistency and does not establish a timestamp or certify upstream origin.

In Python, `inputs, cubes, results = contrast_census.load()` verifies and returns the three bundled files.

- [inputs.json](results/contrast/inputs.json) lists original XYZ, crop origins, source keys and SHA-256 values. Each field indexes its 25 controls and native cubes in row-major order. Slot 12 is central.
- [cubes.npz](results/contrast/cubes.npz) holds `cubes`, unscaled uint8 in address, Z, Y, X order. Add offsets −6 through +6 to the listed integer ZYX. No data were padded. The scan header specifies fill value 0.
- [results.json](results/contrast/results.json) gives motion witnesses, every field verdict and counts. There are **223 cubes for 222 controls**. On the first segment, control (124, 83) has Z = 12466.5. Ties-to-even rounding gives 12466 globally but 12467 after rounding relative to four field origins and converting back. Both yield the same motion bounds.

To compare against original blocks in an existing [fine reader](fine_reader.py) cache, run `python contrast_census.py --verify --cache DIR`. Store each object at `DIR/<prefix>/<key>` from the input manifest, including `.zarray`. Source URLs are `base + prefix + key`. This check authenticates the header and 114 raw 128³ blocks, reconstructs every byte and fails on missing or changed inputs. No mode downloads data.

A cold check uses 228 MiB plus the 241-byte header. We reused 51 blocks and acquired 63 more (126 MiB). The full planning crops would require 397 distinct blocks (794 MiB). The source hashes record the bytes observed at acquisition.

## Credit and reuse

The [Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied the geometry and [PHerc0343P volume 20260304131111](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray) at 2.215 µm, level zero. See [data credits](DATA.md) and retain attribution and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms with the data and derivatives. OpenAI Codex agents extracted the cubes, performed the analysis and wrote the [MIT-licensed software](LICENSE).
