# Check a PHerc0343P field before downloading its CT crop

A single flat control can make a point sample useless for judging a small edit. Check the original 5 × 5 controls first. In one field, **one 2 MiB block reveals two flat controls**. Its full crop takes 32 such blocks. You can still build the field if the rest of the crop matters to you.

## Plan and probe

From an [installed checkout](USAGE.md#install), choose a segment, row and column in the [field index](FIELDMAP_INDEX.md). Use zero-based parent control addresses. The first command below reads only geometry and receipts. The second also checks existing cache metadata without reading CT bodies.

```sh
python contrast_probe.py 20250511003658 125 80 --plan
python contrast_probe.py 20250511003658 125 80 --plan --cache fine-cache
```

In the JSON, `probe.required_mib` covers every block touching the 25 neighborhoods. `full_build.required_mib` covers the entire field. On an empty cache these ceilings are **41 MiB** and **65 MiB**. To see what the first block can establish, authorize just 3 MiB. This includes the 241-byte level-zero header.

```sh
python contrast_probe.py 20250511003658 125 80 --cache fine-cache \
  --fetch --max-mib 3 --output first.json
```

This example stops after 2,097,393 bytes from an empty cache. Two controls are flat, two vary and 21 remain unknown, including the center. To inspect only the existing cache, omit both network flags. To keep going after the first flat control, use `--complete`. The first line below is offline. The second permits up to 38 MiB more.

```sh
python contrast_probe.py 20250511003658 125 80 --cache fine-cache --complete
python contrast_probe.py 20250511003658 125 80 --cache fine-cache --complete \
  --fetch --max-mib 38 --output all.json
```

With sufficient data this field has 10 flat controls. The center varies. An example with variation at all 25 controls is `20250904233748 21 70`. Its probe ceiling from empty is 29 MiB. For a **fully offline** look at either studied field without any native cache, use the [saved census](CONTRAST_CENSUS.md).

## Decide what to do next

Read `status`, `all_classified` and the row-major `controls` list. Slot 12 is the center. A successful program exit can still mean `unresolved` if the budget or cache was insufficient.

| Decision | Evidence |
|---|---|
| `flat` | All 2,197 native 8-bit samples in the 13³ cube are identical. |
| `varying` | At least two observed samples differ. |
| `unknown` | No observations, or only identical values in an incomplete cube. |

`coverage` is `none`, `partial` or `complete`. Each record gives the observed voxel count and the observed minimum and maximum with absolute ZYX witness coordinates. Partial extrema can change with more data. **Even with `--complete`, a variation witness can finish a control early.** A field reports `flat present` as soon as any control is proven flat, `variation throughout` only for 25 variation witnesses and `unresolved` otherwise. No missing sample is treated as zero.

The cube contains all trilinear contributors for a point moving at most four fine voxels from its original control. Uniformity therefore constrains that point sample. Two differing voxels may lie outside the reachable neighborhood. See the [separate reachability test](CONTRAST_CENSUS.md#why-four-voxels) for the studied controls. Neither outcome verifies the sheet, an edit, ink or the contrast in a rendered image.

To build, review and run the separate POSIX shell command in `full_build.command`. It uses the same cache and a **new** maximum for the remaining payload. For example, directly after the single-block run on an empty cache, 31 of 32 blocks remain.

```sh
python fieldmap_build.py 20250511003658 125 80 --cache=fine-cache \
  --fetch --max-mib 62 --output field-20250511003658-r125-c80
```

After further reads, use the updated, usually smaller amount. A warm build command omits both network flags. The [original field builder](FIELDMAP_BUILD.md) still checks the entire crop and its own safety conditions. A flat neighborhood does not block it. A probe never starts a build. If you will definitely build every planned field, you can skip probing. Every probe object is already in the corresponding crop.

## Cache, addressing and integrity

Use a dedicated private cache on a filesystem that supports hard links. Keep the cache, a new optional `.json` output and any new field directory separate. A receipt includes your chosen cache path in the suggested command. Check it before sharing.

- Only `--fetch` together with a positive integer `--max-mib` permits public S3 requests. Each run has its own limit. One MiB is 1,048,576 bytes. The header costs 241 bytes when absent. A native 128³ block costs 2,097,152 bytes. The probe charges the expected payload before each request and makes no automatic retries. Transport overhead, filesystem use and later commands are separate.
- A plan estimates missing bytes from file types, sizes and available hashes. The probe checks the SHA-256 of each body it uses. It stops on bad responses, conflicting hashes, truncated files or an unverified cache entry. Valid objects remain reusable after interruptions. Rerun with the same cache and a new budget. Use an intact `fine_reader` cache with its checksum sidecars for compatibility with the earlier builder.
- `probe` describes the upper bound when the command started. `charged_bytes` and `charged_keys` report the new requests. `sha256` covers inspected objects including the header when available. `full_build` uses the cache state after probing. A cold plan without `--cache` suggests `fine-cache` for the build.
- The probe verifies the header and 885 prior native object pins by combining [field build sources](fieldmap_build.py), [paired sources](results/paired/fine-sources.json) and [additional receipts](results/contrast/objects.json). `outside_pins` lists candidate objects without a supplied source pin. For these, the first download establishes a local checksum. Subsequent checks detect changes relative to that observation. A local first reading cannot independently authenticate historical content.
- The unedited fine XYZ mesh and the exact local 5 × 5 grid are hashed as row-major, interleaved little-endian float32 XYZ. The reader subtracts the integer crop origin, rounds **local** XYZ ties to even, restores the origin and reports absolute ZYX voxel addresses. Addressing a shared control in a different crop can move a tie by one voxel. On segment `20250511003658`, control (124, 83) rounds to Z = 12466 from center (125, 81) and Z = 12467 from (125, 82).
- Cached blocks touching undecided controls come first. Within a priority group, choose the block that completes the most undecided cubes, then touches the most undecided cubes, then covers the most remaining voxels. Break ties by increasing chunk ZYX. Observe all relevant portions of each block once. Partial cache contents can change the order and the first witness.

In Python, `plan(segment, [row, col], cache=None)` and `run(segment, [row, col], cache, complete=False, fetch=False, max_mib=None)` return JSON-ready dictionaries. Both accept an optional trusted `extra_pins` dictionary mapping canonical bucket-relative level-zero object names to lowercase SHA-256 digests. Conflicting pins fail. The low-level `probe` callback interface leaves source verification and network policy to its caller.

## What the check cost on 82 previously examined fields

The [replay](results/contrast/cost.json) counts successful native blocks. Add one 241-byte header per cold cache. Cold totals use 82 separate empty caches. Shared totals start empty and keep every fetched block, processing the fields in ascending segment, row, column order. The final column models a separate choice to build each field immediately if its check finds no flat control. That build can supply blocks used by later checks.

| Action | Cold blocks | Shared blocks | Fields built if clear | Shared blocks including those builds |
|---|---:|---:|---:|---:|
| Stop at the first flat control | 516 | 74 | 26 | 274 |
| Classify all 25 controls | 1,080 | 96 | 26 | 296 |
| Read every cube in full | 1,330 | 114 | 26 | 302 |
| Read only the complete center cube | 117 | 51 | 67 | 389 |
| Build every crop directly | 3,638 | 397 | 82 | 397 |

Checking only the center misses **41 of 56** fields with at least one flat control. With a shared cache the default probe plus 26 builds uses 548 MiB and one header, compared with 794 MiB and one header to build all 82. If you build all 82 either way, the probe adds **zero distinct data blocks**, although it adds local work. The crops overlap heavily. These are retrospective payload counts on two selected segments. They do not estimate savings elsewhere, elapsed time or the prevalence of flat controls.

```sh
python contrast_cost.py
python -m unittest -v test_contrast_probe test_contrast_cost
```

The replay uses pinned cube slices and the same acquisition decisions as the probe. It can verify without network or CT cache. With all 114 original blocks and the header available, `python contrast_cost.py --cache fine-cache` also checks every stored cube and runs both probe modes against native bytes for every field. Add `--output new-cost.json` to regenerate the receipt separately.

The [fine scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray), segmentations and registrations come from the Vesuvius Challenge and contributors under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep the [full citation and credits](DATA.md). OpenAI Codex agents developed the software, measured the local CT ranges and replayed the request counts. Original code uses the [MIT license](LICENSE).
