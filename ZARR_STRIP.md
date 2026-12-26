# Which CT blocks does a surface strip need?

**[Try a real strip · 3.76 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/results/zarr/PHerc0343P-chunks.zip)** · **[Explore all three layers offline](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.32.0/results/zarr/compare.html)** · **[Use your own Zarr array](#use-your-own-zarr-array)**

A surface can fit inside a scan and still cross a block you don't have. This tool reads the blocks needed for your chosen surface grid and marks affected samples if a block is absent. It works from local files, including a partial copy of a much larger array.

![The same surface sample with zero fill at 78.20 and both original blocks at 115.05](results/zarr/comparison.png)

We deliberately withheld one of two PHerc0343P blocks. Substituting zeros before interpolation changed **6,202 of 30,603** samples. Of those, **435 stayed above zero** because interpolation included a neighbor from the other block. With the viewer's shared contrast limits, 272 of those values display above black. At row 52, column 19 of the center plane, the CT value fell from 115.05 to 78.20. Looking for black pixels alone misses this case.

Save the HTML file above and open it in a browser. Select a layer and move the marker to compare the full strip, a mask and the zero-fill simulation. The simulation uses an altered copy. It does not indicate damage to the source scan.

## Run the two-block example

Extract the entire ZIP into a fresh folder, including the hidden `.zarray` file. Open a terminal beside `depth_check.py` and run one command with [uv](https://docs.astral.sh/uv/).

```sh
uv run --python 3.14 depth_check.py source.tifxyz --store scan.zarr --window 81 72 6 6 --subdivide 20 --offsets -6 0 6 --output strip
```

Open **strip/report.html**. Expect two required blocks, neither absent. The grid is 101 × 101 at each of three offsets. `strip/depth.tif` holds interpolated CT in source units. `strip/valid.tif` is the matching mask. The command reads exactly 4,194,304 bytes of CT payload from keys `18/14/22` and `18/15/22`. Both are unmodified 128³ level-zero blocks. The 30,603 float32 values match the [contiguous crop workflow](DEPTH_CHECK.md) exactly.

The first uv run may download Python and packages. No scan download, VC3D installation, GPU or full repository checkout is needed. The ZIP includes the script, license, credits, input hashes and all CT for this window. Other windows may need blocks the example does not contain. ZIP SHA-256 `89fea0fc17ec6b51523df921ddbd973a14112676d1b63131e9c918415e37941f`.

## Use your own Zarr array

The current reader respects [declared TIFXYZ component boundaries](DEPTH_CHECK.md#disconnected-pieces). If the stack is for a 9 µm ink detector, the [21-layer scoring workflow](INK_RESUME.md) checks the whole context used for each prediction.

Save [depth_check.py](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/depth_check.py) or use the copy in the example. Point `--store` at the **local array directory** that contains `.zarray` or `zarr.json`. Use a [TIFXYZ export in the same voxel frame](DEPTH_CHECK.md#use-your-own-export). Verify level zero, isotropic voxel size, orientation and ZYX storage order yourself. The script cannot establish a match between the scan and mesh. Only use trusted input files.

**List the blocks before copying data.** Change the surface path, array path, window and offsets to fit your case. Only the header needs to be present for this step.

```sh
uv run --python 3.14 depth_check.py my.tifxyz --store volume.zarr/0 --window 4 7 12 16 --subdivide 20 --offsets -6 0 6 --keys-only --output plan
```

Read `plan/chunks.json`. The `required_zyx` list includes each logical block needed by a positive-weight interpolation neighbor of an in-bounds sample. Exact integer positions need no extra neighbor along that axis. The list applies to the requested grid and offsets only. It says nothing about local availability, download sizes, unrelated blocks or native VC3D pixel positions.

**Render the strip.** Remove `--keys-only`, keep the geometry arguments unchanged and use a new output folder. The script reads only required block payloads and any associated shard indexes. For a crop with a nonzero starting coordinate, give `--origin-xyz X Y Z` in the export frame.

```sh
uv run --python 3.14 depth_check.py my.tifxyz --store volume.zarr/0 --window 4 7 12 16 --subdivide 20 --offsets -6 0 6 --output local-strip
```

- **Missing block** — By default the render stops before writing. Add `--allow-missing` to inspect the partial result. Blue means a needed logical block had no stored payload. Those samples get status 4, validity 0 and NaN. Orange means outside the array, status 3. The [other codes](DEPTH_CHECK.md#read-the-result) stay the same. Blue takes priority in the combined map if both occur at different depths.
- **Stored zero** — A zero in an available CT block remains valid. [Zarr permits uninitialized chunks](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#chunks) and sparse exports can omit all-zero blocks. Absence alone cannot distinguish an intentional omission from an incomplete copy. Restore the relevant source blocks if they exist, then rerun.
- **Changed or damaged data** — Detected bad sizes, invalid shard indexes and decoder errors stop the render even with `--allow-missing`. For a repeat run, add `--verify-against local-strip/chunks.json` and give a different output folder. This checks the header, required keys, availability and decoded block hashes against a trusted previous run. A first run cannot detect every same-size alteration. It does not authenticate the source.

### Supported storage

| Local level | Requirements |
| --- | --- |
| Zarr v2 | C-order, no filters, uint8 or uint16, dot or slash keys. Raw, zlib and gzip work with the example command. For Blosc, add `--with numcodecs==0.18.0` before the script name. Edge chunks must be full-sized. |
| Zarr v3 | Limited to the [PHerc0343 layout](results/local/scans.json) with 1024³ indexed shards, little-endian end index with CRC32C, 64³ uint8 inner blocks and fast q1 vc-delta3d. Add `--with google-crc32c==1.9.1 --with vc-delta3d==0.3.2` before the script name. |

A v3 repeat on [PHerc0343 segment 20261007213123](results/local/source/PHerc0343/20261007213123) used the historical 8.64 µm array `20250521140437`. With `--window 52 148 3 3 --subdivide 20 --offsets -6 0 6`, the reader used two compressed payloads and one index, 268,984 bytes in all. We replayed previously cached original byte ranges at their original offsets with the original index. All 5,043 values matched a separately decoded contiguous crop. The small ZIP contains the v2 example only.

The render limit is 256 MiB of **selected decoded blocks**, including padding. Each block may be up to 64 MiB. A plan may list up to 32,768 keys. Use a smaller window for larger requests. [Grid limits and placement](DEPTH_CHECK.md#what-the-grid-measures) apply. No cloud URLs, automatic fetching, pyramid transforms or inference of piece boundaries. For other formats, export a local TIFF or NPY crop.

## Why check between the controls?

On the separate [directed brush example](SUPPORT_QUICK.md), we held the surface, CT and offsets fixed at −23.4, 0 and +23.4 voxels. The tight array contained 72 raw blocks. Sampling just the 5 × 5 controls requested 39. The 313 × 313 strip needed **60**. With only those first 39, **93,785 of 293,333** otherwise supported samples lost at least one neighbor. A rectangular block box covered all 72, including 12 unused blocks (3 MiB). Another 574 lay outside the crop even with every block present. The [crop repair](DEPTH_CHECK.md#try-the-real-example) addresses that separate problem. These counts are specific to this strip. They do not measure another renderer's cache performance.

[Villa's renderer](https://github.com/ScrollPrize/villa/blob/c8f498097390750cf514c4029281f332ed863a15/volume-cartographer/apps/src/vc_render_tifxyz.cpp) already supports direct volume access. Its [sparse export tool](https://github.com/ScrollPrize/villa/blob/c8f498097390750cf514c4029281f332ed863a15/vesuvius/src/vesuvius/scripts/extract_sparse_ome_zarr.py#L217-L235) can omit zero chunks. Use this separate sampler when you need to see which positions in a local strip rely on missing storage. It does not reproduce native pixel registration, default interpolation or fold handling.

**Was a necessary block missing on your field?** [Tell us what happened](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A sentence about the storage format and whether you changed your crop or fetched a block is enough. Reports are public. Keep project files, raw logs, paths and private details out.

## Reproduction and credits

With the [full checkout](USAGE.md#install) run these offline checks. The reference environment is Linux x86-64 with CPython 3.14.4.

```sh
python zarr_example.py --verify results/zarr/PHerc0343P-chunks.zip
python zarr_compare.py --verify
python zarr_plate.py --verify
python -m unittest test_depth_shards test_store_reference test_zarr_strip test_zarr_compare
```

The [archive builder](zarr_example.py) also rebuilds from the extracted data or a local source mirror. [Footprint tests](test_store_reference.py) and [crop comparisons](test_zarr_strip.py) separate simulated omissions from real observations. All examples use existing development data. They test storage and rendering, without establishing sheet identity or recovering ink.

PHerc0343P segment `20250902170441` and scan `20250521134555`, plus the PHerc0343 and finer PHerc0343P examples, come from the Vesuvius Challenge and contributors. The ZIP preserves the seven source files and lists their original keys. The maps and simulated omission views are derivatives. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) · [Full data credits](DATA.md) · [MIT software](LICENSE). OpenAI Codex agents implemented the reader, selected the examples, simulated the omissions and ran the comparisons.
