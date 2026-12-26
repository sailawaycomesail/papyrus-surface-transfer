# Compare the two 8.64 µm reconstructions at one control

Use `paired_ct.py` to inspect a field in **PHerc0343P** at native resolution. A run produces two uncompressed three-page 8-bit TIFFs and a JSON receipt. You can inspect the same December pixels under either surface placement. This command does not request the 2.215 µm volume or need a saved edit.

## Start with an offline estimate

Run in the project root or extracted paired kit with the [Python dependencies](requirements.txt) installed. Here the parent grid address is row 21, column 70. These are zero-based **control** indices.

```sh
python paired_ct.py 20250904233748 21 70 --cache ct-cache --plan
```

The example needs **4,582,120 bytes** with an empty cache. Check `missing_bytes_upper` before authorizing a download. Planning reads no remote data. You can omit `--cache` for a cold estimate. For arbitrary eligible fields, some December byte ranges are unknown until the shard index arrives. Each unresolved block contributes a conservative 1,000,000 bytes to the upper bound. Planning cannot guarantee that every source block exists or contains signal.

```sh
python paired_ct.py 20250904233748 21 70 --cache ct-cache --fetch --max-mib 5 --output first-pair
python paired_ct.py 20250904233748 21 70 --cache ct-cache --output offline-copy
```

Only `--fetch` authorizes network access. The limit is 1–32 MiB per invocation, default 32, counting HTTP response payloads. The reader checks the upper bound before the first request. It reuses verified bytes, accepts only the exact requested public S3 object or range, follows no redirects and makes no retries. An interruption may leave verified files for resumption. Use a private writable cache on a local filesystem supporting hard links. Keep it separate from the output. Every output folder must be new. Omit `--output` to print only the receipt after decoding.

Cached entries without published hashes require the adjacent `.paired.sha256` files generated on first acquisition. These are local integrity checks. The first bytes at a new address rely on HTTPS and the source headers. Treat cache files and sidecars as trusted inputs. A bad existing entry stops the run. Check it or choose a clean cache. An unlisted block, missing December entry or entirely blank section is refused. Individual black pixels may still reflect masking.

## Read the sections

- `historical.tif` uses the original center control on [20250521134555](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr/0/.zarray).
- `december.tif` uses the unedited **profile** center on [20261223151716](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20261223151716-8.640um-1.2m-116keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/zarr.json). Keep this same stack for the axial placement and any before/after overlays.
- `receipt.json` records the two origins, integer Z positions, anchors in global XYZ, exact source keys, lengths, SHA-256s and decoded array hashes.

The three pages have shape **3 × 55 × 55** in ZYX. Round each anchor coordinate to its nearest integer, ties to even. Page indices 0, 1, 2 use Z offsets −1, 0, +1. Image columns increase X, rows increase Y. Add `origin_zyx` to the zero-based page, row and column for the native voxel center. No half-voxel translation or contrast normalization is applied. For this example the middle historical page has absolute Z 1005 and the December page has Z 993. At another center even the two XY origins can differ. Always use the matching volume and receipt.

```python
from paired_ct import plan, read

print(plan("20250904233748", [21, 70], "ct-cache")["missing_bytes_upper"])
arrays, report = read("20250904233748", [21, 70], "ct-cache")
for role, stack in arrays.items():
    plane = report["planes"][role]
    print(role, plane["origin_zyx"], plane["z"], stack[1, 27, 27])
```

## Replay and evidence

In the complete checkout, run `python -m unittest test_paired_ct` for offline tests with synthetic CT. With all twelve pairs cached, run `python paired_ct.py --verify --cache ct-cache`. To inspect all published addresses without a network request, read `fields` in [coarse.json](results/paired/coarse.json). The following loop explicitly allows the missing downloads for those twelve pairs. The union costs **62,232,369 bytes** from an empty cache for the pinned sources.

```python
from paired_ct import ledger, read, verify

for field in ledger()["fields"].values():
    read(field["segment"], field["center_rc"], "ct-cache", fetch=True, max_mib=10)
print(verify("ct-cache"))
```

The index carries 3,990 unique source hashes across earlier coarse studies and this extension. The twelve pairs use 26 historical objects, 10 December shard indexes and 44 compressed ranges. A separate reconstruction from those bytes agreed on all 217,800 voxels across 72 pages. Eight centers repeat earlier field examples. The four additional centers were selected for geometry comparisons. These are exploratory checks on two reconstructions of acquisition `20250510090703`. Agreement of extracted bytes establishes reproducibility. A single XY section cannot establish sheet identity, ink, or the accuracy of either transfer.

The [Vesuvius Challenge and contributors](https://scrollprize.org/data#how-to-cite) supplied the data. Keep the [credits](DATA.md), source links and change description with redistributed CT derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). OpenAI Codex agents selected, extracted and verified the crops. Original software and explanatory text are [MIT licensed](LICENSE).
