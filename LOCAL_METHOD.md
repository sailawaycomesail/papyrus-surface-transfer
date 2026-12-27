# Replaying the two local December registrations

**[Recover a known PHerc0343P block](RANGE_RECOVERY.md)**

A follow-up found seven exact copies of previously verified native blocks inside oversized objects at other addresses. It leaves the original registrations, failures and scores below unchanged. An oversized object still cannot establish the values at its own address.

Use the [original protocol](results/local/protocol.md), [sampling roster](results/local/roster.json) and [scoring rules](results/local/measurement.md) to inspect how the sites were chosen and which failures counted. Each old and December reconstruction comes from the **same acquisition within a row**. The fragment and scroll have different coordinate frames. The models apply near the sampled historical surfaces, especially the narrow axial span of the single scroll mesh.

| Sample | Acquisition | Historical volume | December volume | Meshes |
|---|---|---|---|---:|
| PHerc0343 | 20250509220833 | 20250521140437 | 20261223155043 | 1 |
| PHerc0343P | 20250510090703 | 20250521134555 | 20261223151716 | 8 |

Both pairs use 8.64 µm voxels at 116 keV. The [scan manifest](results/local/scans.json) includes both original headers per pair. Resolve its paths and the [native mesh paths](results/local/source.json) relative to [the Vesuvius Challenge open bucket](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/). The nine source grids are unchanged copies, including holes.

## Offline check

Run these commands at the checkout root with the [project dependencies](requirements.txt) installed. The first command reproduces the selection alone. The second includes that check, both training fits and every test group.

```sh
python local_draw.py --verify
python local_replay.py --verify
python -m unittest test_local_io test_local_replay
```

Use `python local_replay.py --out new-report.json` for a new report with fitted matrices and overall, shard and segment statistics. Indices into [training rows](results/local/training.json) and [test rows](results/local/testing.json) are zero-based within each sample and split. The viewer numbers test sites from one.

The bundled [training](results/local/train_measurements.json) and [test](results/local/test_measurements.json) measurements record a winning integer lag and its 3³ normalized cross-correlation neighborhood, a single boundary score, or the input ranges explaining a constant case. The offline check reconstructs the subvoxel locations, decisions and support from these values. It computes test correlations from two centered norms and a dot product per measurable patch. Only the CT replay below checks that the peak won the full search and that the patch statistics came from the specified voxels.

[Provenance](results/local/provenance.json) records the 09:44:04 UTC pretest lock on 26 December 2026. The checker reconstructs the original manifest digests from the roster, models, training records, input hashes and retained digests of supporting files. This is a local consistency check. It cannot independently certify the timing. The compact peak and texture measurements were regenerated after scoring, using those exact cached bytes.

## Full CT replay

An empty pair of cache directories needs about 576 MiB of payload. Only `--fetch` allows network access. Interruptions can be resumed with the same directories. Omit that flag to check an existing complete cache offline.

```sh
python local_replay.py --verify --cache-train ct-train --cache-test ct-test --fetch
python local_replay.py --verify --cache-train ct-train --cache-test ct-test
```

The two paths must be separate and non-nested. The default is one worker. Use `--workers 2` for concurrent CT reads and computation. Versions of numerical libraries can affect last digits. The checker requires exact byte hashes, addresses, masks and decisions. It allows absolute differences of 0.000003 for search measurements, 0.00005 for CT replay results and 0.0003 for recomputed model coefficients, plus a relative tolerance of 10⁻¹². Test sampling always uses the locked matrices.

- [Training inputs](results/local/train_bytes.json) cover 1,049 payload files or ranges and [test inputs](results/local/test_bytes.json) cover 524. Keys with a suffix such as `.-65540` specify the last 65,540 bytes of a v3 shard. A suffix such as `.8-17` means bytes 8 through 17 inclusive. The checker verifies lengths, SHA-256, index CRC32C and decoded ZYX bytes. The original training ledger also included a copy of the fragment header, now supplied with the scan metadata.
- The historical fragment uses uncompressed 128³ Zarr v2 objects. The [size inventory](results/local/inventory.json) reconstructs both archived listing hashes and records absent keys separately. The 499 eightfold and 56 sixty-fourfold oversized level-zero objects are refused. None contains a selected center. Only confirmed absences produce native zero fill. A missing listed object is an error. Each fold retains one such confirmed absence.
- For an individual address, `local_ct.inputs("PHerc0343", "test", "ct-test").pair(0)` returns the source 64³ cube and target 192 × 64 × 64 window, after hash checks. `local_source.grid(sample, segment)` returns unchanged float32 XYZ controls indexed by row and column. Matrices multiply global level-zero column vectors [X, Y, Z, 1]. Array addresses use ZYX.

## Interpreting the measurements

| Sample | Measurable | Unchanged | Z only | Affine | Affine wins over Z |
|---|---:|---:|---:|---:|---:|
| PHerc0343 median error, voxels | 64/64 | 22.071 | 1.100 | 0.612 | 43 |
| PHerc0343P median error, voxels | 63/64 | 9.059 | 2.120 | 0.252 | 58 |
| PHerc0343 median CT correlation | 64/64 | 0.014 | 0.835 | 0.913 | 46 |
| PHerc0343P median CT correlation | 63/64 | 0.125 | 0.789 | 0.954 | 57 |

The scroll's largest held-out shard, 10/3/4, contains 40 of 64 sites. Median error rose from 0.438 under Z shift to 0.575 under affine, and correlation fell from 0.940 to 0.899. The one-site shard 10/4/3 also favored Z shift. On the fragment, affine improved median distance in all five measurable shards but lost some correlation in 1/1/3. Shard 3/2/1 contained only site 57, with an absent source object. Spatial clustering limits inference from pooled site counts.

Distances compare predicted cube centers with automatic matches. Correlations use 17³ CT patches at the selected historical controls. These use the same CT and do not establish physical sheet identity, a scan-wide registration or improved reading.

Vesuvius Challenge and segmentation contributors provided the original scans and grids. Keep the attribution and [data terms](DATA.md) with the unchanged grids, measurements, registrations and other derivatives under CC BY-NC 4.0. The [MIT license](LICENSE) applies to the code. OpenAI Codex agents performed this research and the automated checks. The data providers have not independently validated these results.
