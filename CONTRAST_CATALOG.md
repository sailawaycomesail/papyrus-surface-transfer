# Look up a control before requesting CT

The offline catalog reuses complete, already downloaded 13³ cubes wherever an eligible field addresses the same voxels. It can issue a warning in a partly observed field. It can rule out a constant cube only if **all 25** cubes are available and vary. For a partial field, `flat` counts proven constant cubes so far.

```sh
python contrast_catalog.py --field 20250904233748 136 52
python contrast_catalog.py --list flat
python contrast_catalog.py --list varying
python contrast_catalog.py --verify
```

Here the center varies. Two neighbors, at parent controls (138, 52) and (138, 53), are constant. Both lie in one previously acquired source block. They flag seven overlapping fields on this mesh beyond the earlier [placement warning study](CONTRAST_CENSUS.md). The two criteria detect different problems.

For a control with a known range, the reported `cube_index` selects its exact 2,197 original byte samples. This example prints the central XY plane of the first constant control. The cube axes are Z, Y and X, increasing with the original scan indices.

```python
import contrast_catalog as catalog

field = catalog.lookup("20250904233748", [136, 52])
control = next(c for c in field["controls"] if c["status"] == "flat")
zyx, cubes = catalog.read()
i = control["cube_index"]
assert zyx[i].tolist() == control["zyx"]
print(cubes[i, 6])
```

For unknowns use the [cache-aware probe](CONTRAST_PROBE.md). It can establish variation from partial data, whereas this catalog deliberately uses only complete archived cubes. Both round the stored controls **after** translating to the crop frame. Rounding the full coordinates instead can move a half-voxel tie to another address.

## Scope of this snapshot

The [archive](results/contrast/catalog.npz) includes every complete control neighborhood covered by 1,146 previously read level-zero chunks of PHerc0343P scan `20260304131111`. It combines the earlier reads, the [neighboring field](CONTRAST.md), [eight separated fields](CONTRAST_HOLDOUT.md) and [nine targeted fields](CONTRAST_ENRICHED.md) **after** both tests. It was not used to choose their locations. The catalog is a retrospective convenience for reusing those bytes.

| Among 59,682 eligible field centers | Count |
|---|---:|
| At least one complete control cube | 16,224 |
| All 25 cubes complete | 266 |
| At least one proven constant cube | 257 |
| All 25 proven varying | 140 |
| Field verdict unresolved | 59,285 |

Of the 257 warnings, 36 centers are constant, 165 vary and 56 remain unknown. These are overlapping fields. They share just **38 distinct constant cube addresses**, all with value 31, out of 3,830 complete addresses. Neither the coverage nor the warnings estimate prevalence. The archive includes 8,414,510 native voxels counted with multiplicity. Source blocks that were read for a different purpose can contribute to this lookup.

The offline verifier checks the address set against all eight meshes, their crop origins and the source block inventory. A 13-voxel side reaches at most two 128-voxel blocks, so checking the block containing each corner suffices to check complete coverage. With a complete existing source cache, `python contrast_catalog.py --verify --cache fine-cache` additionally checks the header and 1,146 block hashes, then reconstructs every byte from the 1,042 contributing blocks. No network access is attempted. The [source union](contrast_catalog.py) combines the [probe pins](contrast_probe.py), [edit records](results/contrast/route.json) and [separated](results/contrast/holdout/objects.json) and [targeted](results/contrast/enriched/objects.json) acquisition records.

Data from the [Vesuvius Challenge and contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Preserve [original credits](DATA.md). OpenAI Codex agents extracted the unmodified native intensity samples, built the index and checked coverage. Original software and text are [MIT licensed](LICENSE).
