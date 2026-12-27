# Reproduce the PHerc0814 layer comparisons

[Open the viewer and Python kit](PHYSICAL.md) · [Source records](results/physical/index.json) · [Earlier comparison](results/physical/comparison.json) · [New control cases](results/physical/challenge-results.json)

## Which problem does this address?

[Villa issue 3153](https://github.com/ScrollPrize/villa/issues/3153) raises an in-plane sampling concern. The [pitch study](PITCH.md) addresses the in-plane mapping. This follow-up handles a different coordinate along the normal. It makes that study's layer convention portable to a local CT block. We have no evidence that any of the upstream stacks have reversed depth. Neither a pixel difference nor an exact match establishes ink quality.

## Check the two renderers on identical samples

Use the extracted kit or the project root. The 21 original windows cover seven grids on PHerc0814. Each window contains the central rows and columns 32–96 of the 128 × 128 [aligned pitch patch](PITCH_PATCH.md), a 64³ CT block, its origin and the unit normal grid computed before cropping. The published layers are a comparison target only. The renderer samples the raw CT independently.

```sh
python physical.py --audit > measurements.json
python -m unittest -v test_physical test_physical_import test_physical_identify
```

The first command regenerates [comparison.json](results/physical/comparison.json). The grid uses global XYZ voxel coordinates. Each position is P + N × depth / 9.362. Distances are in micrometers and the signed normal N is the unit vector along the row tangent crossed with the column tangent. The original 21-plane positions are `depth = (4 × (k − 10) + 0.5) × 2.399` for k from 0 to 20. The CT interpolation requires all eight neighbors, including at whole voxel coordinates. Interpolate in float64, cast to float32, then round to the nearest integer with ties to even. Measure absolute differences on those bytes.

| Common positions across the 21 planes | Changed | Changed by at least 10 |
| --- | ---: | ---: |
| Opposite direction, zero at 10 and 9.362 µm steps | 1,597,657 | 1,312,836 |
| Original direction, zero at 10 and 9.362 µm steps | 1,325,204 | 245,242 |
| Original signed depths | 0 | 0 |

The denominator in every row is **1,619,627**. For these three methods only the distances change. The normal grid stays fixed. On its own, physical replay supports 1,693,267 positions of 1,863,225 and matches the entire supported subset. There are 169,958 positions outside that block footprint. Zero CT intensity is valid.

A fourth method using the original step of 9.596 µm but zero at layer 10 leaves **1,424,407** differences on the four-way overlap of **1,618,662**. Its center is 1.1995 µm from the recorded location. Individual planes can be misleading. At layer 5, the one-voxel and physical positions are just 0.0295 µm apart.

### Why reversing a nine-layer stack leaves differences

The [local cube renderer](BOUNDED.md) uses the column tangent crossed with the row tangent and takes one native voxel per step. It recomputes normals on the cropped grid, so one-sided differences at the edges also matter. Compare its nine layers against positions 6–14 of the earlier stack, with the same XYZ, CT and 726,414 supported observations for every row.

| Method | Differences | Sum of absolute errors | Differences of at least 10 |
| --- | ---: | ---: | ---: |
| Direct local order | 711,389 | 31,828,855 | 548,654 |
| Reversed local order | 615,081 | 2,831,527 | 80,130 |
| Recorded signed depths and original normals | 0 | 0 | 0 |

The inputs are historical training examples. These are repeated correlated measurements. This comparison quantifies reproducibility of one sampling definition. A different definition may be the right choice for another project.

## Identify a lost depth sequence

The [identifier](physical_identify.py) tests listed candidates relative to trusted XYZ, normal orientation and CT registration. Its default set combines centers −1.1995, 0 and +1.1995 µm at layer 10 with signed steps ±9.362 and ±9.596 µm. Reversing the array changes the sign of the step. Negating the normal changes the signs of both the center and the step relative to the old basis.

1. For a 65-square window, take the 25 combinations of row and column in {8, 20, 32, 44, 56}. At other sizes the stencil scales to the inner 75% of the grid. Score only valid source positions supported by every candidate. Require 100 readings across at least 12 planes.
2. Rank candidates by mean absolute byte error. Require an error of at most 0.10 and a lead of at least 0.50 over the runner-up. These are software tolerances for near-exact replay.
3. Recompute the chosen candidate over the full footprint. Require at least 100 additional readings outside the stencil and a mean absolute error of at most 0.10 both there and across all covered positions. Report unmatched or uncovered positions separately. `refused_sparse`, `refused_ambiguous`, `refused_residual` and `refused_replay` distinguish failures.

**A matching candidate can still be misleading.** Shifting the supplied XYZ grid by 1.1995 µm along its normal can move the inferred center to zero without changing the samples. An offset absent from the list may give a small residual on a nearby candidate. A changed pixel outside the cube is invisible to this procedure. Use the independent `--compare` check for file identity. There is no automatic correction or change to source files.

## Additional regions and native Villa controls

The software and acceptance rules were fixed locally before checking the additional CT data. The [selection protocol](results/physical/new-protocol.md), [roster](results/physical/new-plan.json) and [exposure inventory](results/physical/new-inventory.json) describe the geometry search. The inventory cannot rule out unrecorded previous access. These additional cases use the same scroll and the previously transferred grids. They are an implementation check on new locations with deliberately imposed settings.

| Grid | Upper-left row, column | Settings recovered | Invalid controls rejected |
| --- | --- | ---: | ---: |
| 20260225160055 | 1041, 1629 | 12 / 12 | 4 / 4 |
| 20260226121302 | 1489, 2589 | 12 / 12 | 4 / 4 |
| 20260226123353 | 1105, 1501 | 12 / 12 | 4 / 4 |

The remaining four grids had no qualifying location. They remain [unfilled](results/physical/challenge.json). All 52 distinct source or ray chunk addresses in the three retained cases had zero recorded flags. We needed 24 CT chunks in three shards for the centered blocks. The [source ledger](results/physical/new-sources.json) records 4,246,289 retrieved bytes including metadata and indexes.

[physical_challenge.py](physical_challenge.py) creates an isolated copy of each CT cube and calls stock Villa `render_points` once at each requested plane, supplying the prepared local float32 positions with zero further displacement. This avoids compositing. After rounding and masking, the estimator sees the grid, CT, observed bytes and validity mask. It never receives the imposed setting. The four rejection controls per grid flip both spatial axes, set an unlisted 8 µm step, use an unlisted 5 µm center, or retain only plane 10.

Among the 36 in-list cases, the full comparison had **72 one-unit differences in 2,994,134 readings**. All 72 were outside the selection stencil, where 2,975,282 readings were compared. The unrounded NumPy readings at those differences were within 0.000077 of a half-integer. This is consistent with small numerical differences from the native float32 calculation. Every case returned `identified_mismatch`. None was byte-identical. The tool rejected all 12 negative controls. These cases do not measure success rates for unknown acquisitions, noise or continuous offsets.

### Replay with the full project

Use the [core environment](USAGE.md#install) for the first two commands. They use only the repository files. To run the third, use the [Villa CPU reader environment](READER_INSTALL.md) with the native bindings. We used [Villa 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99). Other builds may have different float rounding. Compare the detailed statuses and the raw stack digests.

```sh
python physical_new.py --verify
python physical_view.py
python physical_challenge.py > native-result.json
```

The [inputs for the additional cases](results/physical/challenge) include only CT, origin, surface and signed normals. They contain no target layers. To rebuild these and the earlier examples from source, set `SCROLL_CACHE` to a writable cache. Choose new output directories with existing parents. Only `--fetch` permits missing source downloads. Use the full core requirements here.

```sh
export SCROLL_CACHE="$HOME/.cache/pherc0814-ct"
python physical_prepare.py earlier-copy --fetch
python physical_new.py controls-copy --fetch
```

The [earlier preparation](physical_prepare.py) restricts each box to verified chunks from its original study footprint. It compares centered and native-aligned choices per axis using geometry alone. The [additional preparation](physical_new.py) verifies the selected addresses and original recorded hashes. Running the two rebuild commands without `--fetch` uses only a populated cache. The kit itself includes the 21 earlier examples and requires none of these downloads.

## Alternate download

If a direct link gives an error, the following optional Python 3 snippet requests the same viewer from GitHub's public Git blob API. For the ZIP, change the first line inside the script to `name = "layer-kit.zip"`. It checks the length and SHA-256 before saving and leaves existing files alone. Run in Bash or Zsh. The API may rate-limit anonymous requests.

```sh
python3 -I - <<'PY'
name = "depth.html"
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

files = {
    "depth.html": (757728, "d476330c9b30da41ad438ccdf343d39799c366d6",
        "de1561328eb0d151bdae02a7224e91d399a9f81bf247441de542e538d652f602"),
    "layer-kit.zip": (10294863, "61d77b1067b22913dd74485c692e1e1a5de18c48",
        "8d0cef4a2395f11c352f8fccfa884b3f696a193b00bef10e7067e91604b082a7"),
}
size, blob, digest = files[name]
base = "https://api.github.com/repos/sailawaycomesail/papyrus-surface-transfer/git/blobs/"
url = base + blob
req = Request(url, headers={"Accept": "application/vnd.github.raw+json"})
with urlopen(req, timeout=60) as response:
    if response.status != 200 or response.geturl() != url:
        raise SystemExit("Unexpected response")
    data = response.read(size + 1)
if len(data) != size or sha256(data).hexdigest() != digest:
    raise SystemExit("Unexpected file. Check the version.")
with Path(name).open("xb") as out:
    out.write(data)
print("Verified and saved", name)
PY
```

Vesuvius Challenge and contributors supplied the scan, surface coordinates and metadata. Derived crops, coordinates, images and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [credits](DATA.md) and [MIT code license](LICENSE). OpenAI Codex agents implemented and tested the examples.
