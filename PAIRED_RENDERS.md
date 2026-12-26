# Can I use the replacement render?

**If you are training with an existing label set, [look up its historical render](CANVAS.md#find-your-segment) first.** A new render of the same segment can put the same feature at a different pixel. Matching the dimensions or following a local map cannot by itself verify label placement.

[Download the offline comparison · 1.61 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.36.0/results/paired/compare.html) · [Get the complete replay · 6.19 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.36.0/results/paired/paired-kit.zip) · [If a link fails](#alternate-download)

## Try the difficult case first

Save the first file as `compare.html` and open it locally. No sign-in, Python or scan download is needed. If your phone only previews the file, use the images below. Each compares the replacement with two ways of sampling the historical render.

1. Select **Smallest local gain** with all windows included. Look for PHerc0841, segment `20260221022814`, stratum 8.
2. Choose **Split images** and drag the divider. Follow a feature across the join. A continuous feature should stay in place as the divider moves. Switch the comparison from the affine fit to resizing.
3. Choose **Show unavailable**. Some intended comparisons lack image data. They remain in the list with the reason.

**Did this affect which render or map you used?** [Share a result or a failed step](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A public segment ID, the step you tried and what changed are enough. Leave out paths, headers and private data.

![First scored window and smallest local gain on each scroll. On PHerc0841 both maps struggle in the second example.](results/paired/preview.png)

## What changed across the three scrolls?

Villa’s local map matched the replacement texture better than one global affine fit in **47 of 48 scored windows**. It beat resizing in all 48. Four of 52 planned windows could not be scored. We did not replace them.

| Scroll | Scored / planned | Local wins vs affine | Affine | Local | Paired gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| PHerc0500P2 | 8 / 8 | 8 | 0.883 | 0.954 | +0.065 |
| PHerc0841 | 24 / 24 | 23 | 0.800 | 0.886 | +0.071 |
| PHerc1667 | 16 / 20 | 16 | 0.495 | 0.887 | +0.350 |
| **All** | **48 / 52** | **47** | **0.769** | **0.894** | **+0.094** |

The last three columns give medians of window detail correlations and of the **within-window difference**. Subtracting the two column medians gives a different quantity. Across all scored windows, median correlations were −0.020 for copying coordinates, −0.059 for resizing and 0.308 for a single translation. The [complete scores](results/paired/scores.json) also report the unfiltered depth means.

**What the map missed.** On the PHerc0841 example above, the affine fit scored 0.334 and the local map 0.328. All 4,096 pixels had support. In an [exploratory depth check](PAIRED_LAG.md), the four top blocks matched best five planes earlier in the historical stack. The four bottom blocks matched best five to seven planes later. Inspect depths before trusting the alignment. These peaks do not establish a cause or supply a correction.

**What we could not score.** On PHerc1667, 14 requested layer chunks returned HTTP 404 across `20240304144031` stratum 7 and `20240304161941` strata 7 and 8. In stratum 1 of the latter segment, the replacement tile had nonzero data elsewhere but none in its central window. No position passed the shared support rule. A missing file and a zero-valued crop are separate outcomes.

## Repeat the comparison

Unzip `paired-kit.zip` in a new folder. Inside that folder, use Python 3.12 with the included `requirements.txt`. The following commands use uv, which may download Python and dependencies on the first run. The replay itself works offline with the included depth sums.

```sh
uv run --python 3.12 --with-requirements requirements.txt paired_window.py
uv run --python 3.12 --with-requirements requirements.txt paired_window.py --segment 20260221022814 --stratum 8 --gallery example.html
```

Expect 48 of 52 scored and one loss against affine. The second command writes a new single-case viewer. Use `--list` for the roster or `--all` for the full scores. To check the difficult case against the original public layers, run the following commands in the same folder. Both share four objects totaling 3,572,124 bytes.

```sh
uv run --python 3.12 --with-requirements requirements.txt paired_window.py --cache example-layers --fetch --segment 20260221022814 --stratum 8
uv run --python 3.12 --with-requirements requirements.txt paired_lag.py --cache example-layers
```

For your own unmodified mirror of these segments, omit `--fetch` and give `--cache` the directory above `PHerc0841/`. Use a separate trial directory for downloads. A full layer replay with `--cache example-layers --fetch` and no selection uses 227,201,429 bytes including headers. The [source list](results/paired/sources.json) pins the original keys and hashes. Missing objects at collection time stay unavailable in the replay. Other versions and arbitrary new segments need a new plan.

## How the windows were chosen

[Villa issue #3159](https://github.com/ScrollPrize/villa/issues/3159) identifies 16 ambiguous label targets. After the [PHerc0009B example](CANVAS.md), we [built maps for the other 15 pairs](CROSSCANVAS_VILLA.md) with Villa's existing algorithm. Five PHerc0139 pairs had no locations we could clear against earlier and reserved areas. Two PHerc1667 pairs stayed reserved. Of the remaining 64 possible zones on eight segments, 12 lacked eligible geometry or safe input coverage, including all eight zones of one segment. The [location plan](results/paired/plan.json) therefore includes 52 windows on seven segments.

We saved the [comparison rules](results/paired/protocol.md) and predicted coordinates before reading the new image chunks. The [local run record](results/paired/sequence.json) gives the order and file digests. PHerc0500P2 was development data. The survey scored 25 of 28 windows. We kept two PHerc1667 segments until last. On that separate check, **15 of 16** windows scored, with 15 local wins over affine and a median paired gain of **0.350**. Those two segments share a scan. Earlier work used these scrolls, and different image windows may show overlapping tissue. Treat these as descriptive comparisons.

Each window covers 64 × 64 level-2 pixels. We averaged the depth planes, sampled the historical mean under five fixed maps and subtracted a Gaussian blur from each sampled image. All scored windows had 4,096 common pixels. The gallery clips the displayed detail at three replacement standard deviations. Scores use the unclipped values. The earlier PHerc0009B study filtered before sampling, so we keep its results separate.

To check coordinates from the full maps, follow [the Villa rebuild](CROSSCANVAS_VILLA.md) and run `python paired_map.py --maps "$MAPS"` from the repository. The portable kit already contains the selected control patches. The current study measures agreement of render texture. It cannot establish correct sheet identity, successful ink transfer or new reading.

## Alternate download

If a direct link gives an error, the following optional Python 3 snippet requests the same viewer from GitHub's public Git blob API. For the ZIP, change the first line inside the script to `name = "paired-kit.zip"`. It checks the length and SHA-256 before saving and leaves existing files alone. Run in Bash or Zsh. The API may rate-limit anonymous requests.

```sh
python3 -I - <<'PY'
name = "compare.html"
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

files = {
    "compare.html": (1605605, "f8bb6f7cf9278403d97aa4a66fee51d5e3ca412f",
        "b45eb323049716b6147570b010351891a39824ba28e31fb4ca5487312bb8dc00"),
    "paired-kit.zip": (6191284, "de2b46c1f422d07f38e36b3fb14409ad686ce064",
        "0faa998d4668c465c693e85bf4684d31e8df094b8f936711c9790f73856dae06"),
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

Vesuvius Challenge and contributors supplied the geometry and rendered layers. Derived images, coordinates and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [credits](DATA.md) and [MIT code license](LICENSE). OpenAI Codex agents implemented and tested the comparison. The transfer algorithm is from [Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/tifxyz_label_transfer).
