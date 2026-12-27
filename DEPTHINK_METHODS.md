# What changed when we reversed the depth axis?

[Try the repair](DEPTHINK.md) · [All field scores](results/depthink/order.json) · [Window identities](results/depthink/windows.json) · [Four isolated examples](results/depthink/consumer.json) · [TIFF replay](results/depthink/replay.json)

[Villa #2627](https://github.com/ScrollPrize/villa/issues/2627) describes sensitivity to depth order with a 2 µm checkpoint. [Villa #2748](https://github.com/ScrollPrize/villa/pull/2748) discusses choosing an order from surface texture. We asked a different question. How much does **our existing 9 µm workflow** depend on receiving its layers in the original order, and can we preserve that order across a file transfer? We did not evaluate the 2 µm model, test that texture rule or find an error in anyone else's files.

## One controlled change on PHerc0500P2

We reused the [P2 geometry and masks](P2_LABELS.md), [coarse CT rendering](P2_CHECK.md), [frozen field roster](results/p2/plan.json) and [CPU detector](CROSS_MODEL.md) for segment `20250825181859--1`. At every address we reversed the 21 planes before inference. The detector uses the central 17. Position, window boundaries, in-plane orientation for each comparison, model, preprocessing, overlap weights and label addresses stay fixed.

The 9.362 µm scan covers 2,811,313 of 2,830,770 supervised validation positions. There are 598,402 positives and 2,212,911 negatives on this common support. The excluded 19,457 include 4,185 positives. The same 842 complete 128 × 128 windows supply 248 disjoint evaluation fields. We used the original taper and stride of 64. The number of scored positions with one, two, three and four contributing windows is 965, 150,103, 100,459 and 2,559,786 respectively.

| Same calculation in each order | Reference AP | Reversed AP | Reference AUROC | Reversed AUROC |
| --- | ---: | ---: | ---: | ---: |
| Original image orientation | 0.480292 | 0.250407 | 0.742673 | 0.564589 |
| Turn 180° in the image plane and turn back the output | 0.472590 | 0.253738 | 0.743409 | 0.588598 |
| Mean of the two probability maps | 0.522127 | 0.259748 | 0.772195 | 0.585285 |

Average precision (AP) is the sum of precision weighted by the increase in recall at each distinct score. AUROC is the probability that a positive outranks a negative with half credit for ties. We pool the original scores at common addresses. These values are not averages of field scores. The first row is the primary comparison.

| Region | Scored | Positive | Reference AP | Reversed AP | Mixed fields down / up on reversal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,189,029 | 253,905 | 0.435153 | 0.258524 | 31 / 20 |
| 2 | 268,797 | 40,378 | 0.281200 | 0.136565 | 5 / 3 |
| 3 | 1,195,153 | 257,648 | 0.557741 | 0.232052 | 43 / 8 |
| 4 | 158,334 | 46,471 | 0.480349 | **0.558549** | 5 / 4 |

Reversal reduced AP in 84 of 119 fields with both classes and raised it in 35. The 129 negative-only fields still count toward pooled ranking. Their individual AP and AUROC are undefined. In region 4 the pooled AP increased even though five of nine scoreable fields got worse. Every single-region omission still gave a pooled decline in all three comparisons.

**Interpretation.** These are correlated measurements on one previously examined fragment. We already knew the original scores, isolated reverse results and a partial region 4 overlap check. We reused 303 verified reverse predictions and completed 539 additional windows. This is a retrospective sensitivity analysis. The original scan used to draw the transferred marks and the model’s training exposure are uncertain. We cannot infer anatomical direction, certify new letters or claim improvement over correctly ordered input. Independent recomputation of the window blends and rankings agreed on all six output maps and 1,536 defined metrics across 257 groups. This arithmetic check used the same underlying data.

## From recorded geometry to a detector input

[Reference files](results/depthink/reference/index.json) contain the CT samples needed for the four original geometry-selected examples A–D, a mask of stored voxels, the integer block origin, XYZ and signed normals. The normal follows row tangent crossed with column tangent. Layer `j` is `(j − 10) × 8.86` µm from the recorded point on the 9.362 µm scan. We require all eight neighbors of the trilinear sample, even at integer centers, and use the original zero-fill convention on invalid rays. Do not use these sparse crops at other offsets without testing coverage.

The [geometry reader](depthink_geometry.py) reproduced **1,374,954** supported bytes. D has 62 omitted rays, or 1,302 zero-filled positions across 21 planes. The [page matcher](depthink.py) matched each complete received plane to its digest in the computed reference and then verified the entire assembled stack. Its output contains only the input pixels in the recorded order. No probabilities, labels or ground-truth page indices are needed to match them. A checksum identifies the decoded data. It cannot establish the provenance of a card.

The [TIFF check](depthink_replay.py) sends both orders through the existing [two-pass program](PAIR.md) for all four examples, including the validity mask. It verifies all 48 decoded result images and two rejection cases. The one-window weighting and division can differ from the raw float32 output by up to 0.000000060 on supported positions. Use the reported support rather than treating a missing score as zero.

The [viewer](DEPTHINK.md) shows a single unrotated detector pass at each window. Across the 65,474 supported pixels of those **four isolated windows**, 24,482 marked, pooled AP is 0.532545 in reference order and 0.287917 in reverse. The viewer uses the full 0–1 scale. The static figure uses a shared 0.20–0.85 display range. Neither comparison substitutes for the overlapping-window study.

## A separate test on 118-page exports

[Selection and exposure limits](results/depthink/trial/plan.json) · [Per-case results](results/depthink/trial/results.json) · [Replay driver](depthink_trial.py)

We fixed the matching rule and test conditions before retrieving four PHerc0343P level-zero 2.215 µm surface-volume tiles. Each contains 118 pages of 128 × 128 pixels. We chose the center tile of each of the first four segment prefixes in lexical order using metadata alone. The exact tile keys were absent from the local records checked. The underlying CT and scroll had been used before. This local timing and inventory do not establish external preregistration.

Each trusted stack produced a card. We then tried the original, reversal, decimal filenames in lexical order, a fixed PCG64 shuffle, and even indices followed by odd indices. All **20 of 20** trials returned both the right page mapping and every original byte. The 20 negative cases all failed as required. Each tile had a one-bit change, duplicate, missing page, changed width and incorrect final digest tested separately. A central 62-page subset of each tile gave another 20 matches and 20 refusals on the **same source data**. These are deliberately introduced errors. Neither their prevalence nor ink quality was measured.

## Reproduce the results

The [small kit](DEPTHINK.md) is sufficient for repairs. The following verification commands use the full v2.41.0 source tree. For the lightweight checks use the project environment from [requirements.txt](requirements.txt). The four-tile trial downloads 7,733,248 bytes on first use with `--fetch`. Omit that flag thereafter.

```sh
python -m unittest test_depthink test_depthink_geometry test_depthink_trial test_p2_order
python depthink_trial.py --cache trial-cache --fetch
python depthink_trial.py --cache trial-cache
python depthink_consumer.py
python depthink_plate.py
python depthink_view.py
python depthink_kit.py
```

For full scoring use the preparation, geometry, rendering, CPU prediction and label steps in [P2_METHODS.md](P2_METHODS.md) **from this checkout**. Keep `R`, `CPU`, `SCROLL_CACHE`, `P2_LABEL_CACHE` and `INK_REFERENCE_CHECKPOINT` from those steps. Install tifffile in the model environment for TIFF replay. Use the original thread settings and a new destination for the reference crop.

```sh
"$CPU" -m pip install tifffile==2026.12.12
python depthink_prepare.py "$R/order-reference"
diff -qr "$R/order-reference" results/depthink/reference
"$CPU" depthink_consumer.py --replay
"$CPU" depthink_replay.py --verify
"$CPU" p2_order.py predict "$R/study" "$R/reverse"
python p2_order.py evaluate "$R/reverse" "$R/scores" "$P2_LABEL_CACHE" > "$R/order.json"
cmp "$R/order.json" results/depthink/order.json
```

The [prediction driver](p2_order.py) verifies existing checkpoints on resume. Use `--limit 2` on the predict command for a short check with the full P2 inputs. The [window manifest](results/depthink/windows.json) pins all reversed input arrays and probability maps. No model weights are redistributed.

## Alternate download

If a direct link gives an error, the following optional Python 3 snippet requests the same viewer from GitHub's public Git blob API. For the ZIP, change the first line inside the script to `name = "order-kit.zip"`. It checks the length and SHA-256 before saving and leaves existing files alone. Run in Bash or Zsh. The API may rate-limit anonymous requests.

```sh
python3 -I - <<'PY'
name = "order.html"
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

files = {
    "order.html": (2749584, "659a8a47082c08fc3a2e8b67d155ba1c3853de7a",
        "1c4a5f27ab1c79c6d85ff3f57e45b8c6b52fadd27b392dc0cb3bc17c13ef5626"),
    "order-kit.zip": (5313059, "dc41821b36b5c33ceb6a249805f9be8765ebe366",
        "da83e40a4baace57e914309a542ad2ac53cb563796eb4819d4ccbea047d01985"),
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

Vesuvius Challenge and contributors supplied the scans, surface coordinates and annotations. Data derivatives retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Source terms](DATA.md) · [MIT code](LICENSE). OpenAI Codex agents performed the implementation, computation and checks.
