# Did the labels load?

**[Check a rectangle at your own coordinates](PATCH.md#use-your-own-coordinates)** · [Repair a partial mirror](PATCH.md)

For the 78 fixed examples, continue below. For a different crop, the picker shows the required tiles and download size for 16 historical renders.

A missing label file can look like an ordinary blank patch. In the example below, both masks cover every pixel. The reader reports every position as valid. **Only the top patch changes** when the file returns.

**[Get the offline viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.37.0/results/readerstart/open.html)** · **[Get the 2.61 MB Python example](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.37.0/results/readerstart/open-pair.zip)** · [Alternate download](#alternate-download) · [Use your catalog](#use-your-catalog)

Save `open.html` and open it in a browser. Try **Blank control**, then **Marked example**. Switch from labels to supervision or validation to see what the masks can tell you. **Find my render** gives Python for any of the 16 indexed label sets. The viewer runs locally without a network connection or repository checkout.

![The same two PHerc0009B patches without and with a label file. The top goes from zero to 6,842 marked pixels. The bottom stays blank.](results/readerstart/preview.png)

## Check one field before reading

Unzip `open-pair.zip` and run this from the extracted folder. It uses the Python standard library and a **new disposable folder**. It checks hashes for 33 public objects totaling 2,081,010 bytes. No GPU or Villa installation is needed.

```sh
python3 historical_crop.py --cache trial --fetch --check
python3 historical_crop.py --cache trial --check
```

The second command works offline. For your own unchanged mirror, replace `trial` with the folder containing `PHerc0009B/` and **omit `--fetch`**. Only this segment and the listed origins are covered. A mismatch stops the check. Verify the version before replacing anything. A partial trial store is unsuitable as a general dataset.

In the trial folder, `--fetch` gets only absent objects. It refuses to overwrite mismatched bytes. We started with 109 of the 110 objects needed for all 78 fields, leaving out `inklabels.zarr/0/c/0/0`. Both the check and the Python reader refused the incomplete copy. Running `python3 historical_crop.py --cache trial --all --fetch --check` fetched just that **104,546-byte file**. The other 109 were unchanged. The paired read then matched the separate decoder for every array. Starting from scratch, `--all` takes 139,591,922 bytes.

Use the [example's dependencies](open_pair_kit.py) for a separate decode without Villa. If you have [uv](https://docs.astral.sh/uv/), this command installs them as needed.

```sh
uv run --python 3.14 --with-requirements requirements.txt historical_crop.py --cache trial --direct
```

Expect **6,842 marks** at level-2 row 5,632, column 2,304. For another published origin, add e.g. `--origin 5248 3200` and fetch its objects separately. That control has zero marks in the complete release. See the [origins and digests](results/readerstart/crop-inputs.json).

## Use your catalog

[Villa issue #3159](https://github.com/ScrollPrize/villa/issues/3159) describes label sets linked to superseded images. In the [public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) snapshot from 23 December 2026, all 16 have an older target and a visible `-t2.zarr` replacement. Look up the **label's own linked render**. Include superseded assets, select the right volume and verify the published target. Five PHerc0139 segments need the volume to distinguish labels from the same date. Use `catalog.samples` so the two fragment cases are included.

With [the tested Villa reader](READER_INSTALL.md) and a local `metadata.json` (plain or gzip), run the following from the extracted folder. Use the interpreter containing `vc_reader`. This selects assets from the catalog without opening remote stores.

```sh
python historical_reader.py --catalog metadata.json --segment 20250919125754
python historical_reader.py --catalog metadata.json --all --json
```

```python
from historical_reader import load_catalog, select_pair

catalog = load_catalog("metadata.json")
label, image = select_pair(catalog, "20250919125754")
print(image.storage.location)
```

[Compare your selection](results/readerstart/catalog.json) or [find the filename by segment](CANVAS.md#find-your-segment). If the reference has changed, stop and inspect it. Once you have the right store and access, pass the image explicitly to `label.open_paired(image=image, level=0)`. A remote open may fetch data.

To test the opening step separately, use an empty example folder or the `trial` above. The first command needs only 10 headers (20,247 bytes). The second covers 148 headers across all 16 examples (291,197 bytes total).

```sh
python historical_reader.py --cache trial --segment 20250919125754 --fetch --open
python historical_reader.py --cache trial --all --fetch --open --json
```

Each local example uses a minimal catalog with the published label and both image choices. The [16 opening results](results/readerstart/opens.json) all show the same pattern in the pinned build. The implicit lookup failed with `NotFoundError`, the explicit replacement gave `ValueError`, and the historical image opened with the published masks. Ten cases have both supervision and validation. Six have only supervision. These tests read zero tiles. [Install the CPU reader](READER_INSTALL.md) for the exact version and build instructions.

## Read the verified arrays

In that Villa environment with NumPy, the following call checks the bytes first and reads from a separate temporary copy. It returns copies of the arrays and makes no remote requests.

```python
from pathlib import Path
from historical_crop import verified_read

arrays = verified_read(Path("trial"), origin=(5632, 2304))
print(arrays["image"].shape)                  # (109, 128, 128)
print((arrays["label"] != 0).sum())          # 6842
print((arrays["supervision"] != 0).sum())    # 16384
print((arrays["validation"] != 0).sum())     # 16384
```

To replay all five omissions, install the ZIP's `requirements.txt` in the same environment as `vc_reader`. The simulator only withholds files from temporary copies. It never deletes from your cache.

```sh
python historical_crop.py --cache trial --simulate-missing
python historical_crop.py --cache trial --all --fetch --simulate-missing --json
```

## What failed and what stayed valid

We deliberately withheld known nonempty files from local copies of 78 previously examined PHerc0009B patches. In this [Villa revision](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader), a level-2 paired read uses the **level-2 image and level-0 annotations**. The stored level-2 labels were still present when the level-0 file was withheld. The complete read agreed exactly with a separate decode of the level-2 arrays and a stride-four sample of level 0.

| Omitted locally | Marked pixels | Supervised | In validation | Image values changed |
| --- | ---: | ---: | ---: | ---: |
| Nothing | 212,212 | 1,101,570 | 786,840 | 0 |
| Labels | 0 | 1,101,570 | 786,840 | 0 |
| Supervision | 212,212 | 0 | 786,840 | 0 |
| Validation | 212,212 | 1,101,570 | 0 | 0 |
| All three annotations | 0 | 0 | 0 | 0 |
| Image chunks | 212,212 | 1,101,570 | 786,840 | 139,295,998 |

All 1,277,952 label positions still passed the reader's validity check in every condition. Without the label file, 46 fields lost marks and 32 already blank fields stayed blank. Apparent supervised background increased from 889,358 to 1,101,570 pixels. [Full counts and controls](results/readerstart/crop-results.json) · [Rebuild the viewer](pair_gallery.py)

Sparse Zarr stores may legitimately use fill values. These results depend on a known object inventory. They do not show that the public data are missing files, that other readers behave this way or that researchers trained on an incomplete copy.

**Check coordinates separately.** The comparison uses stored raster indices. The PHerc0009B headers record a row and column offset of (−38.351, −44.944). [Villa’s transfer code](https://github.com/ScrollPrize/villa/blob/bfef6abe073510ee8b595da390ed1d639316abc8/vesuvius/src/vesuvius/tifxyz_label_transfer/transfer.py#L385-L404) treats this as an input to sampling the source annotation. Applying it again to the republished raster risks shifting labels twice. [Use the stored indices for this replay](NINE_LABELS.md). The producer recorded a modified build, so its exact behavior and the physical alignment remain unverified. Keep the [recorded offsets](canvas_pairs.json) and check the catalog for warnings, including the suspected mesh disagreement for `20251223230000`. The display uses the mean of planes 46–62, clipped to 50–180, with coverage counts in 2 × 2 cells. Green represents existing annotations. No new ink is claimed.

**Did it help you open a pair, catch a missing file or find a failure?** [Report the public segment ID and the first result or error](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). Reports are public. Omit private paths and data.

## Alternate download

If a direct link gives an error, the following optional Python 3 snippet requests the same viewer from GitHub's public Git blob API. For the ZIP, change the first line inside the script to `name = "open-pair.zip"`. It checks the length and SHA-256 before saving and leaves existing files alone. Run in Bash or Zsh. The API may rate-limit anonymous requests.

```sh
python3 -I - <<'PY'
name = "open.html"
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

files = {
    "open.html": (2172566, "612156ee299b4269e320eb2977375a6ed51c94b6",
        "a400a9146265d12de42c17be75b42f84712b6f287ed2a276bde92b8a6dc22741"),
    "open-pair.zip": (2614848, "a537fef7caac9e6eb0379831aea9af58a6f3e1d5",
        "a99252b20f9965764eaaa9fcfa28ee8c1fc133ab13eccdc3ad8edece1ec19bb6"),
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

Vesuvius Challenge and contributors supplied the renders, annotations and metadata. Derived images, masks and measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [credits](DATA.md) and [MIT code license](LICENSE). OpenAI Codex agents implemented and tested the examples.
