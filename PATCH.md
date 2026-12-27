# Check and repair one image and label crop

[Download the 2.92 MB kit](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.38.0/results/mirror/patch-kit.zip) · [Save just the offline picker](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.38.0/results/mirror/choose.html) · [Alternate download](#alternate-download)

A missing tile can turn half a crop black while Villa reports the whole rectangle as valid. Check the files **before** training or measuring a patch. The kit works with 16 historical renders for the September 18, 2026 annotation release. You can try one patch without cloning the repository, building Villa or downloading a whole segment.

![In a deliberately incomplete PHerc0009B mirror, one missing tile turns 6,642 positions black. The repair restores all 109 image layers.](results/mirror/preview.png)

## Try one patch

Extract the kit, open a terminal in its directory and use Python 3.10 or later. Use new output names. The first command previews the cost offline. The second downloads 33 objects totaling **7,406,426 bytes** from public S3. The last rechecks your copy offline.

```sh
python3 paired_patch.py
python3 paired_patch.py --fetch --out trial
python3 paired_patch.py --mirror trial --receipt trial/patch.json
```

Expect `33 verified` on segment `20250919125754`. The output includes a directory named `PHerc0009B` and a receipt written last. **Read only the verified crop.** The directory is a partial mirror. A reader can silently fill other regions with zeros.

## Use your own coordinates

Open `results/mirror/choose.html` from the kit, or save the standalone HTML and open it in a browser. Select a segment, tap the tile map or enter a rectangle, then choose an action and copy the command. The page runs locally. It shows file coverage and byte counts. It has no access to your files.

Positions are zero-based **row, column, height, width** on the historical level-2 image. Each side can be 1–512 pixels. The tool uses every depth layer. [Check which render the labels target](OPEN_PAIR.md#use-your-catalog) before transferring coordinates from a newer image.

```sh
python3 paired_patch.py --list
python3 paired_patch.py --segment 20250919125754 --window 5423 3153 97 129 --json
```

For the following examples, `mirror` and `second-copy` are directories above the sample folders. The commands use the example rectangle. For a different rectangle, append the same `--segment` and `--window` to each command.

| Goal | Command |
| --- | --- |
| Inspect a local copy without network access | `python3 paired_patch.py --mirror mirror` |
| Request any missing checksum headers | `python3 paired_patch.py --mirror mirror --online` |
| Take missing or damaged files from another copy | `python3 paired_patch.py --mirror mirror --donor second-copy --out local-copy` |
| Download only the files that fail verification | `python3 paired_patch.py --mirror mirror --fetch --out fixed` |

Both input directories stay unchanged. Choose a new destination outside both of them. Add `--online` to the donor command when the tool asks for a checksum. Use `--receipt` only with **your own trusted, complete** `patch.json` for this exact version and rectangle. Keep it separately if the mirror may become damaged. A receipt from an untrusted source cannot authenticate the data.

- **Needs checksum** means no image digest is available offline. `--online` permits public HEAD requests. `--fetch` also permits payload downloads. ETags identify versions. Integrity checks use a pinned SHA-256 or S3 full-object CRC64/NVME. CRC checks accidental damage and is not a signature.
- **Unlisted** stops the whole plan before any request. The December 27 UTC snapshot lists 58,684 of 66,933 possible image tiles. Choose another region for any of the 8,249 gaps. A listing cannot guarantee future downloads, and a gap alone cannot establish what the pixels should be.
- **Incomplete** means the crop is unsafe to read. Check the reported keys, source version and permissions. A missing outer label shard is different from an explicitly empty entry inside an intact shard.

## Read the arrays

Use the extracted kit and [uv](https://docs.astral.sh/uv/) for a separate Python environment. The first run can download packages. This reads the verified example, saves `decoded/patch.npz` and prints counts.

```sh
uv run --python 3.14 --with-requirements requirements.txt paired_patch.py --mirror trial --decode direct --out decoded
```

Expect `image` with shape `(109, 97, 129)` and 11,937 nonzero entries in `label`. The example also includes `supervision` and `validation`. Six of the 16 segments have supervision only. To read the same crop in a Python workflow with these packages installed, run from the extracted directory.

```python
from paired_patch import read_patch

data = read_patch("trial", "20250919125754", (5423, 3153, 97, 129),
                  receipt="trial/patch.json")
print(data["image"].shape, data["label"].astype(bool).sum())
```

With the [Villa CPU reader](READER_INSTALL.md) and kit dependencies installed together, `--decode villa` uses the native reader. `--decode compare` requires exact agreement with a separate decoder. The second command below deliberately damages temporary copies and checks the restoration. Add `--fetch` to that command to repeat the public repair as well.

```sh
python paired_patch.py --mirror trial --decode compare
python patch_example.py --mirror trial
```

## What failed and what came back

The [repair example](results/mirror/repair.json) spans four image tiles, three level-zero annotation shards and 26 metadata files. With one image tile withheld, a native read returned zeros at 6,642 of 12,513 positions across all 109 layers. The validity check still passed everywhere. We then altered a byte in a label file without changing its size. Verification caught both problems before decoding that copy.

The tool reused 31 files and replaced two. A second mirror restored the exact arrays with no download. Using S3 took **1,890,402 payload bytes**, 74.5% less than fetching the crop again. That comparison excludes headers, retries, software and the kit.

The [larger replay](results/mirror/trial.json) uses 48 overlapping windows crossing tile boundaries and seven controls from previously examined PHerc0009B data. In two fixtures the verifier stopped all 63 single-file omissions and accepted all 63 restorations. Withholding the label shard in one fixture hid all 11,937 marks. In an empty fixture the omission made no visible difference. A separate check used real descriptors and **synthetic pixels** for all 16 layouts. These are software checks. The windows overlap, and agreement cannot establish physical ink placement, label accuracy or a new reading.

To reproduce that replay from the full tagged repository, use the same reader environment. A cold cache requires 139,591,922 payload bytes for the earlier fields, plus header requests for the synthetic layouts.

```sh
python historical_crop.py --cache fields --all --fetch --check
python mirror_trial.py --cache fields --headers desk --fetch-headers
```

To audit the [listing](results/mirror/listing.json), run `python3 mirror_list.py --output snapshot --fetch` then `python3 mirror_index.py snapshot` from the full repository. This requests listing pages, descriptors and checksums, with no image or annotation payloads. Source changes can stop reproduction. Retain the snapshot for offline replay by dropping `--fetch`.

If an oversized PHerc0343P volume object is the problem, see [seven verified block recoveries](RANGE_RECOVERY.md). The kit includes that example too.

[Report a success or a failure](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md). A public segment ID, rectangle, step and outcome are enough to start. Leave out local paths, credentials and private data. No automatic usage reports are sent.

## Alternate download

If a direct link gives an error, the following optional Python 3 snippet requests the same viewer from GitHub's public Git blob API. For the ZIP, change the first line inside the script to `name = "patch-kit.zip"`. It checks the length and SHA-256 before saving and leaves existing files alone. Run in Bash or Zsh. The API may rate-limit anonymous requests.

```sh
python3 -I - <<'PY'
name = "choose.html"
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

files = {
    "choose.html": (496471, "e2cdbfef3c7b0e1bbaff940f10ff4afe6eab23b3",
        "97982f9d0837a62a0426ecdce9fcb6088bff2f5519cf1c902cfb541f302c9990"),
    "patch-kit.zip": (2918126, "37e6632240184b2dceac846205205a48508ac300",
        "231010a4d45b8a6db9d8a437d278a0ecbec2131d5aa8bd096ca56baf02497e23"),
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
