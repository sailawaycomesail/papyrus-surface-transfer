# Test two scroll surfaces on a CPU

This example uses a 512 × 512 crop from PHerc1667 w023 and all 401,932 selected positions of w028. The crop was chosen to include a known close pair. **It is a stress test.** It overstates how often the full training surface approaches this reserve. There are no ink classes, CT images or learned weights in this kit.

Unzip `mask-kit.zip` into a new folder. In that folder, use the following Bash commands with Python 3.14. The dependency install needs a network connection unless cached. The checks and mask generation work offline.

```bash
sha256sum --check --quiet SHA256SUMS
python3.14 -m venv .venv
PY=.venv/bin/python
"$PY" -m pip install -r requirements.txt
"$PY" -m unittest test_surface_distance
"$PY" surface_distance.py train.json reserve.json center --radius-um 100 --villa
"$PY" surface_distance.py train.json reserve.json fixed --radius-um 100 --window 128 --step 64
```

The first command that runs `surface_distance.py` keeps 151,917 of the 168,160 candidate training positions. It excludes 16,243. The closest pair is 56.95 µm apart under the nominal surface projection. Compare `center/report.json` to the `center` record in `sample.json`. Check the `status_sha256` value for the decoded one-byte map.

Open `center/status.tif` in a grayscale image viewer with the display range set to 0–4. Zero is outside training support. One means retained, two means near, three means unresolved geometry and four means both near and unresolved. The binary `retained.tif` uses 0 and 1. The new `center/supervision_mask.zarr` uses the original w023 canvas. Only this crop can contain nonzero data. Keep it separate from your own supervision.

**The second run keeps zero positions.** In this deliberately chosen crop every label can touch a close location through some 128 × 128 window on the 64-step grid. This empty mask is unsuitable for training. The [full example](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.17.0/DISTANCE.md) preserves over five million positions.

To try your own masks, adapt `train.json` and `reserve.json`. Only use compatible grids from the same registered scan. Volume names alone cannot prove alignment. The window rule covers nominal surface centers. It omits depth, interpolation support in the volume, data augmentation and coordinate uncertainty. A close pair may belong to two different sheets.

Data from the Vesuvius Challenge, PHerc1667 scan 20251217075048, September support and TIFXYZ crops. See [input hashes](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.17.0/results/clearance/audit/sources.json) and [credits](DATA.md). Data and derivatives are CC BY-NC 4.0. Original code and prose are MIT. OpenAI Codex agents prepared and tested this example. It has no independent human verification or endorsement.
