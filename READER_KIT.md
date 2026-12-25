# Papyrus CT crop kit · v2.7.0

[Save the small offline reader](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.7.0/results/reader/pocket.html) and open the HTML file locally for a 21-plane example from each scroll. No installation is needed for that page.

This Python kit includes two transferred surface grids, five saved score maps, one CT plane per saved map and tools to make your own reader. It omits full scans, checkpoint weights and label masks. Use the [full release](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.7.0) for the research checks and the other commands in the shared modules.

## Extract a saved region offline

Unzip the kit in an empty directory and enter it. The commands below assume Linux x86-64 and `uv`. Environment setup needs network access unless the packages are already cached. After installation the two exports run offline.

```sh
sha256sum -c SHA256SUMS
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
. .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python continuous.py w016 960 1600 ../saved-a --published
python continuous.py 46527 640 896 ../saved-b --published --size 256 256
```

Open `review.html` in each output folder. A saved rectangle must fit inside a single [published field](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.7.0/CONTINUOUS.md#export-a-rectangle). Find all five origins and sizes in `results/continuous/index.json`. Use a new output path each time.

## Sample another location with a CPU

Obtain the [pinned checkpoint and verify its digest](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.7.0/CROSS_MODEL.md#local-reproduction). Set `INK_REFERENCE_CHECKPOINT` to the absolute path of that 138,360,039-byte file. The sampler requests missing CT ranges from the public collection and caches them locally. It needs no GPU or original annotations.

```sh
uv venv --python 3.12 .ink-env
uv pip install --python .ink-env/bin/python numpy==2.5.5
uv pip install --python .ink-env/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export SCROLL_CACHE="$HOME/.cache/papyrus-ct"
python continuous.py 46527 1920 640 ../edge-map --size 128 128 --context \
    --checkpoint "$INK_REFERENCE_CHECKPOINT" --python "$PWD/.ink-env/bin/python"
python reader.py --from-export ../edge-map --output ../edge.html
```

Open `edge.html` locally. The sample has 9,845 supported centers and 6,539 gaps. The reader needs the 21 planes retained by `--context`. Saved exports using `--published` carry only plane 10, so use their own `review.html`.

For another crop, supply the case, zero-based top row and left column, then a destination and `--size HEIGHT WIDTH`. Each side can be 1 to 1,024 pixels. The pooled canvases are 7,020 × 7,220 for PHerc0139 `w016` and 2,130 × 3,455 for PHerc0814 `46527`, in rows × columns. The crop must fit inside the canvas and include supported predictions. Check `support.tif` for available centers (255). The XYZ channels give surface coordinates in December voxels. Detector responses are uncalibrated and cannot confirm writing.

## Credits and terms

Vesuvius Challenge contributors supplied the scans and segmentations. This project remapped the surfaces, resampled CT and applied the ScrollPrize 9 µm hybrid model using the [documented procedure](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.7.0/CONTINUOUS_METHODS.md). OpenAI Codex agents performed the research and implementation. See `LICENSE` for MIT software terms. Data and derived research artifacts are CC BY-NC 4.0. Preserve `DATA.md` with redistributed outputs. Its relative links refer to the [full data credits and sources](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.7.0/DATA.md).
