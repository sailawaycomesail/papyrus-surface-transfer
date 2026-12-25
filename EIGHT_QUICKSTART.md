# Inspect a transferred sheet on PHerc0841

This kit is a small subset of the [full project](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.11.0). It contains the original project files needed to run two commands, `eight_patch.py` and `eight_region.py`. Other research scripts in the folder are dependencies. Their separate studies and datasets are in the full release.

## Open one example without Python

1. Extract `results/eight/examples.zip`. Each of the three directories is the first study field from a different surface. Open `stack.tif` as a 21-plane stack. Start on the eleventh plane.
2. Open `valid.tif`. Black excludes positions where sampling could fold over itself. Keep this mask with the stack. A dark voxel alone says nothing about coverage.
3. Look up the zero surface in the local TIFXYZ folder and the direction in `normal.tif`. The eleventh plane is 1.2015 µm along that direction. See `map.json` for signed depths. For the entire surface, extract `results/eight/grids.zip` and open the matching TIFXYZ on PHerc0841 volume `20250821151531` in Villa. These grids use the original fine UV addresses, before the later t2 remapping. The grids alone do not encode adjusted directions.

## Export a different field

Start in the unzipped project directory. The tested setup uses Linux x86-64 and Python 3.14. No GPU or scan credentials are needed. Use an isolated environment. If you have uv, run these commands.

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
. .venv/bin/activate
export SCROLL_CACHE="$PWD/../pherc0841-cache"
python eight_patch.py --verify-examples
python eight_patch.py 20260220213127 640 3328 --check
python eight_patch.py 20260220213127 640 3328 ../my-field --fetch
```

The geometry check is offline. The last command fetches only the required public donor blocks and headers. Use `--cache-only` for offline replay and choose a fresh output folder each time. Missing control points and extrapolated fine geometry are rejected by default. The position is a zero-based **row, column** on the historical level-2 canvas. Use the full segment ID, including leading digits.

## Follow the model back to the CT

Use this optional step for an interior rectangle of 1–256 rows and columns. It needs the [public ScrollPrize checkpoint](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth). Review the [model card](https://huggingface.co/scrollprize/ink_9um) and save the file outside the project. The program checks the SHA-256 digest before reading tensors. The weights are separate. Use a second Python environment for the CPU model.

```sh
python eight_region.py 20260220213127 640 3328 128 256 --check
uv venv --python 3.12 .cpu
uv pip install --python .cpu/bin/python numpy==2.5.5
uv pip install --python .cpu/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT=/absolute/path/to/step-075000.pth
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python eight_region.py 20260220213127 640 3328 128 256 ../my-crop --fetch --python .cpu/bin/python
```

The last four numbers give row, column, height and width. This example spans two adjacent fields. Open `ink.tif`, then compare `isolated.tif` and `score.tif` on the same 0–1 scale. At an accepted position, `coverage.tif` is four. A high `spread.tif` value warns that the response changes across the four windows. It is a weighted standard deviation, with no probability calibration. For a point worth inspecting, follow `xyz.tif` and `normal.tif` into the donor volume. Add the top-left address to local row and column to find the same point in the published UV canvas.

The exporter keeps a global stride of 64. It requires a complete surrounding set of 128-square parent fields with supported halos. Near a gap, use `eight_patch.py` to inspect a single field. The study also includes boundary cases with fewer than four windows. Those use every available complete context inside its fixed footprint. The crop tool can see extra neighbors outside that footprint.

**Use and credits.** These detector responses are for inspection. They do not confirm ink, identify a sheet or transcribe text. The Vesuvius Challenge data and derivatives are CC BY-NC 4.0. Retain [DATA.md](DATA.md) and the archive credits. Project code is MIT. OpenAI Codex agents carried out the research, implementation and automated tests.
