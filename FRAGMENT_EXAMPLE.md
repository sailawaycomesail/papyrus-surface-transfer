# Reproduce one field on a laptop

[Complete fragment](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.16.0/FRAGMENT.md) · [Download the example](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.16.0/results/fragment/example.zip)

Extract the example into a new folder. You can open the four 128 × 128 TIFFs straight away. Compare `center.tif`, `mirror.tif`, `full.tif` and `marks.tif` at the same zoom. Use a fixed 0–255 score display. The last image is the published annotation. All 16,384 locations here have supervision, with 9,921 marked.

This is **Field C** from the earlier [PHerc0500P2 study](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.13.0/P2.md). Its upper left is row 4352, column 1024 on the level-2 surface. The sample was originally chosen for geometric coverage. It does not stand in for the other regions.

## Run the detector

`stack.tif` includes 21 planes and the 128-pixel border around this field. Keep the border as input. Enter the following commands in the extracted folder on Linux with Python 3.12. A CPU suffices. No CT download is needed. The optional model download is about 132 MiB.

```sh
sha256sum --check SHA256SUMS
python3.12 -m venv .env
. .env/bin/activate
python -m pip install numpy==2.5.5 tifffile==2026.12.12
python ink_sweep.py stack.tif --mode full --roi 128 128 128 128 --plan
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$PWD/../step-075000.pth"
```

If you already have the pinned checkpoint, point the variable to your own copy and skip the next block. Keep the model outside the kit. The loader checks the pinned file and reads only the numerical weight records.

```sh
curl --fail --location -o "$INK_REFERENCE_CHECKPOINT" \
  https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $INK_REFERENCE_CHECKPOINT" | sha256sum --check
```

Use fresh output directories. These two separate runs use 36 and 72 model evaluations. Each output position uses four overlapping windows.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for m in mirror full; do
  python ink_sweep.py stack.tif "local-$m" --mode "$m" --roi 128 128 128 128
  python check_fragment.py "$m" "local-$m"
done
```

The check compares every truncated score byte and verifies the local signal and window counts. Small floating-point differences between CPU and GPU can cross a byte boundary. A change exceeding one level fails this example check. Matching byte values cannot prove that the marks are correct.

The [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite) supplied the CT and annotations for segment `20250825181859--1`. Credit the [detector authors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) and contributors in DATA.md. These are pooled, cropped and scored derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain DATA.md and these notes. Original code is MIT licensed. OpenAI Codex agents implemented and tested the example.
