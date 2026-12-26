# Rebuild the PHerc0500P2 maps

[Full result](FRAGMENT.md) · [One-field CPU example](FRAGMENT_EXAMPLE.md) · [Scoring details](FRAGMENT_SCORES.md) · [Explorer](FRAGMENT_VIEW.md)

Start with the one-field example to check your setup. If you only need to verify the comparisons, use `python fragment_eval.py` with the [core dependencies](requirements.txt). Run it from the complete checkout. The included TIFFs, prior scores, field plan and mask archives supply the inputs.

## 1. Build the complete parent stack

Run from the repository root on Linux. The following blocks use a single Bash session. Reserve 5 GiB of working space beyond the repository, Python environments and package caches. A machine with 8 GiB of free RAM gives the reconstruction and plots room to work. Use a new output directory.

```bash
set -euo pipefail
LAB="$(mktemp -d)"
echo "Working directory $LAB"
uv venv --python 3.14 "$LAB/core"
PY="$LAB/core/bin/python"
uv pip install --python "$PY" -r requirements.txt
"$PY" fragment_source.py --cache "$LAB/source" --out "$LAB/ct.npy" --fetch
```

The [source ledger](results/fragment/source.json) pins the exact 943 stored tiles of the [level-2 surface volume](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718.zarr/2/.zarray). A complete anonymous bucket listing before and after retrieval established which objects were present. A second listing with different page sizes and an independent download gave the same set, hashes and pooled input. The 943 tiles occupy 1,823,113,216 bytes. The original Zarr array specifies zero fill for its other 429 tile addresses. Missing or corrupt **listed** data stop the run.

The builder retains source planes 17 through 100 inclusive. Each group of four consecutive depth samples is averaged and rounded to the nearest even integer at exact halves. Clipping the last tile row and column to 46 and 14 pixels preserves the 6,190 × 3,470 parent frame. The output contains 21 planes of unsigned bytes. A location has signal if any of planes 2 through 18 is nonzero. `center.tif` shows plane 10. The pooled pixel pitch and depth spacing are both 8.86 µm.

Omit `--fetch` to work entirely from cache. If interrupted, use the same cache and a fresh `--out`. The converter writes a new NumPy file only after the full validated assembly. `--jobs 1` reduces concurrent requests.

## 2. Compute both score maps

We used Python 3.12 and deterministic float32 operations in PyTorch 2.6.0, with NumPy 2.5.5. Use a separate environment for this step. Choose **one** device below. The CPU example uses a single thread and may take hours on a full surface.

```bash
uv venv --python 3.12 "$LAB/model"
NET="$LAB/model/bin/python"
uv pip install --python "$NET" numpy==2.5.5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export INK_REFERENCE_CHECKPOINT="$LAB/step-075000.pth"
```

If the file is already available, set `INK_REFERENCE_CHECKPOINT` to the local copy. Otherwise retrieve the pinned [9 µm detector](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) once. Keep the checkpoint private.

```bash
curl --fail --location --output "$INK_REFERENCE_CHECKPOINT" \
  https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $INK_REFERENCE_CHECKPOINT" | sha256sum --check
```

For CPU inference run this block.

```bash
uv pip install --python "$NET" torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
"$NET" fragment_score.py --ct "$LAB/ct.npy" --scores "$LAB/scores"
```

For the reference GPU settings use this block instead. We used a GeForce RTX 3060 Ti with the CUDA 12.4 PyTorch wheel. If you have limited GPU memory, choose a smaller batch or use the CPU.

```bash
uv pip install --python "$NET" torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$NET" fragment_score.py --ct "$LAB/ct.npy" --scores "$LAB/scores" \
  --device cuda --batch-size 4 --delay 0.11
```

The [scorer](fragment_score.py) reads numeric weight records via [the pinned model reader](ink_reference.py) without unpickling the original checkpoint. The input stack is memory-mapped. The model uses normalizations computed on each patch, including zeros. XY views are aligned back to the parent before applying sigmoid and averaging probabilities. Mirror uses IDs 0, 5, 4, 1 in the [view convention](sweep_views.py). Full uses IDs 0 through 7. Both reuse the same forward passes.

Each nonblank 128 × 128 window needs eight evaluations to produce both results. The parent lattice steps by 64. Its last starts are row 6062 and column 3342 to cover the exact boundary. A patch can supply useful context even if only a small part of it has CT. Skipping only wholly blank patches leaves **3,748 of 5,184 windows**, or 29,984 evaluations. Overlap weights are the peak-normalized outer product of nonperiodic Hann windows with a floor of 0.001.

Each completed batch is saved with its coordinates, input digest and output digest. To resume a trusted local run, use the same arguments, device and software. Delay can change. A completed batch is reused only after the input, shape, range and hash checks pass. Keep a single writer per directory. If a cached result fails checks, preserve it for diagnosis and use a new output directory. No annotations enter the model run.

## 3. Export and inspect the results

```bash
"$PY" fragment_maps.py --ct "$LAB/ct.npy" --scores "$LAB/scores" --out "$LAB/local"
"$PY" fragment_eval.py --ct "$LAB/ct.npy" --maps "$LAB/local" --out "$LAB/local-grades.json"
"$PY" fragment_figure.py --verify
"$PY" fragment_example.py --ct "$LAB/ct.npy" --verify
"$PY" fragment_view.py --verify
```

The two score TIFFs use unsigned bytes obtained by multiplying the final float32 scores by 255 and truncating. Invalid positions are stored as zero. Use `valid.tif` to distinguish these from low scores. `coverage.tif` counts the actual contributing windows. The exporter compares decoded arrays with the public TIFFs and writes `comparison.json` with each maximum byte difference and the number exceeding one level. Use `--verify` in place of `--out "$LAB/local"` for an exact pixel check. Changing hardware, kernels or batch shape can change low-order bits and cross a byte threshold.

The last three commands check the published figures, example and explorer. Use the pinned [DejaVu fonts](bridge_figure.py) for the figures. These checks do not change the published files.

## Provenance

This is a full-surface application of the previously tested detector. The original 842 windows were available from the earlier comparison. We verified their input hashes and retained the aligned logits, then evaluated the other 2,906 windows. Regrouping 272 windows into the full-surface batches changed some intermediate means by at most 0.00000027. Recomputing the affected batches and blending again left every final TIFF byte unchanged. The public scorer can compute all 3,748 directly from the official CT. It needs no earlier prediction cache. See the [result and verification limits](FRAGMENT.md).

Credit the [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite), the detector authors and the contributors in [DATA.md](DATA.md). CT derivatives, score maps and displays use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code is [MIT licensed](LICENSE). OpenAI Codex agents built and checked the workflow.
