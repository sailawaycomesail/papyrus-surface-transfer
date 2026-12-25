# GP Scroll 1 CPU inference

[The ScrollPrize model card](https://huggingface.co/scrollprize/timesformer_GP_scroll1/blob/61b81d31ddb93c89a2b3b00c66769d18bd96ccb2/README.md) credits Youssef Nader and the 2023 Vesuvius Challenge Grand Prize team and lists an MIT license. The [original upload](https://huggingface.co/scrollprize/timesformer_GP_scroll1/commit/edf2a21f0c4d6464573fa7f6777bfaa8a25e3bba) is dated 12 December 2024. Its weight digest matches the later model-card revision. This dates the published tensors. It does not establish the entire training history or the correct preprocessing for a new scan.

Obtain [model.safetensors](https://huggingface.co/scrollprize/timesformer_GP_scroll1/resolve/edf2a21f0c4d6464573fa7f6777bfaa8a25e3bba/model.safetensors) separately. The wrapper checks 151,853,128 bytes and SHA-256 `490a98f9491e1180274ed3a0c0a9c611d73a0109c0e0c0fbba1097562a972488` before decoding any of the 137 float32 tensors. It reads a data-only buffer and caches one verified checkpoint in memory. No model-repository Python or pickle loader runs.

## Local use

The tested runtime was little-endian Linux, Python 3.12, NumPy 2.5.5 and PyTorch 2.6.0+cpu. Only NumPy and Torch are needed for inference. Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before starting Python. Warm synthetic inference took around 0.30 seconds per crop at batch sizes 1–4 on the test CPU.

```python
from earlier_model import score
logits = score(batch, checkpoint)
```

Pass an already preprocessed, finite float32 NumPy array or CPU tensor shaped `[B, 26, 64, 64]` in depth, row, column order. The return value is the corresponding NumPy or Torch type with shape `[B, 4, 4]`. No normalization or sigmoid is applied. Each output comes from the 16-way head on the final classification token.

## Synthetic check

The [published configuration](https://huggingface.co/scrollprize/timesformer_GP_scroll1/blob/61b81d31ddb93c89a2b3b00c66769d18bd96ccb2/config.json) and [wrapper](https://huggingface.co/scrollprize/timesformer_GP_scroll1/blob/61b81d31ddb93c89a2b3b00c66769d18bd96ccb2/timesformer_model.py) specify eight blocks, six heads of width 64 and 16 × 16 patches. The model card names Phil Wang's [TimeSformer implementation](https://pypi.org/project/timesformer-pytorch/0.4.1/). We chose the released 0.4.1 package for comparison. Exact historical package versions are unspecified.

Set `EARLIER_CHECKPOINT` to the local file and run `python -m unittest test_earlier_model`. The [saved reference](earlier_parity.json) uses three synthetic inputs. All 48 logits were bit-identical in the tested environment. Other CPUs can differ in low bits. Tests allow absolute and relative tolerances of 0.00002. The optional comparison loads the reference implementation with a separate NumPy decoder and strict parameter matching.

```sh
python -m pip install --no-deps timesformer-pytorch==0.4.1 einops==0.8.0
python earlier_parity.py "$EARLIER_CHECKPOINT"
```

The published package produces a syntax warning about an unused shift-token branch on Python 3.12. Token shifting is disabled. The consistency check covers tensor loading and inference on synthetic arrays. It does not evaluate ink detection.
