# Public ink detector for fixed CT patches

This experiment uses one [Vesuvius Challenge 9 µm hybrid checkpoint](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1), seed 42 at step 75,000. The [model card](https://huggingface.co/scrollprize/ink_9um/blob/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/README.md) lists MIT and describes a local 3D feature extractor followed by a 2D U-Net. The model saw PHerc0139 during training. Its [public dataset description](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md) identifies the w016 mask as an online validation case. A separate annotation mask cannot establish an unseen scroll, unseen image context or independence from checkpoint selection.

## Local reproduction

The repository does not redistribute the weights. Download the [pinned file](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) into a private cache. It is 138,360,039 bytes. In a CPU environment with NumPy and PyTorch, set `INK_REFERENCE_CHECKPOINT` to its absolute path and run the checks from the project directory.

```sh
export INK_REFERENCE_CHECKPOINT=/absolute/path/to/step-075000.pth
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab  $INK_REFERENCE_CHECKPOINT" | sha256sum --check
python -m unittest -v test_ink_reference
```

[ink_reference.py](ink_reference.py) checks the exact file and [layout.json](layout.json) digests before reading the 264 numeric ZIP members. The layout records the names and shapes of the distinct float32 tensors in storage order. It was established by static inspection of the pinned metadata. Runtime loading reads little-endian numeric blocks directly and never deserializes the pickle or imports remote model code. Only this checkpoint is supported.

```python
import os
from ink_reference import pool109, score

# level2 is a uint8 array with shape [109, 128, 128].
patch = pool109(level2)
logits = score(patch, checkpoint=os.environ["INK_REFERENCE_CHECKPOINT"])
```

The scoring function also accepts a batch of shape `[N,21,128,128]` and returns `[N,128,128]`. Explicitly pass the private checkpoint path. The default path for local development is `checkpoint.private` beside the module.

## Image and score conventions

1. **XY sampling.** Use the published surface volume at XY pyramid level 2. Villa's [renderer](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp#L650-L651) preserves Z and halves Y and X at each level. Its [pyramid options](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/include/vc_reader/zarr_write.hpp#L254-L260) default to [block means with integer ties rounded to even](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/zarr/pyramid.cpp#L33-L72). Two successive 2 × 2 averages can differ from a single rounded 4 × 4 average. This describes the pinned implementation. The reference takes level 2 as input. Individual historical files may use a different writer.
2. **Depth.** Following [the 9 µm preparation script](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/preprocessing/prepare_9um_isotropic_input.py#L69-L112), `pool109` takes zero-based planes `[13:97]`, forms 21 consecutive four-plane float32 means and rounds each to uint8 with ties to even. Plane 10 averages original planes 53–56, centred on 54.5. [Flat inference](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L205-L265) centre-crops to 17 planes, here `[2:19]` of 21, corresponding to source planes `[21:89]`. A 21-plane render at the intended pitch goes straight to `score`.
3. **Normalization.** Apply [robust normalization](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/data/normalization.py#L17-L38) jointly to the 17 × 128 × 128 crop, including zeros. Clip at linear percentiles 1 and 99, subtract the clipped median and divide by 1.4826 times the median absolute deviation. [Villa's fallback order](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/transforms/cpu/normalization.hpp#L17-L24) for scales below 0.000001 is raw population standard deviation, half the clipped span, then one.
4. **Prediction.** The [depth stem](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/models/hybrid_3d2d.py#L8-L47) concatenates an attention-weighted depth sum with a depth maximum. Six residual encoder stages and five decoder stages produce one logit per pixel. The study uses the same eight XY rotations and reflections for each input, with no Z reversal. Undo each transform, average logits in float64 and return float32. Larger values mean a stronger response. They are uncalibrated. The study leaves AP and AUROC undefined for single-class or unsupervised panels.

## Scope of the check

The model runs on isolated 128 × 128 patches. Villa's [flat inference tool](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L1679-L1714) normally overlaps windows by half and blends predictions. Its optional [mirror augmentation averages sigmoid probabilities](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/inference/infer.py#L679-L744). This study retains unstitched, unquantized logit maps. An all-zero central crop produces an all-NaN map to flag unavailable evidence. Set `d4=False` for one forward pass.

The [tests](test_ink_reference.py) check depth phase, rounding, robust normalization, missing signal, spatial inversions and file identity. The optional checkpoint test uses a separately assembled PyTorch module, independently indexed parameters, a second normalization routine and a distinct enumeration of the eight symmetries. On one deterministic synthetic stack under PyTorch 2.6.0+cpu, both plain and averaged logits agreed exactly. Both implementations share the same weights. No upstream model code was executed, and this comparison does not establish equivalence to a complete Villa TIFF run or verify ink on papyrus.

Credit for the architecture and checkpoint belongs to the [Vesuvius Challenge and Villa contributors](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/LICENSE). Original reference code is MIT. The [research data and derived imagery](DATA.md) retain their separate CC BY-NC 4.0 terms.
