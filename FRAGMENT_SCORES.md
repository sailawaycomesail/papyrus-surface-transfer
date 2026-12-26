# Regrade the PHerc0500P2 TIFFs

[All results](results/fragment/metrics.json) · [Earlier scores](results/fragment/prior.npz) · [Original masks](P2_LABELS.md) · [Regrader](fragment_eval.py)

Run these commands at the release root with the [standard dependencies](requirements.txt). The complete grade works offline without PyTorch, weights or a separate CT or label cache.

```sh
python fragment_eval.py
python -m unittest -v test_fragment_eval
```

The first command verifies SHA-256 hashes and recomputes the published report. It uses the [original field plan](results/p2/plan.json), marks and masks from [the earlier downloads](results/p2/), the earlier byte scores and the [five new TIFFs](results/fragment/).

## Read the comparison

Each table delta is **eight views minus four mirror views**. The four area rows partition the matched mask. The earlier maps used 842 complete windows within the 248 retained fields. The new maps extend the lattice across the parent canvas. Both score sets use the same byte conversion, truncating the float32 product of the score and 255. Converting to bytes introduces ties, so the earlier grades here can differ from [v2.14.0 float scores](results/w029/previous.json).

| Population | Eligible | Marked | Earlier Δ AP | Mirror AP | Eight-view AP | New Δ AP | New Δ AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched | 2,809,338 | 597,955 | +0.01799 | 0.76200 | 0.77937 | +0.01737 | +0.00911 |
| Area 1 | 1,188,647 | 253,870 | +0.00314 | 0.69838 | 0.70055 | +0.00217 | +0.00639 |
| Area 2 | 268,743 | 40,364 | −0.00458 | 0.65901 | 0.65401 | −0.00500 | +0.01310 |
| Area 3 | 1,193,903 | 257,320 | +0.01746 | 0.85508 | 0.87251 | +0.01743 | +0.00541 |
| Area 4 | 158,045 | 46,401 | +0.09704 | 0.62481 | 0.71992 | +0.09511 | +0.03628 |
| All fine | 2,830,770 | 602,587 | +0.01799 | 0.76302 | 0.78039 | +0.01737 | +0.00908 |
| Additional fine | 21,432 | 4,632 | +0.01780 | 0.88193 | 0.89881 | +0.01688 | +0.00597 |

**Eight views raised average precision (AP) in 72 of 119 mixed fields and lowered it in 47.** The other 129 fields each contained at most one class on the matched mask. In Area 2, AP fell even as AUROC rose. Area 4 had the largest AP gain. Extending the window layout itself raised pooled matched AP by 0.00044 for mirrors and lowered it by 0.00018 for eight views.

- **Matched** is the primary comparison. It retains the original intersection of valid fine, mid, point and coarse positions under supervision. Area numbers follow the [four connected regions](P2_LABELS.md) of supervision within validation, before excluding any positions. Their bounding boxes can overlap.
- **All fine** includes every supervised center in validation with fine signal. The extra 21,432 centers include 4,632 marks. They already had earlier fine scores. `fine_only` grades them separately. The same eligible centers enter both runs.
- Each `areas` list keeps the original order. `fields` uses the original zero-based row and column origins. `within` counts exact wins, ties and losses over fields with both classes. `within_context` compares the two window layouts separately for each method. Empty or single-class grades are null.
- `prior` holds earlier field scores. `native` identifies the TIFFs at their native byte precision, produced by the [project scorer](fragment_score.py). `native_minus_prior` gives the change under the new layout.

AP weights precision at the end of each score tie by its share of positive marks. AUROC credits half of tied positive-negative pairs. A direct calculation from 256 byte bins checks every [rank calculation](p2_rank.py). Across 2,024 numeric checks the largest absolute difference was 0. A further 2,064 checks confirmed null scores.

## Check the window change

A center has signal if any CT plane from 2 through 18 is nonzero. Zero scores can be valid. The 248 fields contain 4,055,040 signal centers and 8,192 without signal in both runs. The full 6,190 × 3,470 canvas contains 14,024,871 signal centers. Additional unannotated areas do not contribute to AP or AUROC.

The evaluator independently counts 128-square windows at stride 64, adding the last legal origin on each axis at row 6062 and column 3342. All 842 earlier origins remain. Of 5,184 windows, 3,748 contain signal. Eight views cost 29,984 model views versus 14,992 for mirrors alone. The run shares the original, row flip, column flip and both flips between the two outputs. The eight-view score also includes quarter-turned versions of all four.

Of the matched centers, 249,142 gain overlapping windows. In the new layout 2,375 matched centers near the left edge have two windows and the other 2,806,963 have four. `same_context` grades centers with an unchanged set of contributing windows. `added_context` grades centers that gained windows. `changes` also compares byte values outside supervision. Both methods matched their earlier bytes exactly at all 2,854,912 signal locations with unchanged context.

## Check a local replay

Supply all five TIFFs together. Each must be an upright single-page grayscale byte image with 128-square LZW tiles and the original dimensions. The center, validity and coverage pixels must match exactly.

```sh
python fragment_eval.py --maps ../replay --out ../grades.json
python fragment_eval.py --maps ../replay
```

The first command records alternate scores and differences from the published bytes across the entire canvas in `files` under `vs_published`. The second requires identical decoded pixels and grades.

These optional checks use local source files. Add `--fetch` with `--labels` only to fill missing [annotation objects](P2_LABELS.md) from the official collection.

```sh
python fragment_eval.py --labels ../labels --ct ../ct.npy
python fragment_eval.py --predictions ../previous
python fragment_eval.py --predictions ../previous --pack-prior ../new-prior.npz
```

The CT check verifies the 21-plane parent array and the combined hash of all 211 earlier input batch digests. The prediction check uses `fine.npz` from the [earlier replay](W029_METHODS.md) and checks its scores, geometry, pooled and regional ranks before comparing bytes. To reproduce the exact floating-point hashes, use the recorded CUDA configuration and batch size four. Repacking also checks the compressed archive hash, which can depend on the deflate library.

## Scope and credit

This retrospective comparison reuses annotations from one fragment. Earlier outcomes were known, the model’s exposure is uncertain and neighboring scores are correlated. The grades measure agreement with transferred marks. They cannot establish a new reading or accuracy on an unseen specimen.

Credit the [Vesuvius Challenge data and annotation contributors](https://scrollprize.org/data#how-to-cite) and [ScrollPrize detector authors](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1). Keep [DATA.md](DATA.md) and this change description with redistributed map derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original code uses the [MIT license](LICENSE). OpenAI Codex agents performed the analysis and automated checks.
