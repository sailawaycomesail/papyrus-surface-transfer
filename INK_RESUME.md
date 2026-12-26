# Resume ink detection after a CT block arrives

**[Inspect five fields offline · 1.74 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/results/resume/inspect.html)** · **[Download the working example · 1.06 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.33.0/results/resume/ink-resume.zip)** · [Use your own stack](#use-your-own-stack)

One missing CT block can change a detector score even when **every measurement at that pixel is present**. On PHerc0814, row 153, column 144, all 17 inputs along the ray were intact. The single-view score was **0.42160** with complete context and **0.62673** after we deliberately filled missing depth samples elsewhere with zeros.

The scorer below waits for missing context, saves complete predictions and reuses them when you rerun. In five small fields we recovered the entire reference map by recalculating **10 of 20 windows**. This is an input and computation check. A score change does not identify ink.

![Five pairs of score maps with changes and the locations that can be reported immediately](results/resume/fields.png)

Save the HTML comparison and open it locally. Pick a field and tap **Largest shift**, **Missing ray** or **Ready ray**. The circles above mark the largest absolute shift on an intact ray in each field. The two score panels share a 0–1 scale. Gold starts at a change of 0.10. The color map shows which rays have complete context. The viewer needs neither model weights nor an internet connection.

## Try the example without a model

Extract the ZIP. Open a terminal beside `ink_resume.py` and run this command with [uv](https://docs.astral.sh/uv/). The first run can download Python, NumPy and tifffile. The supplied PHerc0814 input is a stack of per-depth TIFF pages. The matching mask records which samples survive the simulated omission.

```sh
uv run --python 3.12 --with-requirements requirements.txt ink_resume.py example/partial.tif --valid example/valid.tif --plan
```

Expect two ready and two blocked windows. **303** rays have missing model inputs. Another **20,305** rays are complete but overlap a blocked window. The run can report **5,313 of 25,921** positions immediately. Planning reads the inputs without writing anything. The kit also contains file checksums in `SHA256SUMS` and offline tests.

## Score, restore and compare

The kit does not include model weights. On Linux, download the [publisher's ScrollPrize 9 µm hybrid checkpoint](https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) separately. The pinned file is 138,360,039 bytes, SHA-256 `e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab`. Put it one directory above the extracted files or adjust the path. The scorer uses a local CPU and checks the weights before inference.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
export INK_REFERENCE_CHECKPOINT="$PWD/../step-075000.pth"
python ink_resume.py example/partial.tif first --valid example/valid.tif
python ink_resume.py example/full.tif repaired --valid example/complete.tif --reuse first
python ink_resume.py example/full.tif fresh --valid example/complete.tif
cmp repaired/score.tif fresh/score.tif
```

The second scoring command should report two reused windows, two newly evaluated windows and 25,921 reportable positions. The last command should produce no output on a matching run. The supplied `full.tif` comes from the intact source. The tool cannot reconstruct missing CT from surrounding intensities.

## Use your own stack

- Provide either a [depth_check render directory](ZARR_STRIP.md#use-your-own-zarr-array) with **21 evenly spaced layers in detector order**, or a 21-page uint8 or float32 grayscale TIFF in 0–255 units plus `--valid`. Supply one mask page if the same support applies to every depth, or 21 for per-sample support. Use 0/1 or 0/255 binary masks. Never infer this mask from brightness. For render directories the tool checks the report's two TIFF hashes and layer sequence.
- Verify orientation, offset sign, centering, coordinate frame, spacing near the model's intended 9 µm scale on all axes and intensity conversion yourself. The scorer accepts either direction of evenly spaced offsets. It cannot determine which direction fits your surface. A valid, dark or flat window can still be uninformative. Each side must have at least 128 pixels. The limit is 4,194,304 pixels per layer. Use trusted local inputs.
- Keep the same extent and sampling grid through the repair. Cropping to an island can change window placement. After restoring the original source blocks, render again with the same settings in a new directory. For repeat runs choose fresh output names.

```sh
python ink_resume.py my-partial-render --plan
python ink_resume.py my-partial-render initial
python ink_resume.py my-restored-render updated --reuse initial
```

Open `score.tif` in a TIFF viewer using display limits 0–1. Preserve `valid.tif`. Invalid float values are NaN and may look black. `coverage.tif` counts contributing windows at reported sites. `reason.tif` distinguishes ready (0), no central signal (1), waiting for context (2) and missing a required sample (3). A small gap can cause **zero** reportable scores. Check the blocked origins in `resume.json`. Keep `tiles/` together with that file. Complete tiles can be reused even when no final score is ready.

Use `--reuse` only with your own trusted output on the same machine and environment. Each cached tile must match its row, column, view selection and actual quantized detector inputs. The scorer checks code, runtime, checkpoint and score hashes. A changed input tile is recomputed. A detected cache mismatch or damaged matching tile stops the run. Retry without `--reuse` for a clean run. Checksums help detect accidental changes. They cannot authenticate an untrusted cache.

## What changed on five fields

We used one existing [VC3D field](FIELD_KIT.md) per scroll. Each has four overlapping 128 × 128 windows on a 161 × 161 grid. Before scoring, we selected a local 64³ block by geometry, preferring two affected windows and about 1% of columns missing inputs. The sensitivity comparison replaces unavailable *rendered depth samples* with zeros. It differs from [substituting zeros before interpolation](ZARR_STRIP.md). Neither experiment implies source damage.

| Field | Withheld Z,Y,X | Complete model rays | Changed 8-bit scores there | Largest absolute change there |
|---|---|---:|---:|---:|
| PHerc0814 | 3,1,2 | 25,618 | 16,542 | 0.20513 |
| PHerc0139 | 2,0,1 | 25,811 | 3,626 | 0.01268 |
| PHerc0211 | 3,0,2 | 25,628 | 12,565 | 0.06925 |
| PHerc0009B | 1,0,3 | 25,859 | 9,164 | 0.01465 |
| PHerc1447 | 1,3,2 | 25,598 | 18,324 | 0.11379 |
| **Total** | | **128,514** | **60,221** | **0.20513** |

Of the 128,514 rays with complete model input, **1,952** changed by at least 0.05 on the 0–1 scale. Small numeric changes can cross an 8-bit boundary. Dropping incomplete windows and renormalizing the overlap gave broader coverage but changed **64,249 of 103,040** byte scores relative to the complete reference. With the stricter rule, **all 26,565 retained** float32 scores matched the full run. This withholds 103,040 positions until their context is available. Reuse after repair reproduced **all 129,605** float32 scores exactly in the reference run. Counts of model evaluations do not measure elapsed speedup.

The model reads pages 2 through 18, numbered from zero. We round float CT to nearest byte with ties to even, keep the [original sweep](SWEEP.md) grid at stride 64, align the last windows to the lower and right edges and combine single-view probabilities in fixed order using the same Hann weights. Other view modes are available through `--mode`. The comparison here uses `single`, CPU, batch size one. For display we multiply by 255 and truncate. Input normalization and prediction use context beyond each ray. A complete ray alone does not guarantee an unchanged score.

## Reproduce all five

The [study record](results/resume/study.json) includes offsets, measured spacings, selection rules, per-field results and hashes. We sampled 20 intervals per control gap, with 9.596 µm between depth planes. This regular grid has its own placement and normal convention. It does not reproduce the default VC3D raster.

From the [full release](USAGE.md#install) with the checkpoint above, run the following. The reference scoring environment was Linux x86-64, Python 3.12, NumPy 2.5.5, tifffile 2026.12.12 and CPU PyTorch 2.6.0. The figure builder also needs Pillow. Rendering, numeric kernels and compression can vary across environments.

```sh
python resume_study.py --checkpoint "$INK_REFERENCE_CHECKPOINT" --maps comparison-maps
python resume_view.py comparison-maps
python resume_kit.py
python -m unittest test_ink_resume test_resume_edges
```

**[Report a result or problem](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md)**. Did the repaired and fresh score maps agree on your field? A short note about the input format, window counts or first failing step is useful. Reports are public. Keep private paths, scans and logs out of them.

All five fields were previously used in development. The omissions are simulated. No labels, independent adoption or improvement in ink accuracy are claimed. CT and surfaces by the Vesuvius Challenge and contributors. The rendered stacks, masks and comparisons are derivatives under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Data credits](DATA.md) · [MIT software](LICENSE). OpenAI Codex agents implemented and tested the workflow.
