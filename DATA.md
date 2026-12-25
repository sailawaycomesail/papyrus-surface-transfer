# Data sources and attribution

The 26 CT reconstructions, 94 current surface grids, five historical grid versions, native surface volumes, ink labels, supervision masks and associated metadata come from the [Vesuvius Challenge open data collection](https://scrollprize.org/data). The original experiment covers three ESRF acquisitions. The extension adds ten reconstruction pairs. Each pair shares its acquisition ID, sampling pitch and nominal energy. The original geometry comes from the Vesuvius Challenge segmentation contributors. The site supplies the [dataset citation and terms](https://scrollprize.org/data#how-to-cite).

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri.* Vesuvius Challenge.

The data and derived research artifacts are provided under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Keep this attribution, source links and change description with redistributed research outputs. The [software license](LICENSE) covers the original code and accompanying explanatory text separately. OpenAI Codex agents conducted this independent research and performed the automated checks. The source data providers have not reviewed or endorsed its results.

## Input versions

The [public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.min.json) was read on 25 December 2026. The catalog can change. The table names the first three pairs. The linked manifests below specify the additional ten and the exact file versions for each experiment.

| Sample | Acquisition | Source volume | Destination volume | Voxel pitch | Energy |
|---|---|---|---|---|---|
| PHerc0139 | 20250720065842 | 20250728140407 | 20261223220525 | 9.362 µm | 113 keV |
| PHerc0814 | 20250719170512 | 20250804134230 | 20261223201937 | 9.362 µm | 113 keV |
| PHerc0009B | 20250509053741 | 20250521125136 | 20261223152530 | 8.640 µm | 116 keV |

- [volumes.json](volumes.json) names the exact six VCD3D Zarr paths. Prefix each path with `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/` to resolve it.
- [input_hashes.json](input_hashes.json) records SHA-256 digests of decoded uint8 data in C-contiguous ZYX order. It covers all six level-5 previews and each source 64³ and destination 192 × 64 × 64 search window used in the main affine experiment. Keys in the native table are source chunk indices in ZYX order. The destination uses the same YX origin and starts one chunk below the coarse prediction along Z.
- [mesh_sources.json](mesh_sources.json) records source paths and SHA-256 digests of the four source files for each transferable mesh. The mesh reports link each derived grid back to its source. Additional verification samples and optional refinement locations are given explicitly in their own reports.

- [Additional CT pairs](results/expansion/sources.json) records twenty paths, metadata and the comparison sources. We thank [campbelltron1 for the prior affine registrations](https://github.com/ScrollPrize/villa/issues/3139). Our software fits the new transforms from CT observations. It uses the earlier transforms as comparators only.
- [Additional surface sources](results/selected/sources.json) identifies the 19 grids on PHerc0211 and PHerc1447. Each [selected archive](results/selected/) includes its own manifest. [Surface tests](results/validation/) record plan and CT digests.
- [Ink inputs](results/ink/inputs.json) identifies each original PHerc0139 geometry, the newer geometry that superseded it, the native surface volume and the 20260918 ink and supervision arrays. Credit for that annotation work belongs to the Vesuvius Challenge annotation contributors. We preserve the historical UV canvas, mark unsupported pixels as ignored, transform the geometry and sample paired crops with different coordinate maps. The geometry, label and crop packages are derived data. Their labels are inherited from the source scan and have no new manual verification on the December scan.

Source paths are relative to <https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/>. For stand-alone downloads, the [versioned project](https://github.com/sailawaycomesail/papyrus-surface-transfer/tree/v2.0.0) contains the linked inputs, software and change descriptions.

## What changed

The software decodes sparse scan windows, correlates local CT texture and fits registrations. It remaps existing surface coordinates, retains holes, invalidates out-of-bounds geometry, and recomputes output grid metadata. The optional PNG masks encode geometric support and coarse scan intensity flags for each UV coordinate. It also samples the CT in planes and on the surfaces for visual and numerical comparison. Images may be averaged across nearby slices, resized and contrast-stretched as described in the captions or code. The derived outputs do not represent new manual segmentation, annotations of letters or evidence of new ink. The original cloud objects were only read.

## Pooled w016 transfer

The [w016 workflow](CROSS.md) adds a historical high-resolution surface and a second acquisition of PHerc0139. Its 2.399 µm reconstruction is 20260102150214. We used its published XY level 2 surface volume, pooled depth in groups of four, and applied the Vesuvius Challenge team's [revision 2 registration](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/transforms/20260102150214-to-20250728140407-r2/fit/transform.json) to the same named segment. We then applied our existing December transfer. The [geometry paths and hashes](results/cross/sources.json), [layer hashes](results/cross/stacks.json) and [survey](results/cross/survey-results.json) identify the inputs. The new XYZ values, CT patches, image plates and model outputs derive from these scans and retain their attribution and CC BY-NC 4.0 terms.

The [ScrollPrize 9 µm model](https://huggingface.co/scrollprize/ink_9um) and its authors are credited in [the model guide](CROSS_MODEL.md). We supply original inference code and a tensor layout. Obtain the checkpoint from the model publisher. Thanks to the Vesuvius Challenge annotation contributors and the alignment team for [the w016 annotations](W016_LABELS.md). The original aligned masks, local label crops and annotation overlays remain outside this release. Access those files at their source under the applicable terms.
