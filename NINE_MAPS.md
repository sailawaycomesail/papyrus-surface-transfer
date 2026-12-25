# PHerc0009B detector maps for TIFF review

[Download the three areas](results/nine/maps.zip) · [Open the surface guide](NINE_GRID.md) · [Inspect the matching CT example](results/nine/example.zip)

Unzip the 3.77 MiB archive and open `area-2/overlap-guard.tif` with `area-2/valid-guard.tif`. Keep the display range at **0–255** across comparisons. Brighter pixels mean a stronger response from the [ScrollPrize 9 µm hybrid model](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1). These scores are uncalibrated. A bright mark alone cannot establish ink, a character or even the correct sheet.

For a direct CT comparison, rows `542:670` and columns `133:261` of area 2 match the 128 × 128 footprint of the guarded [example](results/nine/example.zip). Use `isolated-guard.tif` for the detector response from that field alone. The overlap version also uses neighboring fields where complete windows exist.

## Locate a pixel

All 39 grayscale TIFFs use the original level-2 addresses of segment `20250919125754`. Their origin, shape and control-grid convention are in the TIFF image description and the ZIP's `manifest.json`. Each area retains its full [recorded rectangle](results/nine/regions.json), including centers outside the validation subset. No class or annotation mask is applied to a score image.

| Folder | Top left (row, column) | Height × width | No study field | Reference and guard supported | Unchanged supported | Axial supported |
|---|---|---:|---:|---:|---:|---:|
| area-1 | (4603, 3613) | 567 × 496 | 5,178 | 276,054 | 275,215 | 275,238 |
| area-2 | (5090, 2171) | 725 × 493 | 2,710 | 354,715 | 353,799 | 353,845 |
| area-3 | (5136, 2963) | 732 × 441 | 0 | 322,812 | 322,564 | 322,572 |

Add the folder's top-left coordinates to the local zero-based row and column. The resulting address is on a **6,340 × 5,130** canvas with rows down and columns right. There is no resize, flip, annotation shift or gap filling. A local TIFF alone lacks the global origin needed for overlay.

For either global index `i`, the corresponding fine pixel center is `4*i + 1.5` in zero-based fine pixel index units. For the [December guard surface](results/nine/grid.zip), evaluate the control grid at `(i + 0.5) / 5`. Villa's default raster can start at `i / 5`. Preserve the half-pixel phase when sampling. The nominal pitch is 9.604 µm. Local physical distances vary with surface stretch. Other methods use different XYZ positions at the same UV addresses.

## Read the channels

Each folder has two score images and one support image per method, plus one shared context count.

- **`isolated-*.tif`** uses one 128 × 128 window per field in the fixed experiment. **`overlap-*.tif`** uses the exploratory 64-pixel stride and the recorded positive Hann weights. Both contain the same linear [display encoding](continuous_blend.py), float32 multiplication by 255 followed by truncation to uint8. Keep the original float32 NPZs for quantitative work.
- **`valid-*.tif`** is 255 at supported centers and 0 elsewhere for both versions. Missing scores are stored as zero. A zero byte can also encode a valid low score. Check both masks when comparing two methods. Neighboring invalid rays may still affect detector context.
- **`contexts.tif`** gives the actual number of complete overlapping windows available at each pixel, 1–4, or 0 in gaps. Its display range is 0–4. Set the count to zero where the method mask is zero. Isolated inference has one window per supported center.

`reference` uses the published pooled surface volume on scan `20250820154339`. Its mask records field availability. The three other methods sample December scan `20261223152530` and additionally enforce their geometric masks. `unchanged` carries over the previous scan coordinates, `axial` applies constant X and Y shifts and linear Z correction, and `guard` combines smooth registration with local ray checks. The reference is a detector response too.

## Offline verification

From the repository root with the [pinned dependencies](requirements.txt), run the following commands. The second writes a new archive and refuses to overwrite a file.

```sh
python nine_maps.py --verify
python nine_maps.py --out review.zip
python -m unittest -v test_nine_maps
```

[The builder](nine_maps.py) verifies the 78 field digests, decodes only their geometric validity arrays, checks the fixed and overlapping score archives and independently recounts the 249 overlapping window footprints. It needs no source cache, network, class rasters, model checkpoint or inference runtime. The [tests](test_nine_maps.py) read every TIFF with Pillow and independently map each pixel back to its field and within-field coordinates. The command defaults to byte-for-byte verification of the released archive.

The archive SHA-256 is `74e937737ca9794d6a51eac0797ed42a5e84eca4da78bc258630b9249b2057de`. Keep the included [Vesuvius Challenge attribution and CC BY-NC 4.0 notice](DATA.md), guide and manifest with the maps.
