# Edit two smaller PHerc0343P fields offline

The two original VC3D projects are ready to open. Keep an untouched copy of this extracted folder. Each project holds a different piece of the same papyrus mesh. Both use complete measured CT. No source block was filled in. Moving the crop boundary changes the origin, so keep each project paired with its own volume and surface.

| Project | Original → used 128³ blocks | Shift in fine Z | Saved center intensity |
|---|---:|---:|---:|
| `row-134` at column 69 | 32 → 24 | −2 | 31 → 31 |
| `row-131` at column 78 | 48 → 36 | −6 | 123.46 → 141.56 |

The shift applies to the crop. All 25 original control points stay at exactly the same physical positions. A single request for a border block of the first full box received HTTP 404 on December 26. The 24 blocks used here were all available. A missing object inside the smaller box would still stop the build.

## Open a working copy

1. Duplicate the whole `row-134` folder outside the extracted kit. Open `PHerc0343P.vcproj` from that duplicate using [the tested Linux VC3D build](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.28.0/FIELD_DESKTOP.md). Keep the original project, CT and clean reference in place.
2. Select the existing surface. Try a small edit near the center and inspect its neighbors and native slices. Keep every movement within four fine voxels (8.86 µm). Save and close VC3D normally. Never delete store sidecars to force a read. An untrimmed TIFXYZ export of that same object also works.
3. Compare the result with `row-131` in its own duplicate. The 48 positive pushes in the saved examples moved all 25 controls. Neither edit is a recommendation about where to put the surface.

## Return your edit to all three scans

Use the [installation instructions](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.28.0/USAGE.md#install) or an existing environment with the dependencies in `requirements.txt`. Run these commands from the extracted folder. They need no scan download. Each output directory must be new.

```sh
python compact_example.py 134
python compact_example.py 131 --output ../example-131
python compact_example.py 134 --edit ../my-copy/surfaces.vcobj --output ../my-return
```

Replace `../my-copy/surfaces.vcobj` with your working store or untrimmed export. If a boundary control moved, inspect the adjoining surface first. With `--include-rim` the program also checks the surrounding parent cells. It still rejects an excessive, lost or invalid motion. Keep your original edits if a check fails.

By default you receive two independently labeled alternatives, `axial` and `profile`. Each contains `fine`, `historical` and `december` directories with a full TIFXYZ grid plus `return.json`. Choose `--placement profile` or `--placement axial` to create just that set directly in the output folder. Neither model settles the physical layer. A small numerical round trip is a check of the coordinate conversion.

The [interactive example and measurements](https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.28.0/COMPACT.md) show the cost and small rendering differences. The archived saved exports are separate from the pristine stores. On Linux, `sha256sum -c SHA256SUMS` checks the extracted contents against the supplied manifest. Obtain the original ZIP and its hash from a trusted copy of the release.

Data and surfaces from the [Vesuvius Challenge and contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep DATA.md, credits and source terms with derivatives. OpenAI Codex agents selected the fields, ran the tests and prepared the software and documentation. Original code and text use the MIT license.
