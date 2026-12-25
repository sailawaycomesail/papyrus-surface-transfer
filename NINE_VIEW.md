# PHerc0009B field comparator

Download [view.html](results/nine/view.html) and open the saved file in a browser with JavaScript enabled. The single 33 MB file works offline. It contains CT previews, detector scores, geometry masks, validation support and aggregate ranking results for **78 fields and nine methods** on segment 20250919125754. It omits the underlying ink classes. No server, model or installation is needed to inspect the page.

## Compare the same locations

The opening field is **22 of 78**, at global row **4992** and column **3840**. It is the first field in roster order with maximum eight-way validation coverage. This rule uses only the masks. The pooled table always covers the complete roster under the selected comparison.

1. Choose a field by its top-left address, click a square on the field map or use the previous and next buttons. On a phone, **Map** jumps to the diagram. The map shows the extent of the selected fields in their original layout.
2. Select methods A and B. Each column shows the same 128 × 128 field twice, with CT above and a prediction from a stack of planes below. Use **⇄** or **S** to swap sides.
3. Point or tap on any image to inspect the same location in all four. The pixel panel gives global and local zero-based row and column, the original CT byte and the approximate detector score. With an image focused, arrow keys move one pixel and Shift plus an arrow moves eight. Use `[` and `]` to change fields outside form controls.
4. Under **Display**, dim pixels outside validation or the exact ranking mask. These options change only the display. Hide the linked cursor for unobstructed inspection. Pink hatching marks unavailable values.

**Primary** restores Unchanged versus Guard on the intersection of all eight main methods. **Raw control** compares the unmasked registered native render with Guard wherever Guard is valid and Raw has a finite score. **Next restored field** cycles in roster order through the 19 fields with a scored validation position accepted by Guard and excluded by Native. It selects a qualifying position nearest the field center, independent of score. Restored refers to geometric eligibility. The detector could still be wrong at that location.

## Interpret the images and numbers

- **CT** is zero-based plane 10 from each saved 21-plane stack, at a nominal signed offset of +1.2005 µm. The default contrast window uses the 1st and 99th percentiles of valid CT bytes across all nine methods in that field. Turn off the stretch for direct grayscale from 0 to 255. The pixel readout is unaffected.
- **Ink prediction** displays a detector score, with lighter colors for higher scores. The display uses the nearest byte to 255 times the saved float32 probability, resolving exact halves to even. The readout divides this byte by 255. The model used a central 17-plane input from the stack. Scores alone cannot establish a character reading.
- **Ranking** shows average precision and area under the ROC curve for the field and the pooled retained pixels, computed from the original probabilities. A dash marks an empty, single-class or unmatched comparison. Raw can join the eight-way display only when all its scores on that support are finite. Other support choices appear when both selected methods were scored together. Compare values within the same support. Nearby fields can be correlated.
- Open **Methods and interpretation** for the acquisition and direction rules. See [the protocol](results/nine/protocol.json), [methods](NINE_METHODS.md) and [metric definitions](NINE_METRICS.md) for exclusions, controls and limits. The [full metrics](results/nine/metrics.json) and [unmasked-render comparisons](results/nine/ablation.json) retain more precision than the display.

## Export the full CT stack

The **Export a stack** selector is independent of the two display methods. Copy its command into a terminal in the repository root with the [core dependencies](requirements.txt) installed. If the browser blocks clipboard access, the command is selected for manual copying. For example, export Guard from the opening field into a new folder.

```sh
python nine_export.py 4992 3840 r4992-c3840-guard --method guard
```

This offline command uses the released numerical files. Keep the stack, validity mask, XYZ coordinates, directions, metadata and attribution together. A zero CT byte can be valid. Use `valid.tif` to identify omissions. The published export supports Previous, Unchanged, Axial, Native, Wide, Smooth and Guard. Reference and Raw have no corresponding grid export in this tool.

## Rebuild or verify

Only reconstruction of the page requires the separate support cache. With an empty cache, the following optional preparation step downloads and checks public support objects and metadata. It does not download ink class pixels.

```sh
python nine_labels.py --cache ./nine-support --fetch
```

With that cache available, the [builder](nine_view.py) works offline. Use the first command to compare the entire page byte for byte. Use the second to write a separate new copy. Existing files are never replaced.

```sh
python nine_view.py --cache ./nine-support --verify
python nine_view.py --cache ./nine-support --output ./my-nine-view.html
```

The builder verifies the [prediction manifest](results/nine/predictions.json), method order, [study](results/nine/study.json) field addresses, compressed field archives, CT and validity array digests, and the [probability receipt](results/nine/scores.json). It checks retained counts against the masks for all six comparison panels. It copies the published AP and AUC values without accessing classes or rerunning inference. The HTML contains a single base64 payload with independent field boundaries. The browser decodes one field at a time.

Data and derived research outputs are covered by [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep [the Vesuvius Challenge attribution and source information](DATA.md) with any redistributed material. These details are also included in the page.
