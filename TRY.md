# Is the dark edge in the papyrus or in the crop?

If a depth image gets darker near the edge after a VC3D brush stroke, **hold the edit fixed and change only the CT crop**. These two examples come from separate saves on one PHerc0343P field. You can inspect them here without downloading any software.

## A gray pixel can hide the problem

Look at the gold square on the right edge. The original crop gives **102**. Keeping the surface fixed and using more of the same scan gives **133**. Moving the crop for a second check also gives **133**. A test for black pixels would miss every affected sample in this edit.

![Center brush, a nonzero edge byte changes from 102 to 133. All 16 positions outside the tight crop agree after extension.](results/try/center.png)

## A black edge on the same field

A second stroke nearer the edge gives **0** at the marked position. Both wider context and an independently shifted crop give **134**. The plots show the last 16 pixels of the selected row. The shaded band marks where the original CT ran out along that row.

![Directed brush, one sample reads 0, 134 and 134 in three crops. All 535 outside positions agree after extension.](results/try/directed.png)

**[Explore all 18 comparisons · 4.56 MB HTML](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/view.html)**. Save the file and open it in a browser. If you see code, use **Save Page As** and keep the `.html` extension. Choose **Center brush** or **Directed brush** and move the point. [Viewer instructions](SUPPORT_VIEW.md).

## Try the repair on your computer

1. Download the **[standalone starter · 15.91 MB ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.29.0/results/support/PHerc0343P-rescue.zip)**. The two saves, the extra CT strips and an editable project are inside. You can skip the full repository, scan cache, GPU and VC3D.
2. Extract it and open a terminal in the folder with `support_demo.py`. On Linux x86-64 with [uv](https://docs.astral.sh/uv/) the following command runs the directed example. First use may download Python 3.14 and dependencies. Use a new output folder each time. [Already set up Python or working offline?](SUPPORT_QUICK.md)
3. Open `directed-result/outside-original-4.png` and `directed-result/after-4.png` at the same zoom. The white mask shows which edited samples needed more CT. The second image shows the recovered intensities there.

```sh
uv run --python 3.14 --with-requirements requirements.txt support_demo.py --output directed-result
```

The mask should cover 535 samples, all on plane 4. The recovered stack has zero outside the expanded crop. At row 91, column 311 the recovered byte is 134. For the other example add `--example saved` and change the output folder to `center-result`. Expect 16 marked positions and byte 133 at row 78, column 311. Coordinates start at zero.

The images above compare **one edited surface across crops**. The kit's `before.tif` and `after.tif` compare **the original and edited surfaces in supported CT**. Use the viewer for the original clipped values.

<details>
<summary>Check the ZIP and verify the image bytes</summary>

The fixed v2.29.0 starter is unchanged in this release. Its SHA-256 is `731d5d52b2db3f5094cab7386b7f7dafadd578d337ce55834337c83761b47ef9`. Run `sha256sum PHerc0343P-rescue.zip` before extraction, then `sha256sum -c SHA256SUMS` inside the folder. Stop if a checksum fails.

After running the directed example, check the actual TIFF stacks with this command.

```sh
uv run --python 3.14 --with-requirements requirements.txt python -c "import tifffile as t; p='directed-result/'; a=t.imread(p+'after.tif'); m=t.imread(p+'outside-original.tif')>0; print(a.shape, m.sum(), a[m].min(), a[m].max())"
```

Expect `(5, 312, 312) 535 84 134`. These are the shape, marked count, minimum and maximum recovered intensities under the mask.

</details>

## Use your own edit

- **Have your own TIFXYZ export?** [Plan or render a strip from a local crop](DEPTH_CHECK.md). The independent sampler accepts other surfaces and writes a mask. Its grid differs from the VC3D example on this page.

- **Editing this field?** [Make a working copy of the example](SUPPORT_QUICK.md#try-your-own-edit). Save in VC3D, close it and point the tool at the copy. Leave the extracted original untouched.
- **Using another field?** The [full check](SUPPORT_RENDER.md) accepts this project's standard and compact PHerc0343P fields with a trusted project identity. Recovering extra CT requires the original build report and verified block cache. Arbitrary VC3D projects are outside this workflow.
- **Blocked or missing a feature?** [Report your experience](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues/new?template=field-report.md) or [see existing reports](https://github.com/sailawaycomesail/papyrus-surface-transfer/issues). The most useful detail is what happened on your own edit and what you did next. A failed attempt is useful too. Reports are public. Keep project files, screenshots with names, paths and raw logs private.

[Study and limitations](SUPPORT_STUDY.md) · [All 16 real edits, including two refusals](SUPPORT_WIDE.md) · [Full installation](USAGE.md#install)

The examples were selected for visible differences. They demonstrate crop support on one masked scan. They cannot establish a correct sheet or an ink reading. Credit the Vesuvius Challenge and contributors for PHerc0343P scan `20260304131111` and the surfaces, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [Data sources and terms](DATA.md). OpenAI Codex agents ran the automated examples, plotted the measured intensities and prepared this guide.
