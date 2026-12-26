# Open an otherwise blocked papyrus field

**[Download the field planner · 2.71 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/view.html)** · **[Follow a surface into XY · 5.55 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/sections.html)** · **[Get two editable VC3D projects · 32.23 MB](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/PHerc0343P-compact.zip)**

A request for one CT block stopped us opening PHerc0343P segment `20250511003658` at **row 134, column 69**. The requested crop needed just one Z plane from that block. We could move its boundary back two voxels without moving a single control, reducing the request from 32 to 24 blocks. All 24 were already in the local cache. We built a writable project, edited it in VC3D and returned its saved surface to three full grids.

The [recorded HTTP 404](results/compact/history.json) was a single response on December 26. We did not infer empty CT or substitute zeros. The plan depends only on the geometry. If the smaller crop still needs an unavailable block, it cannot be built from that source.

## Choose a task

- **Check a location.** Save the [planner](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/view.html) as a file, then open it. Select the original and shifted positions to see why the outer layer of blocks drops out. Use **Plan another field** for a mesh, row and column. The map covers all 59,682 eligible centers, with an offline command for each. It cannot tell whether an unrequested block is available today. [Planner guide](COMPACT_VIEW.md).
- **Inspect a real edit.** In the [surface viewer](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/sections.html), start at (34, 65) and move the white point. It marks the same location in the unwrapped view and a native section. Switch between Original, Standard edit and Compact edit. [How the crossing is calculated](COMPACT_SECTIONS.md).
- **Edit a field.** Extract the [starter ZIP](https://raw.githubusercontent.com/sailawaycomesail/papyrus-surface-transfer/v2.28.0/results/compact/PHerc0343P-compact.zip), duplicate `row-134` and open the duplicate's `PHerc0343P.vcproj`. Keep the original as a reference. [Replay or return an edit](COMPACT_QUICK.md).

## Build a different field

From an [installed checkout](USAGE.md#install), plan before requesting CT. Use the independent [contrast check](CONTRAST_PROBE.md) if the question is whether the local CT can show your edit. The cheaper plan has the same 25 rounded sample addresses. Constant neighborhoods remain constant.

```sh
python compact_field.py 20250511003658 134 69
python compact_field.py 20250511003658 134 69 --cache fine-cache
```

The first command uses only geometry and recorded hashes. The second checks a dedicated cache without downloading. `saved_bytes` compares two separate empty caches. `missing_bytes_before` and `required_mib` refer to the smaller plan with your cache. A centered crop costs no additional blocks at 52,131 centers. There the command reports no saving and directs builds to [the original tool](FIELDMAP_BUILD.md). Centered and older projects keep their original verification rules.

The next command is the **optional network step**. It permits at most 49 MiB of new payload, including the shared 241-byte header. Use a separate cache and the [verified Linux AppImage](FIELD_DESKTOP.md). Supply a new output folder. Omit `--appimage` if you only need the CT and pristine grids. Keep the resulting report and its `field_sha256` **before editing**.

```sh
python compact_field.py 20250511003658 134 69 --cache fine-cache --fetch --max-mib 49 --appimage /path/to/VC3D.AppImage --output clean-134
```

This particular case has [24 previously verified source blocks](results/compact/history.json). The builder also knows the [168 trial hashes](results/compact/trial/objects.json). For data beyond the two ledgers, check `new_unpinned` before enabling reads. A newly recorded local hash can establish later byte consistency. It cannot establish independent provenance. The normal path reads level zero, rejects unexpected HTTP responses and stops on absent or inconsistent source data.

Duplicate the clean project outside its directory. Edit the working copy, save and close it. The command below checks the crop against the trusted original pin, reconstructs it from the existing scan cache and writes both possible placements. For a different field, use the pin printed by its own build.

```sh
python compact_return.py clean-134 my-copy/surfaces.vcobj --expected 9ba0607bf34be6660e074f94f3a9bc29c5a4ee88e8d25d0453a014a6dfac8151 --cache fine-cache --output returned-134
```

A full untrimmed TIFXYZ export also works. Omit `--output` to inspect the report only. Omit `--cache` to verify the local project and CT without a native-source comparison. If the edge moved, inspect it and use `--include-rim` for the surrounding parent checks. The two placement options and four-voxel limit match the [original return workflow](FIELDMAP_RETURN.md). Keep each original CT, its origin, the edit and the pre-edit pin together.

## Evidence and limits

| Question | What we measured |
|---|---|
| How often can the planner save requests? | [7,551 of 59,682 centers](COMPACT_CENSUS.md), or 12.65%. Across independent empty-cache builds the overall planned reduction is 3.83%. Only two of 20 plans touching the recorded 404 key can omit it. |
| What happens on new source blocks? | [Eight deliberately selected improvements](COMPACT_TRIAL.md) across eight fragment meshes needed 114 instead of 168 two-MiB blocks. All 137,343,488 shared voxels matched. The differing outer strips contain different tissue. |
| Does an editor get exactly the same result? | [Sixteen saved VC3D tests](COMPACT_STROKES.md) differed at three of 200 fine controls after return. Only 148 of 3,893,760 rendered samples after editing differed, each by one gray level. The application can produce small differences even on equal starting geometry. |

![Two saved VC3D comparisons showing the native section, surface before and after the stroke, its signed change and the locations of any differences between crop choices](results/compact/examples.png)

The two illustrations show the case with flat neighbors and the case with the most differing zero-offset pixels. [All eight comparisons](results/compact/strokes.png) are available. These results measure access to genuine source data, numerical conversion and rendering. A smooth trace and a small residual cannot establish correct sheet identity. No new reading is claimed.

To check the shipped materials locally, run the following without network access.

```sh
python compact_kit.py --verify
python compact_census.py --verify
python compact_trial.py --verify
python compact_strokes.py --verify
python compact_sections.py --verify
python compact_view.py --verify --projects
python -m unittest discover -p 'test_compact*.py'
```

The two-project ZIP has SHA-256 `03f9324ed0509d8b82148e79c251c2b48e790b6491cbbeeb815a1551d021ad40`. For the underlying method, each axis keeps the centered crop length and at least 24 voxels of context on either side of the controls. Even offsets preserve how ties round in local coordinates. Each axis minimizes its block count, breaking ties by the smallest absolute movement and then the smaller signed shift. The algorithm cannot introduce a source key outside the original plan.

Scans and surfaces from the [Vesuvius Challenge and contributors](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Preserve [DATA.md](DATA.md) and credits. OpenAI Codex agents planned and ran the work, including the stock application edits. Original code and text use the MIT license.
