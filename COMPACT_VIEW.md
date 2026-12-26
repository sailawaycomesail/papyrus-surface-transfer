# Inspect the crop and the saved edits

Download [view.html](results/compact/view.html) and open it locally with JavaScript enabled. The page carries its own CT data. No connection, installation or scan credentials are needed.

**Recover the field** shows PHerc0343P segment `20250511003658` at control (134, 69). Select **0** to inspect the standard plan. Its last Z plane, 13184, added a whole layer of eight 128³ source blocks. The [recorded request](results/compact/history.json) for Z/Y/X block 103/46/57 returned HTTP 404 on 26 December 2026. The standard field did not finish. Current availability is unknown.

Select **−2**. Moving the crop two voxels earlier retains all 25 controls and the entire guard. It reduces the empty-cache payload from 64 to 48 MiB, excluding a 241-byte header. All 24 required blocks were already verified locally. Recovery needed no additional requests. The other offsets are plans only.

- Use **XZ**, **XY** or **YZ** to inspect the completed compact crop. Select a pixel or use the arrow keys for its absolute XYZ and original byte. The white circle is the probe. Gold dots project the 25 controls onto the section, including points away from the plane.
- The green rectangle bounds the controls rounded outward plus 24 voxels on each side. Dashed lines mark source block boundaries. The scan stays fixed as you change the plan. Dark bands in the masked scan are actual stored intensities. No image of the failed crop was synthesized.
- The before and after panels show the native render following one 48-push VC3D edit. The center moved 2.461 fine voxels, with a trilinear value of 31 at both endpoints. Across the zero-offset image, 74,836 of 97,344 bytes changed.

**Check two edits** compares field (131, 78) in a standard crop and one shifted by −6 Z. Select a numbered difference to see its plane, row, column and values. The display window is 20–164. The comparisons use the original bytes at all 486,720 positions across five planes. Plane 2 is the surface and the normal spacing is 25.92 µm.

| Vary one input at a time | Unequal bytes |
|---|---:|
| Change crop, original grid | 9 |
| Change crop, standard edit | 4 |
| Change crop, compact edit | 3 |
| Change edit, standard crop | 0 |
| Change edit, compact crop | 1 |

Comparing each crop with its own saved edit gave three differences, each one gray level. The initial global coordinates agreed exactly. After editing, just one control differed slightly in Z. One run per project cannot identify why. These are previously examined fields on one fragment. The results say nothing about sheet identity, physical improvement or ink.

## Plan another field

Use **Plan another field** at the top of the page to search all eight meshes. Enter a mesh ID and a zero-based control row and column, or click the map and move with the arrow keys. Of 160,820 addresses, 59,682 meet the original field requirements and 7,551 use fewer blocks after translation. Each result shows the signed Z, Y, X shifts and both cold payloads in MiB. Every stored block is 2 MiB. Add the 241-byte header to an empty cache.

**Copy** gives the planning command for the selected center. Run it from the full checkout. The first example saves 16 MiB. The second keeps the standard plan. Neither command requests data or builds a project.

```sh
python compact_field.py 20250511003658 134 69
python fieldmap_build.py 20250511003658 35 84
```

The red locations still require the block that returned HTTP 404. Of 20 standard plans needing that block, two avoid it after translation and 18 still require it. This records a past response, with no live availability checks. The earlier standard builder does not know this history. At a red point, keep the block warning in mind even if that command reports no error. The page also flags [placement disagreements](PAIRED_GAP.md), proximity to the December training boundary and additional storage from padding. An ineligible point has no command.

The embedded lookup uses [the complete census](compact_census.py) and the [field index](FIELDMAP_INDEX.md). The browser expands a run-length table of plan IDs, with one entry per address. It never estimates missing pixels, checks a local cache or contacts a server. The two measured fields above remain fixed when the lookup changes.

## Reproduce the viewer offline

From the [installed checkout](USAGE.md#install), run the following checks. Output paths must be new.

```sh
python compact_view.py --verify
python compact_view.py --output my-view.html
python -m unittest -v test_compact_view
python compact_view.py --verify --projects
```

The default check recomputes every available Z shift using the [original index](FIELDMAP_INDEX.md) and the [compact planner](compact_field.py). It verifies [the evidence archive](results/compact/view.npz), every differing address and the final page bytes. The NPZ stores six CT sections, three saved 5 × 5 grids and eight native stacks. Four stacks are stored as lossless byte differences modulo 256. Use `compact_view.load_data()` to restore the full arrays.

`--projects` also reads the [compact kit](results/compact/PHerc0343P-compact.zip) and [earlier standard kit](results/contrast/PHerc0343P-contrast.zip). It checks the relevant individual members, all three decoded CT volumes, original and saved geometry, the recovered center samples and every section byte. ZIP compression and unrelated members do not affect the project input hashes. No mode downloads CT.

If you have the [pinned Linux VC3D AppImage](FIELD_DESKTOP.md), you can explicitly repeat all eight renders with the isolated native command. The second command regenerates the numerical archive from the projects and checks the output hash using the tested environment. Both require Linux user namespaces and Bubblewrap.

```sh
python compact_view.py --verify --appimage /path/to/VC3D.AppImage
python compact_view.py --assets-out reproduced.npz --appimage /path/to/VC3D.AppImage
```

[The Vesuvius Challenge and contributors](https://scrollprize.org/data) supplied the geometry and [2.215 µm masked scan](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0343P/volumes/20260304131111-2.215um-0.4m-111keV-masked.zarr/0/.zarray). Retain [data credits](DATA.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) conditions with the data and derivatives. OpenAI Codex agents selected the fields, exercised VC3D, compared the results and built this viewer. Code under the [MIT license](LICENSE).
