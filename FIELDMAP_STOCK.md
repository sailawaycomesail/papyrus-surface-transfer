# Replay the field images with stock Villa

The unmodified Villa renderer reproduced **8,760,960 of 8,760,960 grayscale samples** in the [PHerc0343P field examples](FIELDMAP.md). That covers eight original surfaces and ten saved edits. Each stack has five 312 × 312 planes. This checks whether the same CT and saved geometry reproduce the displayed measurements. It cannot tell you whether a stroke followed a physical sheet or revealed ink.

## Try one field offline

Use an [installed checkout](USAGE.md#install) and the [verified VC3D Linux x86-64 AppImage](FIELD_DESKTOP.md#prepare-the-machine-once). The headless renderer needs Bubblewrap, working unprivileged user namespaces, `unsquashfs`, merged `/usr` and roughly 1 GiB of free executable temporary storage. There is no GUI, GPU, FUSE or compilation step. The script has no download option.

Extract the [starter kit](results/fieldmap/PHerc0343P-fields.zip) to a new directory. Its first project has the required CT volume. If you already have the [extracted kit](FIELDMAP_QUICK.md), run the last command from that directory with `--example PHerc0343P`.

```sh
image="$HOME/Downloads/VC3D-54e1f07-2026-12-25-linux-x86_64.AppImage"
python -m zipfile -e results/fieldmap/PHerc0343P-fields.zip kit
python fieldmap_stock.py --appimage "$image" --example kit/PHerc0343P
```

A [raw field built at row 93, column 83](FIELDMAP_BUILD.md#get-a-local-field) works too. Pass its directory as `--example clean-field`. This option checks only segment `20250511003658`. The smaller [image archive](results/fieldmap/examples.zip) includes geometry and rendered pixels. It has no CT volume of its own.

Expect one base stack, three edited stacks and `matched_bytes` of 1,946,880. The three edits started from the same clean field. Each changed all 25 controls. Their longer movements illustrate interpolation and geometry sensitivity on this field.

| Brush pushes | Changed on center plane | Brighter, all planes | Darker, all planes | Signed byte range |
|---:|---:|---:|---:|---:|
| 1 | 15,979 | 42,501 | 25,113 | −2 to +2 |
| 32 | 86,278 | 236,591 | 188,185 | −43 to +53 |
| 48 | 89,357 | 244,822 | 197,013 | −63 to +77 |

The center plane has 97,344 samples. Each all-plane count uses 486,720 samples including that center plane. The signed change is the saved value minus the original.

## Check every field

Use the [populated raw CT cache](FIELDMAP_BUILD.md#replay-the-eight-builds) to check all eight sites or a single segment. These commands only read the cache. The tests exercise geometry, signed differences and refusal paths without requiring the AppImage or CT cache.

```sh
python fieldmap_stock.py --appimage "$image" --cache fine-cache > stock-report.json
python fieldmap_stock.py --appimage "$image" --cache fine-cache --segment 20250902170441
python -m unittest test_fieldmap_stock
```

For `20250902170441` the original GUI automation timed out after the saved export. The [trial record](results/fieldmap/examples.json) retains this as `driver_completed: false`. Its previously verified store and reopened export agreed. Replaying the two TIFXYZ surfaces here also matched all 973,440 grayscale samples. This does not turn the earlier timeout into a completed GUI run.

## What is compared

1. [The checker](fieldmap_stock.py) hashes the example manifest, archive and named members. It loads each reference pair, checks the local-to-parent mapping and validates the reopened 5 × 5 edits, including the rim. It checks the saved XYZ against the recorded closed-store digest.
2. With `--cache` it verifies original 128³ level-zero chunks against the released pins, then crops the CT. With `--example` it checks the field manifest and logical CT from that directory. It writes a fresh, verified Zarr crop in temporary storage. It never loads a supplied project or database.
3. It verifies a private copy of the AppImage, extracts it once and runs [vc_render_tifxyz at 54e1f07](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/volume-cartographer/apps/src/vc_render_tifxyz.cpp) in a separate network namespace. Only the staged inputs are exposed as project data. No strokes are simulated or stores recreated.
4. Every output pixel must match the archived raw uint8 stack in page, row, column order. The signed difference must match the little-endian int16 digest, every histogram count and each page total. The check compares the saved export to the **recorded** store hashes. It does not repeat closed-store rendering. On failure it exits with an error instead of returning a partial success.

The [sampling convention](FINE_NATIVE.md#where-the-pixels-land) is linear interpolation, strict scale, level zero and crop origin (0, 0). The 390 × 390 native canvas is trimmed to indices 0–311 on each axis. The local control address for index `i` is `(i + 0.5338592529296875) × s`, with `s = float32(2.215 / (20 × 8.64))`. The column tangent crosses the row tangent. Depths −51.84, −25.92, 0, +25.92 and +51.84 µm follow the interpolated unit normal, stepping by 11.702031602708805 fine voxels. The 5 × 5 patch has one-sided edge tangents. Rendering the whole parent can change the normals and raster origin. A portable numerical check and other builds can differ in rounding.

CT and surfaces by [Vesuvius Challenge contributors](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md). OpenAI Codex agents performed the test strokes and automated analysis. The checker is [MIT licensed](LICENSE). Villa retains its own license and is supplied separately.
