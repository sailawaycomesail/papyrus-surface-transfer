# Check an ink label against a cached surface volume

**[Do the labels still look blank?](OPEN_PAIR.md)** A matching header cannot tell you whether a file containing labels arrived. Check one actual crop, or [open the historical pair in Villa](OPEN_PAIR.md#use-your-catalog).

[Canvas guide](CANVAS.md) · [16 catalog pairs](canvas_pairs.json) · [Command line](canvas_guard.py)

Before training, check which render the label publisher used. For segment `20250919125754`, both render names point to the same volume and resolution. The catalog assigns the labels to the older one. Using the newer `-t2.zarr` store would change the canvas from **25,360 × 20,520** to **25,333 × 20,511** rows by columns.

## Try it without data

Put [canvas_guard.py](canvas_guard.py) and [canvas_pairs.json](canvas_pairs.json) in the same directory. Use Python 3.9 or later. The command works offline with the standard library.

```sh
python3 canvas_guard.py --segment 20250919125754
python3 canvas_guard.py --list --json
```

The first command prints the exact label, historical target and replacement keys. A **LOOKUP** reads only the index. A local check requires the next step.

## Check your copy

For a mirror that preserves the public object keys, pass the directory above `PHerc0009B`. Replace the example path with your mirror root.

```sh
python3 canvas_guard.py --cache "/data/my mirror" --segment 20250919125754
```

Omit `--segment` to require all 16 target pairs. Mirror mode reads only the label and its historical target. You can keep the replacement alongside it.

For separate local copies, supply the label directory and one or more candidate render directories. Keep each render's exact catalog basename. Relative and absolute paths both work. This example puts the replacement first.

```sh
cd /path/to/this/repository
stem=2.401um-0.35m-77keV-volume-20250820154339
python3 canvas_guard.py --json "/data/inklabels.zarr" \
    "/data/renders/${stem}-t2.zarr" "/data/renders/${stem}.zarr"
```

For matching copies the JSON result has `status` equal to `pass` and `selected_candidate` equal to `2`. Candidate numbers start at one and count the render arguments only. JSON output is a list, even for a single result. Require `status == "pass"` for every intended pair before proceeding. A catalog lookup also exits successfully.

| Result | Action |
| --- | --- |
| `pass` · exit 0 | Use the selected store for subsequent alignment checks. |
| `lookup` · exit 0 | Locate the target using the returned keys, then check the local stores. |
| `refuse` · exit 1 | Stop. Inspect the reason and restore the exact historical descriptors. |
| Usage error · exit 2 | Check `python3 canvas_guard.py --help`. |

## What a match establishes

The check reads only `inklabels.zarr/zarr.json`, each render's `.zattrs` and `0/.zarray`, and the pinned index. It checks the label descriptor's SHA-256, the render basename, both render hashes and the axis order. In these stores the render attributes give width then height, the level-zero shape gives depth, height, width, and the label canvas gives height then width. A same-size edit, including reformatting a descriptor, will fail. Missing headers, unknown candidates and duplicate historical targets also stop selection.

**A pass verifies header identity only.** Copied headers can sit beside missing or incorrect chunks. The check cannot establish pixel alignment, chunk integrity, mesh identity or suitability for training. No label pixels or CT chunks are read. For 11 transferred sets the catalog defines the canvas position of label pixel `(i, j)` as `(i + dy, j + dx)`. The command displays the published offsets without applying them. Five native sets have no offset field here. A missing offset gives no measurement of alignment.

## Reproduce the checks

Run [the tests](test_canvas_guard.py) without downloads or user data.

```sh
python3 test_canvas_guard.py
python3 -m unittest discover -p test_canvas_guard.py
```

For a controlled replay, use the public keys in [the index](canvas_pairs.json) under a mirror root. Each pair needs one label descriptor and two descriptors for each of its two renders. Keep the original bytes, including whitespace. The replay makes altered copies in a temporary directory and leaves the mirror untouched. Keep raw descriptors private when sharing a report, as some contain upstream filesystem paths.

```sh
python3 test_canvas_guard.py --replay "/data/my mirror"
python3 build_canvas_pairs.py metadata.json "/data/my mirror" > rebuilt.json
cmp rebuilt.json canvas_pairs.json
```

The replay used 80 descriptors totaling 163,265 bytes. The 16 historical-only checks and 32 checks with both candidate orders passed. All 336 negative checks stopped selection. They covered 240 cross-segment substitutions, 48 same-shape edits, 16 renamed replacements, 16 replacement-only checks and 16 duplicate targets. These are software controls on the same 16 sets.

## Source and scope

[Villa issue #3159](https://github.com/ScrollPrize/villa/issues/3159) documents the conflict. [Villa PR #3145](https://github.com/ScrollPrize/villa/pull/3145) addresses mesh discovery and registration in the upstream reader. This local check addresses cached render files after discovery.

The [offline builder](build_canvas_pairs.py) pins the [public catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) snapshot dated 23 December 2026 at 22:58 UTC by its decompressed SHA-256, recorded in the index. It accepts gzip or raw JSON from that snapshot. A changed live catalog requires a new review. Among 33 label sets dated `20260918`, 16 have two renders for the same target volume. For those 16, the builder follows the publisher's `creation_info.target.render` and the target's `properties.superseded_by.path`. It checks dimensions after resolving the keys. The other 17 sets are outside this tool's scope.

The historical renders have catalog `retain_until` dates of 9 February 2027 (6), 1 March 2027 (3) and 2 March 2027 (7). Availability can change. The dates do not guarantee deletion or continued access.

Metadata and descriptor fingerprints derive from the [Vesuvius Challenge contributors](https://scrollprize.org/data#how-to-cite) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We selected keys, recorded dimensions and offsets, and hashed headers. See [data credits](DATA.md) and the [MIT code license](LICENSE). OpenAI Codex agents implemented and tested this tool. No independent human verification is claimed.
