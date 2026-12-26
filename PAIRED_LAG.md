# A depth check for a difficult PHerc0841 window

At segment `20260221022814`, stratum 8, the affine fit slightly beat Villa's local map on the primary texture score, **0.33374 versus 0.32817**. Both scores are low. The order of the two methods tells only part of the story. Within this single window, the apparent depth shift changes sign.

This is an **exploratory follow-up** chosen after seeing the [paired comparison](results/paired/scores.json). It leaves every score, address and surface unchanged. It uses no ink labels.

## What to look for

Keep the lateral coordinates fixed. In each 16 × 16 block, compare the replacement stack with the historical stack shifted along its depth axis. These are the best matching integer lags for Villa, in plane indices. Read the table from top to bottom in the replacement image. A negative lag means the historical plane has a lower index.

| Rows within window | Columns 0–15 | 16–31 | 32–47 | 48–63 |
| --- | ---: | ---: | ---: | ---: |
| 0–15 | −5 | −5 | −5 | −5 |
| 16–31 | +6 | −10 | −6 | +1 |
| 32–47 | +5 | +5 | +2 | +4 |
| 48–63 | +6 | +7 | +6 | +5 |

The four top peaks range from 0.938 to 0.970. In the bottom row they range from 0.745 to 0.904. The middle is less convincing, with peaks as low as 0.117. **Check the correlation strength before interpreting a lag.** A maximum exists even where the stacks agree poorly. The [full result](results/paired/lag.json) gives both the peak and the zero-lag correlation for every block of this case.

Pooling each row of four blocks independently still gives −5 at the top and +6 at the bottom. The affine fit gives −4 and +6. Those outer-band lags persist with both a narrower and a wider depth interval. A single depth offset would miss this disagreement. The observations cannot tell us whether geometry, normal direction, rendering or the underlying tissue caused it. Do not use these peaks to move labels or change a surface.

## Reproduce it

From the checkout, use the same Python environment as the paired comparison. Point `--cache` at a local mirror containing `PHerc0841/`. For a fresh trial, add `--fetch` and use a dedicated example directory. This downloads missing public layer objects only. The bundled means do not retain individual planes.

```sh
python paired_lag.py --cache example-layers --fetch
python paired_lag.py --cache example-layers --fetch --all-0841
```

The first command needs four objects totaling 3,572,124 bytes. The second covers all 24 PHerc0841 windows including this one, 54 objects totaling 85,722,324 bytes, and reuses the first four. Omit `--fetch` for offline checks. The second command reproduces [lag.json](results/paired/lag.json). The [reader](paired_window.py) checks the frozen [plan](results/paired/plan.json) and [object pins](results/paired/sources.json). The other 23 windows provide context on the same scroll. They are not independent validation.

## How the diagnostic works

[The script](paired_lag.py) uses the center 64 × 64 pixels of level-2 tile (23, 27). All 4,096 positions have common support. The replacement stack contains only 10 zeros and 46 values of 255 among 446,464 samples. Its primary detail standard deviation, 8.73, is the largest of the 24 windows, with median 5.33. The case has strong texture despite the poor agreement.

For each frozen map, bilinearly sample the historical render on all 109 planes. In each block, flatten the replacement values at planes 24 through 84 inclusive. Compute Pearson correlation against the same sampled locations at historical planes shifted by each integer from −24 to +24. The 61-plane support stays the same. Use the smallest lag in a tie. The correlations here refer to stacks of raw intensities. The primary comparison instead uses the spatial detail of a depth average. Searching over lags favors higher peak scores, so do not compare the peak values to the primary scores.

The population standard deviation of the 16 winning Villa lags is **5.49 planes**, the highest of the 24 windows (median 0.58). Their average peak correlation is **0.643**, the lowest (median 0.972). As a sensitivity check, the script repeats the search on four 16 × 64 bands. It also tests planes 40–68 and 16–92 with lags from −16 to +16. No thresholds were fitted.

Vesuvius Challenge contributors provided the layer data and geometry. Derived measurements retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits](DATA.md) and the [MIT code license](LICENSE). OpenAI Codex agents prepared and ran this diagnostic.
