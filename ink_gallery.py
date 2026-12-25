# SPDX-License-Identifier: MIT
"""Render PHerc0139 annotation comparisons from five fixed prediction archives.

Each input is a local segment NPZ. Only the numeric evaluator reads the logits
for scoring. The gallery and static panel share a single display conversion.
"""

from __future__ import annotations

import argparse
import json
import re
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from ink_metrics import evaluate, report_bytes
from PIL import Image, ImageDraw, ImageFont

SEGMENTS = (
    "20250831000000",
    "20260108000000",
    "20260115000000",
    "20260302000000",
    "20260317000000",
)
METHODS = {
    "native": "Source",
    "identity": "Unchanged",
    "axial": "Axial",
    "affine": "Affine",
    "smooth": "Smooth",
}
BASELINE = "identity"
SIDE = 128
LABEL_COLORS = [[15, 39, 60], [255, 215, 92], [163, 173, 180]]
MISSING = [238, 146, 179]


def palette():
    # Sequential low-blue to high-yellow scale. Reserve a separate code for NaN.
    anchor = np.array(
        [[15, 39, 60], [27, 76, 102], [32, 126, 133], [106, 174, 133], [255, 215, 92]]
    )
    values = [
        np.interp(np.linspace(0, 4, 255), np.arange(5), channel) for channel in anchor.T
    ]
    return np.rint(np.vstack([np.stack(values, axis=1), MISSING])).astype(np.uint8)


LUT = palette()


def shade(logits):
    """Common monotone display function for every input, tile and segment."""
    values = np.asarray(logits, dtype=float)
    out = np.full(values.shape, 255, np.uint8)
    valid = np.isfinite(values)
    out[valid] = np.rint(254 / (1 + np.exp(-np.clip(values[valid], -80, 80)))).astype(
        np.uint8
    )
    return out


def read_panel(source, segments=SEGMENTS, *, training_segments=None):
    """Prepare a report and display data without changing the order of any stack."""
    segments = tuple(segments)
    if (
        len(segments) != 5
        or len(set(segments)) != 5
        or any(not re.fullmatch(r"[0-9]{14}", s) for s in segments)
    ):
        raise ValueError("Expected five distinct 14-digit segment IDs")
    inputs = {}
    for seg in sorted(segments):
        with np.load(Path(source) / (seg + ".npz"), allow_pickle=False) as z:
            keys = ["origin_rc", "truth", *METHODS, *("display_" + m for m in METHODS)]
            if any(z.files.count(k) != 1 for k in keys):
                raise ValueError(f"Missing or duplicate field in segment {seg}")
            data = {k: z[k] for k in keys}
        y = data["truth"]
        if y.ndim != 3 or y.shape[1:] != (SIDE, SIDE) or len(y) == 0:
            raise ValueError(f"Expected a nonempty stack of 128-square tiles in {seg}")
        rc = data["origin_rc"]
        if (
            rc.dtype.kind not in "iu"
            or rc.shape != (len(y), 2)
            or np.any(rc < 0)
            or np.any(rc > 2**31 - 1)
        ):
            raise ValueError(
                f"Expected one nonnegative integer (row, column) pair per tile in {seg}"
            )
        for method in METHODS:
            a = data["display_" + method]
            if a.shape != y.shape or a.dtype != np.uint8:
                raise ValueError(f"Invalid CT display planes for {seg}, {method}")
        inputs[seg] = data
    report = evaluate(
        {s: d["truth"] for s, d in inputs.items()},
        {m: {s: d[m] for s, d in inputs.items()} for m in METHODS},
        tile_ids={s: d["origin_rc"].tolist() for s, d in inputs.items()},
        expected_segments=segments,
        baseline=BASELINE,
        training_segments=training_segments,
    )
    return report, inputs


def planes(data, i):
    """One horizontal 11-panel grayscale strip per tile. No display crop or padding."""
    truth = np.where(data["truth"][i] < 0, 2, data["truth"][i]).astype(np.uint8)
    parts = [truth]
    for m in METHODS:
        parts.extend([data["display_" + m][i], shade(data[m][i])])
    return np.concatenate(parts, axis=1)


def png(img):
    buf = BytesIO()
    img.save(buf, format="PNG", compress_level=6)
    return buf.getvalue()


def fmt(value, delta=False):
    if value is None:
        return "—"
    if delta and 0 < abs(value) < 0.0005:
        return ("+" if value > 0 else "−") + "<.001"
    return (f"{value:+.3f}" if delta and value else f"{value:.3f}").replace("-", "−")


@lru_cache
def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
    except OSError:
        return ImageFont.load_default(size=size)


def summary_png(report, inputs):
    """One first-in-file tile per segment with all-segment and within-segment scores."""
    paper, ink, muted, rule = "#faf9f4", "#15363b", "#405f64", "#c7d2cf"
    w, h = 1660, 1760
    image = Image.new("RGB", (w, h), paper)
    pen = ImageDraw.Draw(image)

    def text(x, y, s, size=20, bold=False, color=ink, anchor="la"):
        pen.text((x, y), s, fill=color, font=font(size, bold), anchor=anchor)

    def rule_at(y):
        pen.line((44, y, w - 44, y), fill=rule, width=2)

    def middle(x, y, s, size=20, bold=False, color=ink):
        text(x, y, s, size, bold, color, "ma")

    counts = report["totals"]
    text(44, 27, "PHerc0139     /     INK PREDICTION", 19, True, "#166860")
    text(
        w - 44,
        27,
        f"{counts['n_tiles']} tiles     ·     {counts['n_supervised']:,} supervised pixels     ·     5 segments",
        19,
        False,
        muted,
        "ra",
    )
    text(43, 63, "Ink scores against the supplied annotations", 45, True)
    text(
        45,
        126,
        "Source and December use the same renderer. Unchanged uses December CT at the original coordinates. Each segment has equal weight.",
        23,
        False,
        muted,
    )
    rule_at(176)
    # The upper table and every image row share the five method-column centres.
    size = 178
    centers = [368 + 193 * i for i in range(7)]
    methods = centers[2:]
    text(45, 198, "Mean across segments", 24, True)
    for j, (m, label) in enumerate(METHODS.items()):
        middle(methods[j], 200, label, 21, True)
    for i, (k, title) in enumerate(
        [
            ("ap", "Average precision   ·   AP"),
            ("auroc", "ROC area   ·   AUROC"),
            ("ap", "Δ AP vs unchanged"),
            ("auroc", "Δ AUROC vs unchanged"),
        ]
    ):
        y = 243 + 35 * i
        text(45, y, title, 21, i < 2, ink if i < 2 else muted)
        for x, m in zip(methods, METHODS):
            if i < 2:
                s = fmt(report["methods"][m]["macro"][k])
            else:
                s = (
                    "reference"
                    if m == BASELINE
                    else fmt(report["comparisons"][m]["macro"][k], True)
                )
            middle(
                x, y, s, 21 if s != "reference" else 17, i < 2, ink if i < 2 else muted
            )
    rule_at(397)
    text(45, 416, "First tile", 21, True)
    text(45, 448, "Origin in row, column", 17, False, muted)
    for x, name in zip(centers, ["Source CT", "Annotation", *METHODS.values()]):
        middle(x, 417, name, 20, True)
    for x, name in zip(centers, ["mean plane", "supplied", *["AP   /   AUROC"] * 5]):
        middle(x, 448, name, 17, False, muted)
    for j, seg in enumerate(report["expected_segments"]):
        top = 488 + 220 * j
        if j:
            rule_at(top - 7)
        data = inputs[seg]
        row = report["methods"][BASELINE]["segments"][seg]
        r, c = data["origin_rc"][0]
        text(45, top + 3, seg, 21, True)
        text(45, top + 39, f"({r}, {c})", 20, False, muted)
        text(45, top + 83, f"{row['n_tiles']} tiles in segment", 18)
        text(45, top + 111, f"{row['n_supervised']:,} supervised", 18)
        prevalence = (
            "—" if row["prevalence"] is None else f"{100 * row['prevalence']:.1f}%"
        )
        text(45, top + 139, prevalence + " positive", 18)
        strip = planes(data, 0)
        parts = np.split(strip, 11, axis=1)
        panels = [
            parts[1],
            np.asarray(LABEL_COLORS, np.uint8)[parts[0]],
            *[LUT[x] for x in parts[2::2]],
        ]
        for x, a in zip(centers, panels):
            tile = Image.fromarray(a).resize((size, size), Image.Resampling.NEAREST)
            image.paste(tile, (x - size // 2, top))
        for x, m in zip(methods, METHODS):
            metrics = report["methods"][m]["segments"][seg]
            middle(
                x,
                top + 182,
                fmt(metrics["ap"]) + "   /   " + fmt(metrics["auroc"]),
                19,
                True,
            )
    rule_at(1589)
    for j, caption in enumerate(["Background", "Marked ink", "Ignored"]):
        x = [45, 230, 412][j]
        pen.rectangle((x, 1613, x + 20, 1633), fill=tuple(LABEL_COLORS[j]))
        text(x + 29, 1610, caption, 18)
    text(587, 1610, "Score display", 18, True)
    text(762, 1610, "0", 18)
    image.paste(Image.fromarray(LUT[None, :255]).resize((222, 19)), (786, 1614))
    text(1018, 1610, "1", 18)
    text(1064, 1610, "Sigmoid of logit, uncalibrated", 18)
    pen.rectangle((1380, 1613, 1400, 1633), fill=tuple(MISSING))
    text(1410, 1610, "Missing score", 18)
    text(
        45,
        1651,
        "Numbers beneath the images use all tiles in each segment. A dash marks an undefined metric. CT uses the supplied 0–255 range.",
        19,
    )
    text(
        45,
        1682,
        "Annotations come from the source scan. Agreement with these labels cannot establish the presence of newly recovered writing.",
        19,
    )
    text(
        45,
        1719,
        "Vesuvius Challenge contributors   ·   Derived data and images CC BY-NC 4.0   ·   OpenAI Codex agents   ·   Original code MIT",
        17,
        False,
        muted,
    )
    return png(image)


def gallery_html(report, inputs):
    """Keep every CT byte, annotation and quantized score locally in one HTML file."""
    tiles = {}
    for seg, data in inputs.items():
        tiles[seg] = [
            b64encode(png(Image.fromarray(planes(data, i)))).decode("ascii")
            for i in range(len(data["truth"]))
        ]
    doc = {
        "report": report,
        "tiles": tiles,
        "methods": METHODS,
        "colors": LUT.tolist(),
        "labels": LABEL_COLORS,
    }
    payload = json.dumps(
        doc, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    return TEMPLATE.replace("__DATA__", payload).encode("utf-8")


def generate(
    source, destination, *, segments=SEGMENTS, training_segments=None, verify=False
):
    """Write a new set of views, or verify an existing set without changing it."""
    root = Path(destination)
    report, inputs = read_panel(source, segments, training_segments=training_segments)
    files = {
        "metrics.json": report_bytes(report),
        "summary.png": summary_png(report, inputs),
        "index.html": gallery_html(report, inputs),
    }
    for name, content in files.items():
        path = root / name
        if (verify or path.exists()) and (
            not path.is_file() or path.read_bytes() != content
        ):
            raise ValueError(
                f"Missing or different {name}. Use a fresh output directory to regenerate."
            )
    if not verify:
        root.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            if not (root / name).exists():
                with (root / name).open("xb") as f:
                    f.write(content)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory of five segment archives")
    parser.add_argument(
        "destination",
        type=Path,
        help="directory for metrics.json, summary.png and index.html",
    )
    parser.add_argument(
        "--segments",
        nargs=5,
        default=SEGMENTS,
        help="fixed roster of five 14-digit IDs",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="require an exact match with the existing output",
    )
    args = parser.parse_args()
    try:
        report = generate(
            args.source, args.destination, segments=args.segments, verify=args.verify
        )
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    print(
        "Verified" if args.verify else "Created",
        report["totals"]["n_tiles"],
        "tile views across five segments",
    )


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'">
<title>PHerc0139 · Ink score comparison</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f8f7f1;color:#14363b;font:15px/1.5 system-ui,sans-serif}
main{width:min(1240px,94%);margin:auto;padding:30px 0}
h1,h2,h3,p,figure{margin:0}
h1{font:normal clamp(30px,4vw,50px)/1.22 Georgia,serif;letter-spacing:-.03em}
h2{font:normal 29px/1.3 Georgia,serif}
button,select,input{font:inherit;cursor:pointer;accent-color:#0d685d}
button,select{padding:8px 12px;color:inherit;background:white;border:1px solid #bacbc7;border-radius:5px;min-height:42px}
button:hover,select:hover{border-color:#287063}
button:disabled{cursor:default;opacity:.4}
button[aria-pressed=true]{color:white;background:#105d55;border-color:#105d55}
:focus-visible{outline:3px solid #d88425;outline-offset:3px}
code,output{font:14px/1.5 ui-monospace,monospace}
.over{font-size:12px;font-weight:700;letter-spacing:.16em;color:#126359;margin-bottom:7px}
header,.line,.guide,.tabs,.switch,.legend,.legend span,.nav,.legend label{display:flex;align-items:center;gap:12px}
header,.line{justify-content:space-between;flex-wrap:wrap}
header{align-items:flex-end;border-bottom:1px solid #b7c9c5;padding-bottom:19px}
header p,.muted,figcaption,footer,.hint,details{font-size:14px;color:#466363}
header p{max-width:410px}
.nav{margin:22px 0 10px;flex-wrap:wrap;align-items:end}
.nav label{display:block;color:#4a6563;font-size:13px;flex:1 1 auto}
.nav select{display:block;font-size:15px;margin-top:3px;color:#163d42;width:100%;min-width:0;font-variant-numeric:tabular-nums}
.nav select#segment{font-family:ui-monospace,monospace}
.nav button{min-width:50px}
.switch{gap:6px}
#place{font-size:14px;color:#325753;margin:0 auto 0 0;align-self:center;padding-top:22px}
#labelStats{font-size:14px;color:#466363;margin:0 0 12px}
.viewer{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:26px;align-items:start}
.dark{background:#102e38;padding:17px;border-radius:8px;color:#fff}
.triptych{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
canvas{display:block;width:100%;aspect-ratio:1;image-rendering:pixelated;background:#1c4354}
.map{position:relative;cursor:crosshair}
.marker{position:absolute;display:none;transform:translate(-50%,-50%);width:10px;height:10px;border:2px solid white;box-shadow:0 0 0 1px #0e233d;border-radius:50%;pointer-events:none}
figcaption{color:#deeeea;margin-bottom:9px;font-size:14px}
#pixel{display:block;color:#d2ebe3;margin-top:13px;min-height:21px}
.legend,.guide,.tabs{flex-wrap:wrap}
.legend{gap:8px 18px;font-size:13px;color:#375455;margin:13px 0}
.legend span,.legend label{gap:6px}
.legend i{display:inline-block;height:12px;width:12px;border-radius:2px}
#ramp{width:94px;background:linear-gradient(90deg,#0f273c,#1b4c66,#207e85,#6aae85,#ffd75c)}
.thumbs{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:9px;margin:11px 0}
.thumbs button{padding:5px;border:1px solid #aec0bc;font-size:14px}
.thumbs button[aria-pressed=true]{background:#105d55;border-color:#105d55}
.thumbs span{display:block;margin:4px 0 0}
.thumbs canvas{border-radius:2px}
.small{font-size:13px}
aside{padding-top:4px}
section.compare{padding-top:25px;border-top:1px solid #c1ccc9;margin-top:24px}
.tabs{gap:5px}
.tabs button{font-size:14px;padding:7px 10px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:15px;margin-top:12px}
th,td{padding:9px 7px;border-bottom:1px solid #d3dcd7;text-align:right}
th[scope=row],th:first-child{text-align:left}
th[scope=row]{font-weight:600}
thead th{font-size:13px;color:#385a5c;vertical-align:bottom}
tr.selected{background:#e0ece6}
aside table{font-size:14px}
aside th,aside td{padding:9px 5px}
aside p{margin:5px 0 16px}
#scope{margin-top:11px}
#pairing{margin-top:10px}
summary{cursor:pointer;font-weight:600}
details{margin-top:14px}
details p{max-width:960px;margin-top:8px}
a{color:inherit}
footer{border-top:1px solid #b7cac6;margin-top:24px;padding-top:14px;font-size:13px}
#warning{color:#97360e}
[hidden]{display:none!important}
@media(max-width:1030px){
.viewer{grid-template-columns:minmax(0,1fr);gap:18px}
aside{display:grid;grid-template-columns:1fr 1.2fr;gap:22px}
aside table{margin-top:0}
header p{max-width:100%}
}
@media(max-width:630px){
body{font-size:14px}
main{padding:18px 0}
header{gap:8px;padding-bottom:12px}
header p,.hint,#labelStats,.muted,details{font-size:13px}
.over{font-size:11px;letter-spacing:.12em}
.nav{gap:10px 6px;margin-top:12px}
.nav label{flex:1 1 calc(50% - 5px);min-width:0}
.nav select{padding:7px 4px;font-size:14px}
#place{padding-top:0}
#labelStats{margin-bottom:8px}
.switch button{min-height:38px;padding:6px 10px}
.dark{padding:10px}
.triptych{gap:7px}
figcaption{font-size:12px;line-height:1.35;min-height:32px;display:flex;align-items:end;margin:0 0 5px}
#pixel{font-size:12px;min-height:36px;line-height:1.5;margin-top:8px}
.legend{gap:5px 12px;font-size:12px;margin:9px 0}
.legend span,.legend label{gap:3px}
.thumbs{gap:4px}
.thumbs button{font-size:clamp(9px,2.7vw,14px);padding:2px 2px 4px}
aside{display:block}
aside table{font-size:13px}
h2{font-size:24px}
section.compare{margin-top:18px;padding-top:16px}
#scores{font-size:13px}
#scores td,#scores th{padding:9px 3px}
#scores th{font-size:12px}
#scores .optional{display:none}
.tabs button{font-size:13px;padding:6px}
}
@media(max-width:365px){.nav label{flex-basis:100%}#scores th,#scores td{font-size:11px}}
@media print{.nav button,.switch,.tabs,#readout{display:none}body{background:white}}
</style>
</head>
<body><main>
<header><div><div class="over">PHerc0139 &nbsp; / &nbsp; OFFLINE GALLERY</div><h1>Compare ink predictions</h1></div>
<p>Each tile shows the same surface under five CT inputs. The annotation comes from the source scan. Score agreement alone cannot establish newly recovered writing.</p></header>
<noscript>Enable local JavaScript to browse this file. The companion summary.png and metrics.json need no JavaScript.</noscript>
<div class="nav">
<label>Segment<select id="segment"></select></label>
<label>Tile · origin row, column<select id="tile"></select></label>
<div id="place"></div>
<div class="switch"><button id="prev" aria-label="Previous tile">←</button><button id="next" aria-label="Next tile">→</button></div>
</div>
<p id="labelStats" aria-live="polite"></p>
<div id="warning" role="alert" hidden>Unable to decode this tile. Open a complete local copy in a browser.</div>
<div class="viewer">
<section>
<div class="dark">
<div class="triptych">
<figure><figcaption id="cthead">CT</figcaption><div class="map"><canvas id="ct" width="128" height="128" tabindex="0" aria-label="CT. Use arrow keys to inspect a pixel."></canvas><i class="marker"></i></div></figure>
<figure><figcaption>Annotation</figcaption><div class="map"><canvas id="truth" width="128" height="128" tabindex="0" aria-label="Supplied annotation"></canvas><i class="marker"></i></div></figure>
<figure><figcaption id="predhead">Score</figcaption><div class="map"><canvas id="pred" width="128" height="128" tabindex="0" aria-label="Model score"></canvas><i class="marker"></i></div></figure>
</div>
<output id="pixel">Select a pixel to inspect the same location in each panel.</output>
</div>
<div class="legend">
<span><i style="background:#0f273c"></i>Background</span><span><i style="background:#ffd75c"></i>Marked ink</span><span><i style="background:#a3adb4"></i>Ignored</span>
<span>Score &nbsp; 0 <i id="ramp"></i> 1</span><span><i style="background:#ee92b3"></i>No score</span>
<label><input type="checkbox" id="mask">Shade ignored scores</label>
</div>
<div class="line"><strong>Choose a CT input</strong><span class="muted">Same scale on every map</span></div>
<div class="thumbs" id="thumbs"></div>
<p class="hint">The previews show scores. Choose one to see its CT plane above. Select any large panel for a shared pixel readout or focus it and use the arrow keys.</p>
</section>
<aside>
<div><div class="over">SELECTED TILE &nbsp; / &nbsp; 128 × 128</div>
<h2>Local ranking</h2>
<p class="muted">AP is average precision. AUROC is the area under the ROC curve. A dash means a metric is undefined.</p>
<p class="muted" id="tileNote"></p>
</div>
<div><table id="local"><thead><tr><th scope="col">CT input</th><th scope="col">AP</th><th scope="col">AUROC</th></tr></thead><tbody></tbody></table>
<details><summary>How to read the maps</summary>
<p>Source uses the earlier CT with the same renderer. Unchanged uses December CT at the original coordinates. Axial, affine and smooth apply their respective transfers before sampling December CT.</p>
<p>CT displays the rounded mean of planes 9, 10 and 11 on the 0 to 255 scale. The score display applies the sigmoid function to each logit and rounds to integer values from 0 to 254. These values are uncalibrated. Higher values indicate stronger model responses. The rankings use the full logits.</p>
<p>Ignored pixels have no usable annotation and make no contribution to any metric. Unavailable predictions appear pink. A single class, missing scores on supervised pixels or no supervision makes tile metrics unavailable.</p></details>
</div>
</aside>
</div>
<section class="compare">
<div class="line"><h2>Paired comparisons</h2>
<div class="tabs" role="group" aria-label="Metric scope"><button id="macro" aria-pressed="true">All segments</button><button id="segmentStats" aria-pressed="false">This segment</button><button id="tileStats" aria-pressed="false">This tile</button></div></div>
<p class="muted" id="scope"></p>
<table id="scores"><thead><tr><th scope="col">CT input</th><th scope="col">AP</th><th scope="col">Δ AP</th><th scope="col">AUROC</th><th scope="col">Δ AUROC</th><th scope="col" class="optional">Within-tile AUROC</th></tr></thead><tbody></tbody></table>
<p class="muted" id="pairing"></p>
<details><summary>Scoring and limitations</summary>
<p>Each difference uses the same labels for both inputs and subtracts Unchanged before rounding. The reference has no reported difference. AP includes all tied observations at each threshold and AUROC gives half credit to ties.</p>
<p>Within a segment the evaluator pools supervised pixels. Overall means give each of the five segments equal weight. A missing segment metric makes the overall mean unavailable. Within-tile AUROC first averages valid two-class tiles equally in each segment, then weights segments equally.</p>
<p>Nearby pixels and tiles can share structure. These descriptive comparisons do not establish statistical independence, training exclusions or performance on a new scroll. The companion metrics.json records counts, individual differences and all defined omission means.</p>
</details>
</section>
<footer>Geometry, CT and annotations by <a href="https://scrollprize.org/data">Vesuvius Challenge contributors</a>. Derived images and results under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>. OpenAI Codex agents generated these comparisons. Original code under MIT.</footer>
</main>
<script>
"use strict";
const data=__DATA__;
const report=data.report,ids=report.expected_segments,methods=Object.keys(data.methods),labels=data.methods;
const el=id=>document.getElementById(id),set=(id,txt)=>{el(id).textContent=txt};
const fmt=x=>x==null?"—":x.toFixed(3);
const signed=x=>x==null?"—":x===0?"0.000":(x<0?"−":"+")+(Math.abs(x)<.0005?"<.001":Math.abs(x).toFixed(3));
const count=n=>n.toLocaleString("en-US");
let seg=ids[0],i=0,active="identity",scope="macro",strip=null,cursor=null,sequence=0;
const flat=ids.flatMap(s=>data.tiles[s].map((_,t)=>[s,t]));
const plane=(p,y,x)=>strip[4*((y*11+p)*128+x)];
const methodIndex=()=>methods.indexOf(active),pair=m=>report.comparisons[m];
function metrics(entry){
 if(scope==="macro")return entry.macro;
 const item=entry.segments[seg];
 return scope==="segmentStats"?item:item.tiles[i];
}
const tile=m=>report.methods[m].segments[seg].tiles[i];
const opt=(target,value,text)=>el(target).add(new Option(text,value));
for(const id of ids)opt("segment",id,id);
for(const m of methods){
 const b=document.createElement("button"),a=document.createElement("canvas"),t=document.createElement("span");
 a.width=a.height=128;a.id="mini-"+m;t.textContent=labels[m];
 b.append(a,t);b.id="choose-"+m;b.onclick=()=>{active=m;refresh()};
 el("thumbs").append(b);
}
function table(id,rows){
 const body=el(id).tBodies[0];body.replaceChildren();
 for(const [m,...numbers] of rows){
  const row=body.insertRow(),name=document.createElement("th");name.scope="row";name.textContent=labels[m];
  row.append(name);if(m===active)row.className="selected";
  numbers.forEach((v,j)=>{const cell=row.insertCell();cell.textContent=v;if(j===4)cell.className="optional"});
 }
}
function tables(){
 const first=tile("identity"),group=report.methods.identity.segments[seg];
 const fraction=first.prevalence==null?"—":(100*first.prevalence).toFixed(1)+"%";
 set("labelStats",count(first.n_supervised)+" supervised · "+count(first.n_positive)+" marked ink · "+count(first.n_ignored)+" ignored");
 set("tileNote","Annotated ink covers "+fraction+" of supervised pixels." );
 if(!first.n_supervised)set("tileNote","This tile has no supervised pixels.");
 else if(!first.n_positive||!first.n_negative)set("tileNote","This tile has only one annotated class. AP and AUROC need both.");
 table("local",methods.map(m=>[m,fmt(tile(m).ap),fmt(tile(m).auroc)]));
 table("scores",methods.map(m=>{
  const v=metrics(report.methods[m]),d=pair(m)?metrics(pair(m)):null;
  return [m,fmt(v.ap),d?signed(d.ap):"ref.",fmt(v.auroc),d?signed(d.auroc):"ref.",fmt(v.within_tile_auroc)];
 }));
 set("scope",scope==="macro"?"Equal segment weights across "+ids.length+" segments and "+flat.length+" tiles. Δ subtracts Unchanged.":scope==="segmentStats"?"Segment "+seg+" · "+group.n_tiles+" tiles · "+count(group.n_supervised)+" supervised pixels. Δ subtracts Unchanged.":"Tile "+(i+1)+" of "+group.n_tiles+" on "+seg+". Δ subtracts Unchanged.");
 set("pairing","Differences use unrounded metrics. AP depends on the fraction of positive annotations.");
 if(scope==="macro"&&pair(active)){
  const v=pair(active).macro.available_only.ap,loo=Object.values(v.leave_one_segment_out).filter(x=>x!==null);
  const s=labels[active]+" AP versus Unchanged across "+v.n+" comparable segments · "+v.wins+" higher, "+v.ties+" tied, "+v.losses+" lower.";
  set("pairing",s+(loo.length===ids.length?" Omitting one segment at a time gives mean differences from "+signed(Math.min(...loo))+" to "+signed(Math.max(...loo))+".":""));
 }
 el("scores").querySelectorAll(".optional").forEach(x=>x.hidden=scope==="tileStats");
 for(const k of ["macro","segmentStats","tileStats"])el(k).setAttribute("aria-pressed",k===scope);
}
function paint(id,which,isScore=false){
 const canvas=el(id),ctx=canvas.getContext("2d"),pixels=ctx.createImageData(128,128),mask=el("mask").checked;
 for(let y=0;y<128;y++)for(let x=0;x<128;x++){
  const value=plane(which,y,x),j=4*(y*128+x);
  const rgb=which===0?data.labels[value]:isScore?(mask&&plane(0,y,x)===2?data.labels[2]:data.colors[value]):[value,value,value];
  pixels.data[j]=rgb[0];pixels.data[j+1]=rgb[1];pixels.data[j+2]=rgb[2];pixels.data[j+3]=255;
 }
 ctx.putImageData(pixels,0,0);
}
function probe(){
 for(const m of document.querySelectorAll(".marker")){
  m.style.display=cursor&&strip?"block":"none";
  if(cursor){m.style.top=(cursor[0]+.5)*100/128+"%";m.style.left=(cursor[1]+.5)*100/128+"%"}
 }
 if(!cursor||!strip){set("pixel","Select a pixel to inspect the same location in each panel.");return}
 const [y,x]=cursor,k=2*methodIndex(),q=plane(k+2,y,x),truth=plane(0,y,x);
 const [y0,x0]=tile("identity").tile_id;
 const s=q===255?"unavailable":"≈ "+(q/254).toFixed(3);
 set("pixel","Row "+(y0+y)+" · Col "+(x0+x)+" · "+["Background","Marked ink","Ignored"][truth]+" · CT "+plane(k+1,y,x)+" · Score "+s);
}
function refresh(){
 for(const m of methods)el("choose-"+m).setAttribute("aria-pressed",m===active);
 set("cthead",labels[active]+" CT");set("predhead",labels[active]+" score");tables();
 if(strip){
  paint("ct",1+2*methodIndex());paint("truth",0);paint("pred",2+2*methodIndex(),true);
  methods.forEach((m,j)=>paint("mini-"+m,2+2*j,true));
 }
 probe();
}
function choose(segment,index){
 seg=segment;i=index;strip=null;cursor=null;
 const seq=++sequence,n=flat.findIndex(([s,t])=>s===seg&&t===i);
 el("prev").disabled=n===0;el("next").disabled=n===flat.length-1;
 set("place","Tile "+(n+1)+" of "+flat.length);
 el("segment").value=seg;el("tile").replaceChildren();
 report.inputs[seg].tile_ids.forEach(([y,x],j)=>opt("tile",j,(j+1)+" · "+y+", "+x));
 el("tile").value=i;
 el("warning").hidden=true;
 document.querySelectorAll("canvas").forEach(a=>a.getContext("2d").clearRect(0,0,128,128));refresh();
 const image=new Image();
 image.onerror=()=>{if(seq===sequence)el("warning").hidden=false};
 image.onload=()=>{
  if(seq!==sequence)return;
  const a=document.createElement("canvas");a.width=128*11;a.height=128;
  const ctx=a.getContext("2d");ctx.drawImage(image,0,0);
  strip=ctx.getImageData(0,0,a.width,a.height).data;refresh();
 };
 image.src="data:image/png;base64,"+data.tiles[seg][i];
 el("prev").onclick=()=>choose(...flat[n-1]);el("next").onclick=()=>choose(...flat[n+1]);
}
el("segment").onchange=()=>choose(el("segment").value,0);
el("tile").onchange=()=>choose(seg,Number(el("tile").value));
el("mask").onchange=refresh;
for(const k of ["macro","segmentStats","tileStats"])el(k).onclick=()=>{scope=k;tables()};
for(const canvas of document.querySelectorAll(".map canvas")){
 canvas.onclick=e=>{
  const b=canvas.getBoundingClientRect();
  const at=x=>Math.min(127,Math.max(0,Math.floor(128*x)));
  cursor=[at((e.clientY-b.top)/b.height),at((e.clientX-b.left)/b.width)];probe();
 };
 canvas.onkeydown=e=>{
  const d={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
  if(d){e.preventDefault();cursor=(cursor||[64,64]).map((v,j)=>Math.min(127,Math.max(0,v+d[j])));probe()}
  else if(e.key==="Escape"){cursor=null;probe()}
 };
}
choose(seg,0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
