# SPDX-License-Identifier: MIT
"""Rebuild the offline PHerc0343P comparison from the two-chunk ZIP and depth_check."""

import argparse
import base64
import hashlib
import json
import tempfile
from html import escape
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import tifffile

import depth_check as d
import zarr_example as example

ROOT = Path(__file__).resolve().parent / "results/zarr"
ARCHIVE = ROOT / "PHerc0343P-chunks.zip"
PAGE = ROOT / "compare.html"
KEY = "scan.zarr/18/14/22"
NAMES = ("full", "partial", "filled")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def measure(archive):
    """Return the unmodified three float32 stacks, each in signed offset order."""
    example.verify(archive)
    stacks = {}
    with tempfile.TemporaryDirectory() as tmp, ZipFile(archive) as kit:
        root = Path(tmp)
        # Write only allowlisted data in new temporary storage. Never run ZIP code.
        for name, info in example.PROVENANCE["source_files"].items():
            raw = kit.read(name)
            check(
                hashlib.sha256(raw).hexdigest() == info["sha256"],
                "Input digest changed",
            )
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        for mode in NAMES:
            if mode == "partial":
                (root / KEY).unlink()
            if mode == "filled":
                # Insert zeros in the source lattice, before trilinear sampling.
                (root / KEY).write_bytes(bytes(128**3))
            out = root / mode
            d.run(
                root / "source.tifxyz",
                out,
                store=root / "scan.zarr",
                window=[81, 72, 6, 6],
                subdivide=20,
                offsets=[-6, 0, 6],
                allow_missing=(mode == "partial"),
            )
            receipt = json.loads((out / "chunks.json").read_bytes())
            check(
                receipt["required_zyx"] == [[18, 14, 22], [18, 15, 22]]
                and receipt["missing_zyx"]
                == ([[18, 14, 22]] if mode == "partial" else []),
                "Unexpected chunk footprint",
            )
            x = tifffile.imread(out / "depth.tif")
            state = tifffile.imread(out / "status.tif")
            valid = tifffile.imread(out / "valid.tif")
            check(
                x.dtype == np.float32 and x.shape == (3, 101, 101),
                "Unexpected CT layout",
            )
            check(
                np.array_equal(valid, np.isfinite(x))
                and np.array_equal(state, np.where(np.isnan(x), 4, 2)),
                "Inconsistent sample masks",
            )
            stacks[mode] = x
    full, partial, filled = (stacks[k] for k in NAMES)
    absent = np.isnan(partial)
    check(
        np.isfinite(full).all() and np.isfinite(filled).all(),
        "Expected two complete renders",
    )
    check(
        np.array_equal(full[~absent], partial[~absent])
        and np.array_equal(full != filled, absent),
        "Changed retained samples or unexpected identity at an affected sample",
    )
    check(
        absent.sum((1, 2)).tolist() == [1433, 2036, 2733]
        and (absent & (filled != 0)).sum((1, 2)).tolist() == [121, 148, 166],
        "Unexpected unavailable or transition counts",
    )
    return stacks


def encode(raw):
    return base64.b64encode(raw).decode("ascii")


def build(archive=ARCHIVE):
    """Create a self-contained HTML document. The ZIP and project stay unchanged."""
    arrays = measure(Path(archive))
    embedded = {
        key: encode(x.astype("<f4", copy=False).tobytes()) for key, x in arrays.items()
    }
    provenance = example.PROVENANCE
    pins = "".join(
        f"<dt>{escape(key)}</dt><dd>{escape(entry['sha256'])}</dd>"
        for key, entry in sorted(provenance["source_files"].items())
    )
    script_hash = encode(hashlib.sha256(SCRIPT.encode()).digest())
    return (
        HTML.replace("~HASH~", script_hash)
        .replace("~PINS~", pins)
        .replace("~DATA~", json.dumps(embedded, separators=(",", ":")))
        .replace("~SCRIPT~", SCRIPT)
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "--archive",
        type=Path,
        default=ARCHIVE,
        metavar="ZIP",
        help="Local verified PHerc0343P-chunks.zip",
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--output", type=Path, metavar="NEW.html", help="Write a new standalone page"
    )
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild and check results/zarr/compare.html exactly",
    )
    args = cli.parse_args()
    try:
        page = build(args.archive).encode("utf-8")
        if args.verify:
            check(PAGE.read_bytes() == page, "Comparison page differs from replay")
            print("Verified comparison", hashlib.sha256(page).hexdigest())
        else:
            check(args.output.suffix.lower() == ".html", "Choose a new .html filename")
            with args.output.open("xb") as f:
                f.write(page)
            print("Created comparison", hashlib.sha256(page).hexdigest())
    except (ValueError, OSError, BadZipFile, KeyError) as exc:
        cli.error(str(exc))


SCRIPT = r"""'use strict';
(() => {
const $ = id => document.getElementById(id);
const payload = JSON.parse($('stacks').textContent);
const names = ['full','partial','filled'];
const side = 101, area = side*side;
const data = names.map(id => {
  const raw = Uint8Array.from(atob(payload[id]), c=>c.charCodeAt(0));
  const view = new DataView(raw.buffer);
  return Float32Array.from({length:area*3}, (_,i)=>view.getFloat32(i*4,true));
});
const fmt = n => n.toLocaleString('en-US');
const images = [...document.querySelectorAll('canvas')];
const layers = [...document.querySelectorAll('#depth button')];
const jumps = [...document.querySelectorAll('#jumps button')];
let z = 1, row = 52, col = 19;
function kind(i) {
  if (Number.isFinite(data[1][i])) return 2;
  return data[2][i] === 0 ? 1 : 0;
}
function select(r,c) {
  row = Math.max(0,Math.min(100,r));
  col = Math.max(0,Math.min(100,c));
  $('row').value=row;
  $('col').value=col;
  const i = z*area + row*side + col;
  const state = kind(i);
  const labels = ['Sampled CT',state===2?'Sampled CT':'Unavailable',
                  ['Mixed with zero','Zero substitute','Sampled CT'][state]];
  const readout = [];
  names.forEach((id,k)=>{
    const marker = $(id+'-aim');
    marker.style.left = (100*(col+.5)/side)+'%';
    marker.style.top = (100*(row+.5)/side)+'%';
    const x=data[k][i];
    const v=Number.isFinite(x)?x.toFixed(3):'NaN';
    $(id+'-value').textContent = v;
    $(id+'-state').textContent = labels[k];
    readout.push(labels[k]+' '+v);
  });
  $('reason').textContent = [
    'This sample uses both chunks. Zero replaces only some neighbors, leaving a nonzero value that can pass for real CT.',
    'All contributing voxels came from the omitted chunk. Zero here is a substitute for missing data.',
    'All contributing voxels came from the retained chunk. The three values agree.'
  ][state];
  $('live').textContent = 'Row '+row+', column '+col+'. '+readout.join('. ')+'.';
}
function show(k) {
  z=k;
  layers.forEach((el,j)=>el.setAttribute('aria-pressed',String(z===j)));
  $('physical').textContent = ['−51.84 µm','On the surface','+51.84 µm'][z];
  const counts=[0,0,0];
  for(let j=0;j<area;j++) counts[kind(z*area+j)]++;
  $('lost').textContent = fmt(counts[0]+counts[1]);
  $('zeros').textContent = fmt(counts[1]);
  $('mixed').textContent = fmt(counts[0]);
  images.forEach((canvas,q)=>{
    const ctx = canvas.getContext('2d');
    const out=ctx.createImageData(side,side);
    for(let j=0;j<area;j++) {
      const x=data[q][z*area+j];
      const g=Math.round(255*Math.max(0,Math.min(1,(x-28)/134)));
      out.data.set(Number.isFinite(x)?[g,g,g,255]:[43,113,204,255],4*j);
    }
    ctx.putImageData(out,0,0);
  });
  select(row,col);
}
images.forEach(canvas=>{
  canvas.addEventListener('click',e=>{
    const b=canvas.getBoundingClientRect();
    select(Math.floor(side*(e.clientY-b.top)/b.height),Math.floor(side*(e.clientX-b.left)/b.width));
  });
  canvas.addEventListener('keydown',e=>{
    const step=e.shiftKey?10:1;
    const d={ArrowUp:[-step,0],ArrowDown:[step,0],ArrowLeft:[0,-step],ArrowRight:[0,step]}[e.key];
    if(d){e.preventDefault();select(row+d[0],col+d[1]);}
  });
});
layers.forEach((item,i)=>item.addEventListener('click',()=>show(i)));
jumps.forEach((item,i)=>item.addEventListener('click',()=>{
  const rc = [[[52,13],[52,19],[45,26]][z],[52,5],[52,50]][i];
  select(...rc);
}));
for(const el of [$('row'),$('col')]) {
  function commit() {
    const v=el.valueAsNumber;
    if(!Number.isInteger(v)||v<0||v>100){select(row,col);return;}
    if(el===$('row'))select(v,col);else select(row,v);
  }
  el.addEventListener('change',commit);
  el.addEventListener('keydown',e=>{if(e.key==='Enter')commit();});
}
show(1);
})();"""


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-~HASH~'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>When a CT chunk is missing · PHerc0343P</title>
<style>
:root{color-scheme:light;--ink:#122f31;--dark:#184c48;--green:#006758;--quiet:#455d60;--line:#ccd7d3;--blue:#1957a1;--orange:#924216}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#f8f9f4;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;padding:24px 28px;margin:auto}
h1,h2,h3,p,figure,dl,dd{margin:0}
header,.toolbar,.flex,.labels,.status,.picker{display:flex;align-items:center;gap:12px}
header,.toolbar,.status,.picker{justify-content:space-between}
header{color:var(--green);padding-bottom:11px;border-bottom:1px solid var(--line);font-size:14px;font-weight:680}
header span:last-child{font-weight:500;color:var(--quiet)}
h1{font:500 clamp(2rem,4.4vw,3.15rem)/1.1 Georgia,serif;letter-spacing:-.038em;margin:19px 0 10px}
.intro{max-width:88ch;color:var(--quiet);font-size:17px;text-wrap:pretty}
strong{font-weight:680;color:var(--ink)}
button,input{font:inherit;font-weight:600;color:var(--ink);border:1px solid #a5b9b3;border-radius:7px;background:#fff;padding:7px 13px;min-height:40px}
button,label,input,summary{cursor:pointer}
button:hover{background:#e7f2ee}
button[aria-pressed=true]{background:var(--dark);border-color:var(--dark);color:#fff}
:focus-visible{outline:3px solid #d96922;outline-offset:3px}
.toolbar{margin:20px 0 10px;flex-wrap:wrap}
.toolbar,.picker{font-size:14px}
.depth,.labels{display:flex;align-items:center;gap:5px}
.depth button{min-width:49px;padding:7px 10px;font-size:15px}
#physical{color:var(--quiet)}
.labels{gap:10px;color:var(--quiet);font-size:13px}
.scale{width:58px;height:12px;border:1px solid #b3bfbf;background:linear-gradient(90deg,#000,#fff)}
.swatch{display:inline-block;background:#2b71cc;height:12px;width:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.panes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
figure{min-width:0;border:1px solid var(--line);border-radius:11px;background:white;padding:11px}
h2{font-size:18px;line-height:1.25;letter-spacing:-.02em}
figure:nth-child(2) h2,figure:nth-child(2) .status span{color:var(--blue)}
figure:nth-child(3) h2{color:var(--orange)}
.tile{position:relative;margin:10px 0 8px;line-height:0;background:#e7e9e4}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated;cursor:crosshair;touch-action:manipulation}
.target{position:absolute;width:16px;height:16px;pointer-events:none;border:2px solid #ffe56c;box-shadow:0 0 0 1.5px #182225,inset 0 0 0 1px #182225;transform:translate(-50%,-50%);border-radius:50%}
.status{line-height:1.3;gap:4px;flex-wrap:wrap}
.status b{font-weight:640;font-size:23px;letter-spacing:-.035em}
.status span{color:var(--quiet);font-size:14px}
.picker{flex-wrap:wrap;margin-top:15px;gap:10px}
#jumps{display:flex;align-items:center;gap:6px}
label{color:var(--quiet)}
input{font-size:16px;width:4.4em;padding:6px;text-align:center;margin-left:4px}
#reason{font-size:16px;margin-top:13px;padding:12px 14px;border-radius:7px;background:#e1efe9;color:#153f39}
.hint{font-size:14px;color:var(--quiet);margin:10px 0 19px}
.counts{display:flex;gap:18px;align-items:baseline;justify-content:space-between;border-top:1px solid var(--line);padding:15px 0}
.counts p{font-size:15px;color:var(--quiet)}
.counts b{color:var(--ink)}
details{padding:14px 0;border-top:1px solid var(--line)}
summary{font-weight:640;color:var(--green)}
details p{color:var(--quiet);margin-top:11px;max-width:87ch}
details,footer{font-size:14px}
dl{font:13px/1.5 monospace;overflow-wrap:anywhere}dt{margin-top:10px;font-weight:600}dd{color:var(--quiet)}
code{font-size:.96em;overflow-wrap:anywhere}
footer{color:var(--quiet);border-top:1px solid var(--line);padding:14px 0}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
@media(max-width:890px){main{padding:20px}.status{display:grid}.toolbar{gap:9px}.panes{gap:8px}.picker{justify-content:flex-start}figure{padding:9px}h2{font-size:16px}.counts{display:grid;gap:5px}}
@media(max-width:620px){
main{padding:14px 12px}header{font-size:12px;gap:4px;padding-bottom:9px}h1{font-size:33px;margin:15px 0 8px}.intro{font-size:15px}
.toolbar{margin:14px 0 9px}.toolbar>.flex{justify-content:space-between;flex-grow:1;gap:5px}.depth button{min-width:43px}.labels{gap:8px}
.panes{gap:6px}figure{padding:6px 0;border-radius:7px}h2,.status{padding:0 4px}h2{font-size:14px}.tile{margin:7px 0}.target{height:11px;width:11px;border-width:1.5px}
.status{gap:2px}.status b{font-size:18px}.status span{font-size:12px}.picker{margin-top:12px}.picker .flex{justify-content:space-between;flex-grow:1}
#jumps{width:100%;gap:5px}#jumps button{font-size:13px;min-height:42px;padding:6px 4px;flex:1}
#reason{font-size:15px;padding:10px;margin:10px 0}.hint{font-size:13px;margin-bottom:13px}.counts{padding:12px 0;gap:6px}
}
@media(max-width:370px){main{padding:10px 7px}h1{font-size:30px}.status span{font-size:11px}header{font-size:11px}.toolbar>.flex{font-size:12px}.depth button{min-width:36px;font-size:14px}.panes{gap:4px}.labels{font-size:12px}#jumps button{font-size:12px}h2{font-size:13px}.picker .flex{gap:4px}}
</style></head>
<body><main>
<header><span>PHerc0343P &nbsp; / &nbsp; CT sampling</span><span>101 × 101 per layer</span></header>
<h1>When a CT chunk goes missing</h1>
<p class="intro">We removed one of two chunks from a copy of this scan window. Filling it with zeros changes <strong>6,202 of 30,603 samples</strong> across three layers. At the boundary, <strong>435</strong> of those samples still give nonzero readings.</p>
<noscript>This offline comparison uses JavaScript to display the three stored CT stacks.</noscript>
<div class="toolbar">
<div class="flex"><strong>Offset in voxels</strong><div class="depth" id="depth" role="group" aria-label="Offset in voxels">
<button aria-pressed="false">−6</button><button aria-pressed="true">0</button><button aria-pressed="false">+6</button></div><span id="physical">On the surface</span></div>
<div class="labels"><span>CT</span><span>28</span><span class="scale"></span><span>162</span><span><i class="swatch"></i>Missing · NaN</span></div>
</div>
<div class="panes">
<figure><h2>Both chunks</h2><div class="tile">
<canvas tabindex="0" width="101" height="101" aria-label="Full CT. Use arrows to move the shared cursor."></canvas><span class="target" id="full-aim"></span>
</div><figcaption class="status"><b id="full-value"></b><span id="full-state"></span></figcaption></figure>
<figure><h2>Masked</h2><div class="tile">
<canvas tabindex="0" width="101" height="101" aria-label="Missing data in blue. Use arrows to move the shared cursor."></canvas><span class="target" id="partial-aim"></span>
</div><figcaption class="status"><b id="partial-value"></b><span id="partial-state"></span></figcaption></figure>
<figure><h2>Zero-filled</h2><div class="tile">
<canvas tabindex="0" width="101" height="101" aria-label="CT after zero substitution. Use arrows to move the shared cursor."></canvas><span class="target" id="filled-aim"></span>
</div><figcaption class="status"><b id="filled-value"></b><span id="filled-state"></span></figcaption></figure>
</div>
<div class="picker">
<div class="flex"><label>Row <input id="row" type="number" inputmode="numeric" min="0" max="100" value="52"></label>
<label>Column <input id="col" type="number" inputmode="numeric" min="0" max="100" value="19"></label></div>
<div id="jumps" role="group" aria-label="Example positions"><button>Mixed edge</button><button>Zero interior</button><button>Unchanged</button></div>
</div>
<p class="sr" role="status" id="live"></p><p id="reason"></p>
<p class="hint">Tap any image or focus it and use the arrow keys. Hold Shift to move by ten. Coordinates start at the upper left at row 0, column 0.</p>
<div class="counts"><h2>This layer</h2>
<p><b id="lost"></b> of 10,201 unavailable</p><p><b id="zeros"></b> replaced by zero</p><p><b id="mixed"></b> mixed with zero</p></div>
<details><summary>What the colors and values mean</summary>
<p>The left view samples the actual CT. The other two views simulate a missing Zarr chunk at Z/Y/X <code>18/14/22</code>. Blue marks every sample that needs even one voxel from that chunk. Its masked value is NaN, meaning unavailable.</p>
<p>In the right view we filled that entire source chunk with zeros <strong>before</strong> trilinear interpolation. The adjacent chunk <code>18/15/22</code> stays intact. Values at the seam combine real voxels with substituted ones. A dark pixel alone cannot tell you which inputs were available.</p>
<p>Each pane uses the same linear gray range of 28–162 and nearest-neighbor display. The readings show original float32 intensities rounded to three decimals, including values beyond that display range. Changing layer keeps the selected row and column. Mixed edge jumps to a nonzero transition on the chosen layer. The other examples use row 52.</p>
<p>With <code>depth_check.py --store</code>, a missing required chunk stops the run by default. Use <code>--allow-missing</code> for an explicit mask or restore the missing source chunk and rerun. This example checks sampling coverage only. It does not establish sheet identity or detect ink.</p>
</details>
<details><summary>Source, method and credit</summary>
<p>PHerc0343P, volume <code>20250521134555</code> at level 0, segment <code>20250902170441</code>. Six by six controls start at row 81, column 72. Twenty bilinear intervals per gap give a 101 × 101 grid including endpoints. Signed offsets follow the interpolated surface normal at 8.64 µm per voxel.</p>
<p>The complete view needs two original 128³ chunks. All views reuse the same geometry and offsets. The comparison embeds three 32-bit CT stacks. OpenAI Codex agents created the local subset, simulated the omission, wrote the software and checked the results. Code is MIT licensed.</p>
<p>Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. <em>Vesuvius Challenge – CT Scans of Herculaneum Papyri.</em> Surface by the Vesuvius Challenge segmentation contributors.</p>
<p>Data and derived views under CC BY-NC 4.0. Source and terms at <code>https://scrollprize.org/data#how-to-cite</code> and <code>https://creativecommons.org/licenses/by-nc/4.0/</code>.</p>
<p>For the original S3 object URLs see <code>provenance.json</code> in <code>PHerc0343P-chunks.zip</code>. The input SHA-256 digests follow.</p>
<dl>~PINS~</dl></details>
<footer>Vesuvius Challenge and contributors · CC BY-NC 4.0 · Offline comparison by OpenAI Codex</footer>
</main><script type="application/json" id="stacks">~DATA~</script>
<script>~SCRIPT~</script></body></html>
"""


if __name__ == "__main__":
    main()
