"""Offline inspection of destination TIFXYZ control grids and v2 support masks."""

from __future__ import annotations

import argparse
import json
from base64 import b64encode
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from selected_support import (
    BUNDLES,
    IN_HULL,
    NEW_SIGNAL,
    OLD_SIGNAL,
    REQUIRED,
    ROOT,
    load_mask,
    read,
    valid_mask,
    zip_grid,
)

HOLE, OUTSIDE, SIGNAL, COLLAPSED, TURN, SEAM, OPEN = range(7)
LABELS = (
    "hole",
    "outside_hull",
    "missing_signal",
    "collapsed",
    "turn",
    "seam",
    "usable",
)
AREA_FLOOR = 0.01  # magnitude of corner cross products, level-0 voxel²
STEP = 20  # demo.py samples per control interval


def incident(mask):
    """True if all four corners of the quad pass."""
    return mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]


def opposed(a, b):
    return np.einsum("...i,...i->...", a, b) <= 0


def classify(xyz, flags):
    """One mutually exclusive code per cell. Preserve the original vertex lattice."""
    if xyz.shape != (*flags.shape, 3) or flags.ndim != 2 or min(flags.shape) == 0:
        raise ValueError("Expected a nonempty H × W × 3 grid and matching mask")
    if not np.array_equal(valid_mask(xyz), flags != 0):
        raise ValueError("Mask and grid disagree on holes")
    if np.any((flags != 0) & ((flags & 1) == 0)) or np.any(flags > REQUIRED):
        raise ValueError("Unknown support code")
    codes = np.full((flags.shape[0] - 1, flags.shape[1] - 1), HOLE, np.uint8)
    codes[incident(flags != 0)] = OUTSIDE
    codes[incident((flags & IN_HULL) != 0)] = SIGNAL
    ok = incident(flags == REQUIRED)
    if not np.any(ok):
        return codes
    codes[ok] = OPEN
    # Placeholder coordinates on rejected cells never enter an accepted comparison.
    p = np.where((flags == REQUIRED)[..., None], xyz, 0).astype(np.float64)
    du, dv = np.diff(p, axis=1), np.diff(p, axis=0)
    nw, ne, sw, se = normals = (
        np.cross(du[:-1], dv[:, :-1]),
        np.cross(du[:-1], dv[:, 1:]),
        np.cross(du[1:], dv[:, :-1]),
        np.cross(du[1:], dv[:, 1:]),
    )
    for n in normals:
        codes[ok & (np.einsum("...i,...i->...", n, n) <= AREA_FLOOR**2)] = COLLAPSED
    ok = codes == OPEN
    for a, b in combinations(normals, 2):
        codes[ok & opposed(a, b)] = TURN
    # Mark both sides, comparing the same point on each side of a shared edge.
    ok = codes == OPEN
    lr = (
        ok[:, :-1]
        & ok[:, 1:]
        & (opposed(ne[:, :-1], nw[:, 1:]) | opposed(se[:, :-1], sw[:, 1:]))
    )
    tb = ok[:-1] & ok[1:] & (opposed(sw[:-1], nw[1:]) | opposed(se[:-1], ne[1:]))
    codes[:, :-1][lr] = codes[:, 1:][lr] = SEAM
    codes[:-1][tb] = codes[1:][tb] = SEAM
    return codes


def summed(codes):
    """Integral image of blocked cells, indexed by vertex row and column."""
    return (
        np.pad(codes != OPEN, ((1, 0), (1, 0)))
        .cumsum(0, dtype=np.int32)
        .cumsum(1, dtype=np.int32)
    )


def windows(prefix, n):
    """Boolean placement map indexed by the upper-left control vertex."""
    if n < 2 or n % 2:
        raise ValueError("Choose an even number of quads per side, at least 2")
    if n >= min(prefix.shape):
        return np.zeros((0, 0), dtype=bool)
    return prefix[n:, n:] - prefix[:-n, n:] - prefix[n:, :-n] + prefix[:-n, :-n] == 0


def largest(prefix):
    lo, hi = 0, (min(prefix.shape) - 1) // 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if windows(prefix, 2 * mid).any():
            lo = mid
        else:
            hi = mid - 1
    return 2 * lo


def vertex(xyz, flags, rc):
    r, c = map(int, rc)
    if not (0 <= r < flags.shape[0] and 0 <= c < flags.shape[1]):
        raise ValueError("Requested row or column outside grid")
    f = int(flags[r, c])
    issues = (
        ["hole"]
        if not f
        else [
            name
            for bit, name in [
                (IN_HULL, "outside_hull"),
                (OLD_SIGNAL, "old_zero"),
                (NEW_SIGNAL, "new_zero"),
            ]
            if not f & bit
        ]
    )
    return {
        "rc": [r, c],
        "uv": [c, r],
        "xyz": xyz[r, c].tolist() if f else None,
        "barriers": issues,
    }


def inspect(xyz, flags, cells=24, at=None):
    codes = classify(xyz, flags)
    prefix = summed(codes)
    at = tuple((i - 1) // 2 for i in flags.shape) if at is None else at
    probe = vertex(xyz, flags, at)
    starts = np.argwhere(windows(prefix, cells))
    patch = None
    if len(starts):
        d = starts + cells // 2 - at
        r, c = map(int, starts[np.argmin(np.einsum("ij,ij->i", d, d))])
        center = (r + cells // 2, c + cells // 2)
        patch = {
            "center": vertex(xyz, flags, center),
            "start_rc": [r, c],
            "stop_rc_exclusive": [r + cells + 1, c + cells + 1],
            "villa_window": [r, c, cells, STEP] if cells * STEP <= 8192 else None,
        }
    return codes, {
        "shape_rc": list(flags.shape),
        "query": probe,
        "quads": dict(
            zip(LABELS, np.bincount(codes.ravel(), minlength=len(LABELS)).tolist())
        ),
        "cells": cells,
        "placements": len(starts),
        "largest_even_cells": largest(prefix),
        "patch": patch,
    }


def load(archive, sample, entry, row, cells=24, at=None):
    xyz, meta = zip_grid(archive, row)
    flags = load_mask(row)
    codes, result = inspect(xyz, flags, cells, at)
    info = {
        "sample": sample,
        "segment": row["segment"],
        "target": entry["target"],
        "method": entry["method"],
        "archive": entry["archive"],
        "directory": row["directory"],
        "scale": meta["scale"],
        "mapped": row["vertices"],
        "supported": row["kept"],
        "coverage": row["status"],
        **result,
    }
    return info, xyz, flags, codes


def grids(sample=None, segment=None, cells=24, at=None):
    manifest = read(ROOT / "masks.json")["samples"]
    if sample is not None and sample not in manifest:
        raise ValueError("Unknown sample. Use --list to view the available grids.")
    for name, entry in manifest.items():
        if sample is not None and name != sample:
            continue
        with ZipFile(BUNDLES / entry["archive"]) as archive:
            for row in entry["grids"]:
                if segment is None or segment == row["segment"]:
                    yield load(archive, name, entry, row, cells, at)


def get_grid(sample, segment, cells=24, at=None):
    result = next(grids(sample, segment, cells, at), None)
    if result is None:
        raise ValueError("Unknown segment. Use --list to view the available grids.")
    return result


def atlas(info, xyz, flags, codes):
    """Embed values losslessly. No server, font, library or other resource is needed."""
    data = dict(info)
    for key, array in [
        ("vertices", xyz.astype("<f4", copy=False)),
        ("flags", flags),
        ("codes", codes),
    ]:
        data[key] = b64encode(array.tobytes()).decode("ascii")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return HTML.replace("__PAYLOAD__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", nargs="?")
    parser.add_argument("segment", nargs="?")
    parser.add_argument(
        "--list", action="store_true", help="summarize every grid or one sample"
    )
    parser.add_argument(
        "--cells", type=int, default=24, help="even number of quads per side"
    )
    parser.add_argument(
        "--at",
        metavar=("ROW", "COLUMN"),
        type=int,
        nargs=2,
        help="zero-based control vertex",
    )
    parser.add_argument(
        "--html", type=Path, help="write a standalone interactive atlas"
    )
    args = parser.parse_args()
    try:
        if args.list:
            if args.html or args.at or args.segment:
                parser.error("--list only accepts an optional sample and --cells")
            rows = []
            for info, *_ in grids(args.sample, cells=args.cells):
                rows.append(
                    {
                        k: info[k]
                        for k in (
                            "sample",
                            "segment",
                            "target",
                            "shape_rc",
                            "coverage",
                            "quads",
                            "placements",
                            "largest_even_cells",
                        )
                    }
                    | {
                        "center_rc": info["patch"]["center"]["rc"]
                        if info["patch"]
                        else None
                    }
                )
            output = {
                "cells": args.cells,
                "grids": len(rows),
                "with_patch": sum(r["placements"] > 0 for r in rows),
                "rows": rows,
            }
        else:
            if not args.segment:
                parser.error("provide SAMPLE SEGMENT or --list")
            output, xyz, flags, codes = get_grid(
                args.sample, args.segment, args.cells, args.at
            )
            if args.html:
                with args.html.open("x", encoding="utf-8") as f:
                    f.write(atlas(output, xyz, flags, codes))
        print(json.dumps(output, allow_nan=False, indent=2))
    except (ValueError, OSError) as e:
        parser.error(str(e))


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Papyrus surface atlas</title>
<style>
*{box-sizing:border-box}
body{max-width:1310px;margin:auto;padding:32px 4%;background:#f7f5ed;color:#193a3c;font:15px/1.5 system-ui,sans-serif}
header,article,.metrics,.line,form,.legend{display:flex;align-items:center;justify-content:space-between;gap:16px}
header{border-bottom:1px solid #b9c8c2;padding-bottom:18px}
h1,h2,p{margin:0}
h1{font:normal clamp(32px,4vw,54px)/1.16 Georgia,serif;letter-spacing:-1px}
h2{font-size:18px}
.overline,label,.minor,footer{font-size:13px;color:#506964}
.overline{font-size:11px;letter-spacing:2px;text-transform:uppercase;font-weight:bold;margin-bottom:6px}
code,b,output,input{font:500 14px/1.5 ui-monospace,monospace;font-variant-numeric:tabular-nums}
code{overflow-wrap:anywhere}
.metrics{margin:19px 0 28px;justify-content:flex-start;gap:5vw;flex-wrap:wrap}
.metrics b{display:block;font-size:24px;letter-spacing:-1px}
article{align-items:flex-start;gap:28px}
section{flex:1;min-width:0}
aside{width:332px;flex-shrink:0}
.map{padding:22px 22px 12px;background:#102a33;color:#d6e3de;border-radius:8px}
.line{gap:6px;font-size:12px;flex-wrap:wrap}
canvas{display:block;margin:14px auto;cursor:crosshair;image-rendering:pixelated;touch-action:manipulation}
.legend{gap:8px 18px;flex-wrap:wrap;justify-content:flex-start;margin:14px 0;font-size:13px}
.legend i{display:inline-block;width:11px;height:11px;margin-right:6px;border-radius:2px}
input,button{border:1px solid #adc0ba;font:inherit;color:inherit;padding:7px;border-radius:4px;width:100%;background:white}
input{display:block;margin-top:3px;color:#193a3c;font-weight:600;font-size:16px}
button{cursor:pointer;background:#165e56;color:white;border:0;padding:9px;font-size:14px}
button:disabled{opacity:.58;cursor:default}
form{margin:14px 0;gap:9px;align-items:flex-end}label{flex:1;min-width:0}
:focus-visible{outline:3px solid #d58a2d;outline-offset:3px}
output{display:block;margin:3px 0 10px;overflow-wrap:anywhere}
.card{background:#e4eee5;border-radius:6px;padding:16px;margin-top:16px}
.warn{background:#fbe7ca;color:#774712}
.card p{margin:6px 0 10px;font-size:14px}
#status{padding:6px 0;font-size:14px}
details{margin:16px 0 0;font-size:14px}summary{cursor:pointer;font-weight:600}
details p{margin-top:6px}
footer{border-top:1px solid #b9c8c2;margin-top:28px;padding-top:15px}a{color:inherit}
@media(max-width:840px){header,article{display:block}.metrics{gap:12px 24px}.metrics b{font-size:21px}aside{width:100%;margin-top:24px}header div+div{margin-top:10px}body{padding-top:16px}}
</style>
<header>
<div><p class="overline">Papyrus surface atlas &nbsp; / &nbsp; Offline</p><h1 id="title"></h1></div>
<div class="minor">Destination <code id="target"></code><br>Segment <code id="segment"></code></div>
</header>
<div class="metrics" id="stats"></div>
<article>
<section>
<div class="map">
<div class="line"><span>U &nbsp;→ &nbsp;Column</span><span id="cols"></span></div>
<canvas id="map" tabindex="0" aria-label="Quad map. Click a vertex or use arrow keys to move."></canvas>
<div class="line"><span>V &nbsp;↓ &nbsp;Row</span><span id="rows"></span></div>
</div>
<div class="legend" id="legend"></div>
<p class="minor">Select a point on the map or use the arrow keys. The white ring marks the requested vertex. The yellow outline shows the nearest complete square at the chosen size.</p>
<details><summary>What can block a square?</summary>
<p>Each quad needs four mapped vertices inside the training hull with nonzero coarse CT in both volumes. A hole takes precedence, followed by the hull and signal checks. A collapsed corner, a sharp normal change within a quad or a reversal across an edge also blocks placement. These are geometric warnings. Passing these checks does not establish registration accuracy.</p></details>
</section>
<aside>
<h2>Find a window</h2>
<form id="lookup">
<label>Row <input id="row" type="number" required min="0"></label>
<label>Column <input id="col" type="number" required min="0"></label>
<label>Quads / side <input id="size" type="number" required min="2" step="2"></label>
</form>
<button type="submit" form="lookup">Look up vertex</button>
<div aria-live="polite">
<p id="status"></p>
<span class="minor">Requested vertex · U, V</span><output id="uv"></output>
<span class="minor">Destination · X, Y, Z in level-0 voxels</span><output id="xyz"></output>
<div class="card" id="result"><h2 id="headline"></h2>
<p id="count"></p><div id="patch">
<span class="minor">Centre · U, V</span><output id="center"></output>
<span class="minor">Centre · X, Y, Z</span><output id="point"></output>
<span class="minor">Python control grid slice</span><output id="slice"></output>
<span class="minor">Villa · row, column, quads, step</span><output id="villa"></output>
</div><button id="jump" type="button"></button>
</div>
</div>
</aside>
</article>
<footer>Derived from <a href="https://scrollprize.org/data">Vesuvius Challenge</a> contributor grids, transferred and screened by OpenAI Codex agents. <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>. No CT is loaded. Coordinates index this archive member only.<br><code id="member"></code></footer>
<script>
"use strict";
const data=__PAYLOAD__;
const el=id=>document.getElementById(id), set=(id,value)=>{el(id).textContent=value};
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)), fmt=n=>n.toLocaleString("en-US");
const [h,w]=data.shape_rc, flags=bytes(data.flags), codes=bytes(data.codes);
const xyz=new DataView(bytes(data.vertices).buffer);
const coords=(r,c)=>flags[r*w+c] ? [0,4,8].map(k=>xyz.getFloat32((r*w+c)*12+k,true)).join(", ") : "No mapped coordinate";
const names=["Hole","Outside hull","No signal","Collapsed","Turn","Seam","Usable"];
const colors=["#253e49","#64798e","#ba88c7","#ed7755","#ff9a77","#e6ad59","#55bfaa"];
const map=el("map"), ctx=map.getContext("2d"), bg=document.createElement("canvas");
bg.width=Math.max(1,w-1);bg.height=Math.max(1,h-1);
const paint=bg.getContext("2d"), prefix=new Int32Array(w*h);
for(let r=0;r<h-1;r++)for(let c=0;c<w-1;c++){
 const k=codes[r*(w-1)+c],i=(r+1)*w+c+1;
 paint.fillStyle=colors[k];paint.fillRect(c,r,1,1);
 prefix[i]=prefix[i-1]+prefix[i-w]-prefix[i-w-1]+(k!==6);
}
const max=data.largest_even_cells;
let [r,c]=data.query.rc, n=data.cells, best=null;
set("title",data.sample);set("target",data.target+" · "+data.method);set("segment",data.segment);
document.title=data.sample+" / "+data.segment+" · Surface atlas";
set("member",data.archive+" / "+data.directory);
set("cols","0 – "+(w-1));set("rows","0 – "+(h-1));
for(const [label,value] of [["Control grid · rows × columns",h+" × "+w],["Supported / mapped vertices",fmt(data.supported)+" / "+fmt(data.mapped)],["Usable quads",fmt(data.quads.usable)],["Largest even square",max?max+" × "+max:"None"]]){
 const block=document.createElement("div"),b=document.createElement("b");
 block.className="minor";b.textContent=value;block.append(b,label);el("stats").append(block);
}
const counts=Object.values(data.quads);
for(const k of [6,0,1,2,3,4,5]){
 if(!counts[k])continue;
 const span=document.createElement("span"),i=document.createElement("i");
 i.style.background=colors[k];span.append(i,names[k]+" "+fmt(counts[k]));el("legend").append(span);
}
function draw(){
 const width=Math.max(1,w-1),height=Math.max(1,h-1);
 const scale=Math.min((map.parentElement.clientWidth-50)/width,480/height);
 const px=window.devicePixelRatio||1;
 map.width=Math.max(1,Math.round(width*scale*px));map.height=Math.max(1,Math.round(height*scale*px));
 map.style.width=map.width/px+"px";map.style.height=map.height/px+"px";
 ctx.imageSmoothingEnabled=false;ctx.drawImage(bg,0,0,map.width,map.height);
 const sx=map.width/width,sy=map.height/height;
 if(best){
  for(const [color,weight] of [["#142e37",4],["#ffe572",2]]){
   ctx.strokeStyle=color;ctx.lineWidth=weight*px;
   ctx.strokeRect(best[1]*sx,best[0]*sy,n*sx,n*sy);
  }
 }
 ctx.beginPath();ctx.arc(c*sx,r*sy,5*px,0,2*Math.PI);
 ctx.fillStyle="#142e37";ctx.fill();ctx.strokeStyle="#fff";ctx.lineWidth=2*px;ctx.stroke();
}
function update(){
 el("row").value=r;el("col").value=c;el("size").value=n;
 let min=Infinity,total=0;best=null;
 for(let a=0;a<h-n;a++)for(let b=0;b<w-n;b++){
  const i=a*w+b;
  if(prefix[i+n*w+n]-prefix[i+n]-prefix[i+n*w]+prefix[i])continue;
  total++;
  const dist=(r-a-n/2)**2+(c-b-n/2)**2;
  if(dist<min){min=dist;best=[a,b];}
 }
 const f=flags[r*w+c], reasons=f?[[2,"Outside training hull"],[4,"Source zero"],[8,"Target zero"]].filter(([bit])=>!(f&bit)).map(x=>x[1]):["Hole"];
 set("status",(data.coverage==="sparse"?"Sparse grid · ":"")+(reasons.join(" · ")||"Vertex passes support mask"));
 set("uv",[c,r].join(", "));set("xyz",coords(r,c));
 el("result").classList.toggle("warn",!best);el("patch").hidden=!best;
 set("headline",best?(min?"Nearest complete square":"Complete at this vertex"):"No complete square");
 set("count",fmt(total)+" placements for "+n+" × "+n+" quads."+(best?"":" The requested size is unchanged."));
 el("jump").disabled=best?min===0:!max;
 if(best){
  const [a,b]=best,y=a+n/2,x=b+n/2;
  set("center",x+", "+y);set("point",coords(y,x));
  set("slice","grid["+a+":"+(a+n+1)+", "+b+":"+(b+n+1)+"]");
  set("villa",n*20<=8192?[a,b,n,20].join(" "):"Exceeds Villa demo limit");
  set("jump",min?"Go to suggested centre":"Already at centre");
 }else set("jump",max?"Try "+max+" × "+max+" quads":"No even square fits");
 draw();
}
el("row").max=h-1;el("col").max=w-1;el("size").max=Number.MAX_SAFE_INTEGER-1;
el("lookup").onsubmit=e=>{e.preventDefault();r=Number(el("row").value);c=Number(el("col").value);n=Number(el("size").value);update()};
el("jump").onclick=()=>{if(best){r=best[0]+n/2;c=best[1]+n/2}else n=max;update()};
map.onclick=e=>{const box=map.getBoundingClientRect();r=Math.round((e.clientY-box.top)/box.height*(h-1));c=Math.round((e.clientX-box.left)/box.width*(w-1));update()};
map.onkeydown=e=>{
 const d={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
 if(d){e.preventDefault();r=Math.max(0,Math.min(h-1,r+d[0]));c=Math.max(0,Math.min(w-1,c+d[1]));update()}
};
window.addEventListener("resize",draw);update();
</script>
</html>
"""

if __name__ == "__main__":
    main()
