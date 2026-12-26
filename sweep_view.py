"""Build a self-contained offline w029 field inspector and score TIFF comparator."""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from eight_data import digest, read, require
from p2_rank import rank

from w029_eval import load, targets
from w029_support import ROOT

MODES = ("single", "mirror", "weave", "diagonal", "full")


def pack(ct, scores, valid, mask, y):
    """Store five 12-bit display planes, four flag bits and original plane 10.

    Each field has nine byte planes. The last three carry high nibbles in
    low/high pairs, with the flags in the last slot. No out-of-mask marks.
    """
    require(
        ct.dtype == np.uint8
        and ct.shape == (128, 128)
        and len(scores) == 5
        and all(a.shape == ct.shape and a.dtype == bool for a in (valid, mask, y))
        and not np.any(mask & ~valid),
        "Unexpected field geometry",
    )
    require(
        all(
            a.shape == ct.shape
            and a.dtype == np.float32
            and a.min() >= 0
            and a.max() <= 1
            for a in scores
        ),
        "Unexpected scores",
    )
    q = np.rint(np.stack(scores).astype(float) * 4095).astype("u2")
    flags = valid.astype("u1") + 2 * mask + 4 * (mask & y)
    high = q >> 8
    data = np.stack(
        (ct, *q, high[0] + 16 * high[1], high[2] + 16 * high[3], high[4] + 16 * flags)
    ).astype("u1")
    return base64.b64encode(data.tobytes()).decode("ascii")


def payload(ct_path, folder, cache):
    """Check local receipts and field AP before encoding display-only data."""
    origins, valid, maps, _ = load(folder)
    with np.load(ct_path, allow_pickle=False) as f:
        ct = f["ct"]
        require(
            ct.shape == (42, 21, 128, 128)
            and ct.dtype == np.uint8
            and digest(ct) == read(ROOT / "ct.json")["ct"]
            and np.array_equal(f["origins"], origins)
            and np.array_equal(f["valid"], valid)
            and np.array_equal(ct[:, 2:19].any(axis=1), valid),
            "Different CT inputs",
        )
    known = read(ROOT / "marks.json")
    y, mask, _, receipt = targets(cache, origins, valid, fetch=False)
    require(receipt == known, "Different label version")
    metrics = read(ROOT / "metrics.json")
    protocol = read(ROOT / "protocol.json")

    def summary(row, t, ok, scores):
        truth = t[ok]
        require(
            (len(truth), int(truth.sum())) == (row["n"], row["positives"]),
            "Mismatched support",
        )
        ap = {}
        for k in MODES:
            expected = row[k]["ap"]
            observed = rank(truth, scores[k][ok])["ap"]
            require(
                expected == observed
                or (
                    expected is not None
                    and observed is not None
                    and abs(expected - observed) < 2e-14
                ),
                "Changed AP for " + k,
            )
            ap[k] = expected
        return {"n": row["n"], "pos": row["positives"], "ap": ap}

    fields = []
    for i, (origin, row) in enumerate(zip(origins, metrics["fields"], strict=True)):
        require(list(origin) == row["origin"], "Reordered fields")
        scores = {k: maps[k][i] for k in MODES}
        fields.append(
            {
                **summary(row, y[i], mask[i], scores),
                "rc": list(origin),
                "pixels": pack(
                    ct[i, 10], list(scores.values()), valid[i], mask[i], y[i]
                ),
            }
        )
    mixed = [i for i, row in enumerate(fields) if 0 < row["pos"] < row["n"]]

    def change(i):
        ap = fields[i]["ap"]
        return ap["weave"] - ap["mirror"]

    wins = sum(change(i) > 0 for i in mixed)
    losses = sum(change(i) < 0 for i in mixed)
    require((wins, losses, len(mixed)) == (7, 14, 21), "Unexpected field results")
    return {
        "fields": fields,
        "loss": min(mixed, key=change),
        "gain": max(mixed, key=change),
        "centers": [origins.index(tuple(rc)) for rc in protocol["centers_rc"]],
        "pooled": summary(metrics["pooled"], y, mask, maps),
    }


HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>Ink score inspector · PHerc1667</title>
<style>
:root{color-scheme:dark;--bg:#0b121a;--ink:#f0f4f6;--sub:#b7c8d3;--line:#344758;--teal:#79e3c6;--loss:#ffad84;--gold:#ffe373}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
[hidden]{display:none!important}main{max-width:1420px;margin:auto;padding:24px clamp(14px,3vw,48px)}
h1{font:normal clamp(30px,3vw,42px)/1.15 Georgia,serif;margin:10px 0}
p{margin:6px 0;color:var(--sub)}b,strong{color:var(--ink)}small,.small,summary{font-size:14px;color:var(--sub)}
nav,.line,.control,.files,.legends,header,.options{display:flex;gap:10px;align-items:center;flex-wrap:wrap}header{justify-content:space-between;border-bottom:1px solid var(--line);padding-bottom:17px}
.eyebrow{font-size:13px;font-weight:750;color:var(--teal);letter-spacing:.12em}button,select,input::file-selector-button{font:inherit;color:inherit;background:#14222f;border:1px solid #486073;border-radius:7px;min-height:39px;padding:6px 11px;cursor:pointer}
button:hover,select:hover,button[aria-pressed=true]{background:#1a3c3d;border-color:var(--teal);color:var(--teal)}button:disabled{opacity:.4;cursor:default}
:focus-visible{outline:3px solid #fff;outline-offset:3px}select{max-width:100%}#field{min-width:0;flex:1}
#examples,#local{padding:14px 0 11px}nav button{font-weight:650}.lead{margin:0 0 16px;font-size:clamp(16px,1.45vw,21px)}
.gain{color:var(--teal)}.loss{color:var(--loss)}.gold{color:var(--gold)}.line{justify-content:space-between}.control{flex:1;min-width:min(100%,371px);max-width:560px;flex-wrap:nowrap}.quick{display:flex;gap:7px;flex-wrap:wrap}
.quick button{font-size:14px;min-height:37px}.options{margin-top:9px;gap:18px}.options label{cursor:pointer;display:flex;align-items:center;gap:6px;font-size:14px}input[type=checkbox]{accent-color:var(--teal);width:17px;height:17px}
.files{margin:16px 0}.files label{display:flex;flex-wrap:wrap;align-items:center;gap:14px;color:var(--teal);font-weight:bold;min-width:0}.files input{max-width:100%;font-size:15px;color:var(--sub)}#error{color:var(--loss)}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:clamp(8px,1.1vw,18px);margin:12px 0}
.grid.mine{grid-template-columns:repeat(3,minmax(0,1fr))}
figure{margin:0;min-width:0}.head{display:flex;align-items:center;justify-content:space-between;gap:4px;min-height:47px;font-weight:650;font-size:clamp(14px,1.35vw,19px)}.head select{color:var(--teal);padding:5px 7px;font-size:inherit;font-weight:650;background:#0f1a26;min-width:0}
.head small{white-space:nowrap;font-size:clamp(12px,1.2vw,16px)}.image{position:relative;background:#24313e;line-height:0}.image canvas{display:block;image-rendering:pixelated;width:100%;cursor:crosshair;touch-action:pan-y;aspect-ratio:1}.mine canvas{aspect-ratio:auto}.grid:not(.mine) #diffFig{order:-1}
.cursor{position:absolute;pointer-events:none;transform:translate(-50%,-50%);border-radius:50%;width:13px;height:13px;border:1px solid white;box-shadow:0 0 0 1px black,inset 0 0 0 1px black}.output{color:var(--sub);display:flex;gap:9px 22px;flex-wrap:wrap;font-size:15px;padding:13px 0;border-block:1px solid var(--line)}.output b{font-variant-numeric:tabular-nums}
.legends{gap:9px 18px;padding:12px 0;font-size:14px;color:var(--sub)}.key{display:inline-flex;align-items:center;gap:6px}
.chip{display:inline-block;width:15px;height:15px;border:1px solid #8595a4;background:var(--color)}
.bar{display:inline-block;width:126px;height:12px;background:linear-gradient(90deg,#0a1220,#205473,#29928e,#aad381,#ffefa3)}.diff{background:linear-gradient(90deg,#ffad84,#111b28,#59e4d2)}.note{font-size:14px}
#result{font-size:17px;color:var(--ink);margin:8px 0 2px}summary{cursor:pointer;font-weight:650}details{border-top:1px solid var(--line);margin:8px 0 0;padding-top:14px}
details p,footer{font-size:14px;max-width:1050px}footer{color:var(--sub);padding:20px 0 4px}code{font-size:.94em}h2{font-size:23px;margin:0 0 6px}
@media(max-width:840px){.grid,.grid.mine{grid-template-columns:repeat(2,minmax(0,1fr))}#ctFig{order:3}#marksFig{order:4}.grid:not(.mine) #diffFig{order:3}.grid.mine #diffFig{order:5;grid-column:1/-1;width:calc((100% - 8px)/2);justify-self:center}.head{font-size:16px}.head small{font-size:14px}.quick{gap:5px}.options{gap:6px 15px}main{padding-top:13px}}
@media(max-width:520px){.eyebrow{font-size:11px}header{gap:4px;padding-bottom:12px}nav{width:100%;flex-wrap:nowrap}nav button{flex:1;font-size:14px}.quick{display:grid;grid-template-columns:1fr 1fr;width:100%}.control{width:100%;gap:6px}#field{font-size:14px;padding-left:4px}.head{font-size:15px;min-height:45px}.head select{padding:4px;max-width:62%}.head small{font-size:12px}.lead{margin-bottom:10px}.output{font-size:14px;gap:6px 14px}.legends{gap:7px 11px}#result{font-size:15px}.options label{font-size:13px}.grid{margin:6px 0}.head select{font-size:14px}.head b{font-size:13px}.files{align-items:stretch;flex-direction:column}.files label{display:block}.files input{display:block;margin-top:4px}}
#rankTable{max-width:800px;padding-top:12px}
.rankRow{display:grid;grid-template-columns:.8fr 1.2fr 1fr 1fr 1.1fr;text-align:right;align-items:center;width:100%;gap:0;padding:8px 10px;border:none;border-bottom:1px solid var(--line);border-radius:0}
.rankRow span:first-child{text-align:left}.rankRow:nth-child(even){background:var(--bg)}.rankRow:hover,.rankRow[aria-pressed=true]{background:#1a3c3d}
#rankNote{font-size:15px}#peak{font-size:14px;min-height:33px;padding:4px 8px}
@media(max-width:530px){.rankRow{font-size:12px;padding:8px 2px;min-height:40px}#peak{font-size:13px}.rankRow span:nth-child(2){padding-right:4px}}
@media(max-width:365px){#ctFig .head small{display:none}.rankRow{font-size:11px}}
</style></head>
<body><main>
<header><div><div class="eyebrow">INK SCORE INSPECTOR &nbsp; / &nbsp; OFFLINE</div>
<h1 id="title">PHerc1667 · w029</h1></div><nav aria-label="Data source"><button id="demoTab" aria-pressed="true">42 study fields</button><button id="fileTab" aria-pressed="false">Your TIFFs</button></nav></header>
<noscript>Enable JavaScript in a local browser to compare the included fields.</noscript>
<section id="examples">
<p class="lead" id="headline"></p>
<div class="line"><div class="control"><button id="prev" aria-label="Previous field">←</button><select id="field" aria-label="Study field"></select><button id="next" aria-label="Next field">→</button></div>
<div class="quick"><button id="loss" class="loss">Largest loss</button><button id="gain" class="gain">Largest gain</button><button id="center0">Center 1</button><button id="center1">Center 2</button></div></div>
<p class="note" id="selection"></p>
<div class="line"><div class="options"><label><input type="checkbox" id="only" checked>Scored area only</label><label><input type="checkbox" id="outline">Outline marks</label><label><input type="checkbox" id="change">Change instead of CT</label></div>
<p id="result" aria-live="polite"></p></div>
</section>
<section id="local" hidden>
<h2>Compare two local score maps</h2>
<p>Choose two <code>score.tif</code> outputs from <code>ink_sweep.py</code> using the <b>same stack, mask and ROI</b>. This page checks dimensions and missing pixels. TIFFs alone cannot verify physical alignment.</p>
<div class="files"><label>Map A <input type="file" accept=".tif,.tiff" id="fileA"></label><label>Map B <input type="file" accept=".tif,.tiff" id="fileB"></label><button id="clear">Clear files</button></div>
<p id="status" role="status"></p><p id="error" role="alert"></p>
<p class="note">Processed in this tab. Local coordinates start at (0, 0). No marks, CT or average precision are attached to your files. Use a single uncompressed strip, little-endian float32, up to 4,194,304 pixels and 4,096 per side.</p>
</section>
<div id="viewer">
<div class="grid" id="grid">
<figure id="ctFig"><div class="head"><b>CT plane 10</b><small>4-layer mean</small></div><div class="image"><canvas id="ct" tabindex="0" aria-label="CT grayscale"></canvas><i class="cursor"></i></div></figure>
<figure><div class="head"><select id="left" aria-label="Method A"></select><b id="nameA" hidden>Map A</b><small id="apA"></small></div><div class="image"><canvas id="a" tabindex="0" aria-label="Score A"></canvas><i class="cursor"></i></div></figure>
<figure><div class="head"><select id="right" aria-label="Method B"></select><b id="nameB" hidden>Map B</b><small id="apB"></small></div><div class="image"><canvas id="b" tabindex="0" aria-label="Score B"></canvas><i class="cursor"></i></div></figure>
<figure id="marksFig"><div class="head"><b class="gold">Marks</b><small id="marked"></small></div><div class="image"><canvas id="marks" tabindex="0" aria-label="Released marks"></canvas><i class="cursor"></i></div></figure>
<figure id="diffFig" hidden><div class="head"><b>Change</b><small>B − A</small></div><div class="image"><canvas id="diff" tabindex="0" aria-label="Signed score change B minus A"></canvas><i class="cursor"></i></div></figure>
</div>
<div class="output" id="readout"></div>
<div class="legends">
<span class="key">Score 0 <i class="bar"></i> 1</span>
<span class="key" id="changeLegend">Change ≤ −0.20 <i class="bar diff"></i> ≥ +0.20</span>
<span class="key" id="markLegend"><i class="chip" style="--color:#ffe373"></i>Marked</span>
<span class="key" id="outsideLegend"><i class="chip" style="--color:#24313e"></i>Outside scoring area</span>
<span class="key"><i class="chip" style="--color:#9b81cd"></i>Missing</span>
</div>
<div class="line"><p class="note">Point or tap to compare matching pixels. Focus a map and use arrow keys for one-pixel steps. The ring marks the same position in each panel.</p><button id="peak">Largest pixel change</button></div>
</div>
<details id="ranks"><summary>Compare average precision across all 42 fields</summary>
<p id="rankNote"></p><div id="rankTable"></div></details>
<details id="methods"><summary>How to read these examples</summary>
<p>Average precision (AP) ranks marked pixels against unmarked pixels on the scored area. Higher means closer agreement. Each field is 128 × 128. Fields with just one class have no field AP, but still contribute to pooled AP. A small number of marks can make field AP sensitive to a few pixels. The upstream model developers monitored w029.</p>
<p>Mirror uses 0°, 180° and row and column flips. Weave rotates the Mirror set by 90° on alternating windows. Diagonal uses 0°, 180° and the two diagonal reflections. Single uses the original orientation. Full uses all eight views. Each prediction uses the same 64-pixel stride and center weights. None of the scores are calibrated probabilities.</p>
<p>The two center fields were fixed before scoring. Largest gain and loss are retrospective extremes of Weave minus Mirror AP over the 21 mixed fields. Ties use field order. These shortcuts restore that method pair. Each field opens at the largest absolute score change on the scored area, using display precision. Changing the methods keeps the current pixel fixed.</p>
<p>AP uses original float32 predictions. Study maps use 12-bit display values on the full 0–1 range. Change is B minus A, clipped at ±0.20 for display. CT plane 10 uses a grayscale window of 15–200. Position and CT readouts use the original values. Outside the scored area, labels are hidden.</p>
</details>
<footer>Included examples · PHerc1667 w029 was monitored during model development. Pooled CT, marks and derived score maps from Vesuvius Challenge data · CC BY-NC 4.0</footer>
</main><script id="data" type="application/json">__PAYLOAD__</script><script>
'use strict';
const $ = id => document.getElementById(id);
const DATA = JSON.parse($('data').textContent);
const names = ['single','mirror','weave','diagonal','full'];
const pretty = k => k[0].toUpperCase()+k.slice(1);
const num = v => v.toLocaleString('en-US');
const signed = v => (v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(4);
const ap = v => v===null ? '—' : v.toFixed(4);
const put = (id,v) => {$(id).textContent=v};
const show = (id,on) => {$(id).hidden=!on};
const fieldName = i => String(i+1).padStart(2,'0');
let index=DATA.loss, demo=true, image=null, files=null, x=0, y=0, generation=0;
function decode(field){
  const raw=atob(field.pixels), n=16384;
  const bytes=Uint8Array.from(raw,s=>s.charCodeAt(0));
  if(bytes.length!==9*n) throw Error('Truncated study field.');
  const q={w:128,h:128,ct:bytes.subarray(0,n),flags:new Uint8Array(n),rc:field.rc};
  for(let i=0;i<n;i++)q.flags[i]=bytes[8*n+i]>>4;
  names.forEach((key,j)=>{
    const f=new Float32Array(n), shift=4*(j%2), high=(6+(j>>1))*n;
    for(let i=0;i<n;i++){
      const code=bytes[(1+j)*n+i]+256*((bytes[high+i]>>shift)&15);
      f[i]=(q.flags[i]&1)?code/4095:NaN;
    }
    q[key]=f;
  });
  return q;
}
function selectField(i,reset=false){
  if(reset){$('left').value='mirror';$('right').value='weave'}
  index=i;
  const f=DATA.fields[i];
  image=decode(f);
  $('field').selectedIndex=i;
  $('prev').disabled=i===0;
  $('next').disabled=i===DATA.fields.length-1;
  const j=DATA.centers.indexOf(i);
  const note=i===DATA.gain?'Largest Weave gain, selected after scoring.':
    i===DATA.loss?'Largest Weave loss, selected after scoring.':
    j>=0?'Center '+(j+1)+' was fixed before scoring.':'Field '+fieldName(i)+' of 42.';
  put('selection',note+(i===DATA.gain?' Only ':' ')+num(f.pos)+' marked among '+num(f.n)+' scored pixels.');
  put('marked',num(f.pos)+' marked');
  for(const [id,n] of [['loss',DATA.loss],['gain',DATA.gain],['center0',DATA.centers[0]],['center1',DATA.centers[1]]]){
    $(id).setAttribute('aria-pressed',String(i===n));
  }
  render();
  peak();
}
function peak(){
  if(!image)return;
  let best=-1, found=0;
  for(let i=0;i<image.a.length;i++) if(!demo || (image.flags[i]&2)){
    const d=Math.abs(image.a[i]-image.b[i]);
    if(d>best){best=d;found=i}
  }
  point(found%image.w,Math.floor(found/image.w));
}
function table(){
  if(!demo || !$('ranks').open)return;
  const l=$('left').value,r=$('right').value, container=$('rankTable');
  container.replaceChildren();
  function row(items,i=-1,delta=null){
    const el=document.createElement(i<0?'div':'button');
    el.className='rankRow';
    for(const text of items){
      const span=document.createElement('span');span.textContent=text;el.append(span);
    }
    if(delta)el.lastChild.className=delta>0?'gain':'loss';
    if(i>=0){
      el.setAttribute('aria-pressed',String(i===index));
      el.onclick=()=>{selectField(i);$('field').focus({preventScroll:true});$('examples').scrollIntoView()};
    }
    container.append(el);
  }
  row(['Field','Marked',pretty(l),pretty(r),'Δ AP']);
  let wins=0,losses=0;
  for(const [i,f] of [DATA.pooled,...DATA.fields].entries()){
    const a=f.ap[l],b=f.ap[r],d=a===null?null:b-a;
    if(i>0){wins+=Number(d>0);losses+=Number(d<0)}
    row([i?fieldName(i-1):'Pooled',num(f.pos),ap(a),ap(b),d===null?'—':signed(d)],i-1,d);
  }
  put('rankNote',pretty(r)+' vs '+pretty(l)+' · '+wins+' gains, '+losses+' losses and '+(21-wins-losses)+' ties among 21 mixed fields. Select a row to inspect it. Dashes mean only one class is present.');
}
function palette(stops){
  const colors=new Uint8ClampedArray(4096*4);
  for(let i=0;i<=4095;i++){
    const z=i*(stops.length-1)/4095, j=Math.min(Math.floor(z),stops.length-2);
    for(let k=0;k<3;k++) colors[i*4+k]=Math.round(stops[j][k]+(z-j)*(stops[j+1][k]-stops[j][k]));
    colors[i*4+3]=255;
  }
  return new Uint32Array(colors.buffer);
}
const rgb=(r,g,b)=>new Uint32Array(new Uint8Array([r,g,b,255]).buffer)[0];
const scores=palette([[10,18,32],[32,84,115],[41,146,142],[170,211,129],[255,239,163]]);
const diffs=palette([[255,173,132],[17,27,40],[89,228,210]]);
const missing=rgb(155,129,205),outside=rgb(36,49,62),yellow=rgb(255,227,115),blank=rgb(10,18,32);
const gray=Uint32Array.from({length:256},(_,i)=>{const g=Math.max(0,Math.min(255,Math.round((i-15)*255/185)));return rgb(g,g,g)});
function border(f,i){
  return (f[i]&4) && (i<128 || i>=16256 || i%128===0 || i%128===127 ||
    !(f[i-1]&4) || !(f[i+1]&4) || !(f[i-128]&4) || !(f[i+128]&4));
}
function paint(id){
  const {w,h,a,b,flags}=image, canvas=$(id);
  canvas.width=w;canvas.height=h;
  canvas.parentElement.style.width=demo?'100%':'min(100%, '+Math.max(1,Math.round(490*w/h))+'px)';
  canvas.parentElement.style.margin='auto';
  canvas.style.maxHeight=demo?'none':'490px';
  canvas.style.minHeight='1px';
  const ctx=canvas.getContext('2d');
  const rgba=ctx.createImageData(w,h), colors=new Uint32Array(rgba.data.buffer);
  const only=demo && $('only').checked, outline=demo && $('outline').checked && id!=='marks';
  for(let i=0;i<colors.length;i++){
    const state=demo?flags[i]:0;
    let v;
    if(!Number.isFinite(a[i]) || !Number.isFinite(b[i])) v=missing;
    else if(demo && !(state&2) && (only || id==='marks')) v=outside;
    else if(outline && border(flags,i)) v=yellow;
    else if(id==='ct') v=gray[image.ct[i]];
    else if(id==='marks') v=state&4?yellow:blank;
    else if(id==='diff') v=diffs[Math.max(0,Math.min(4095,Math.round((.5+(b[i]-a[i])/.4)*4095)))];
    else v=scores[Math.round(image[id][i]*4095)];
    colors[i]=v;
  }
  ctx.putImageData(rgba,0,0);
}
function point(c,r){
  if(!image)return;
  const {w,h,a,b}=image;
  x=Math.max(0,Math.min(w-1,c));y=Math.max(0,Math.min(h-1,r));
  for(const cursor of document.querySelectorAll('.cursor')){
    cursor.style.left=(x+.5)*100/w+'%';cursor.style.top=(y+.5)*100/h+'%';
  }
  const k=y*w+x,rc=demo?image.rc:[0,0];
  const items=[['Row',y+rc[0]],['Col',x+rc[1]]];
  const blocked=demo && $('only').checked && !(image.flags[k]&2);
  const ok=!blocked && Number.isFinite(a[k]) && Number.isFinite(b[k]);
  const unavailable=blocked?'—':'Missing';
  if(demo && ok)items.push(['CT',image.ct[k]]);
  items.push([demo?pretty($('left').value):'A',ok?a[k].toFixed(4):unavailable],
             [demo?pretty($('right').value):'B',ok?b[k].toFixed(4):unavailable],
             ['B − A',ok?signed(b[k]-a[k]):'—']);
  if(demo)items.push(['Reference',!(image.flags[k]&2)?'Outside scoring area':(image.flags[k]&4)?'Marked':'Unmarked']);
  const out=$('readout'); out.replaceChildren();
  for(const [label,value] of items){
    const span=document.createElement('span'), strong=document.createElement('b');
    strong.textContent=value;span.append(label+' ',strong);out.append(span);
  }
}
function render(){
  const diff=!demo || $('change').checked;
  show('viewer',!!image);
  if(!image)return;
  show('ctFig',demo && !diff);show('marksFig',demo);
  show('diffFig',diff);show('changeLegend',diff);
  show('markLegend',demo);show('outsideLegend',demo);
  $('grid').classList.toggle('mine',!demo);
  for(const id of ['left','right'])show(id,demo);
  for(const id of ['nameA','nameB'])show(id,!demo);
  if(demo){
    const l=$('left').value,r=$('right').value,field=DATA.fields[index];
    image.a=image[l];image.b=image[r];
    const aa=field.ap[l],bb=field.ap[r];
    put('apA','AP '+ap(aa));put('apB','AP '+ap(bb));
    put('result',aa===null?'Field AP unavailable · only one class':'AP · '+pretty(r)+' − '+pretty(l)+'  '+signed(bb-aa));
    $('result').style.color=aa===null?'var(--sub)':bb<aa?'var(--loss)':'var(--teal)';
    paint('marks');if(!diff)paint('ct');table();
  }else{
    put('apA','');put('apB','');
  }
  paint('a');paint('b');if(diff)paint('diff');
  point(x,y);
}
for(const canvas of document.querySelectorAll('canvas')){
  function at(ev){
    if(!image)return;
    const box=canvas.getBoundingClientRect();
    point(Math.floor((ev.clientX-box.left)*image.w/box.width),Math.floor((ev.clientY-box.top)*image.h/box.height));
  }
  canvas.onpointermove=at;canvas.onpointerdown=at;
  canvas.onkeydown=ev=>{
    const shifts={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]};
    const d=shifts[ev.key];if(d){ev.preventDefault();point(x+d[0],y+d[1])}
  };
}
function switchMode(isDemo){
  demo=isDemo;
  show('examples',demo);show('local',!demo);show('methods',demo);show('ranks',demo);
  $('demoTab').setAttribute('aria-pressed',String(demo));$('fileTab').setAttribute('aria-pressed',String(!demo));
  put('title',demo?'PHerc1667 · w029':'Local score maps');
  if(demo)selectField(index);
  else{image=files;if(image){x=Math.floor(image.w/2);y=Math.floor(image.h/2)}render()}
}
function must(ok,reason){if(!ok)throw Error(reason)}
const MAX=4194304;
async function readTIFF(file){
  must(file.size>=16 && file.size<=MAX*4+65536,'File is empty, truncated or over the size limit.');
  const data=new DataView(await file.arrayBuffer());
  const u16=i=>data.getUint16(i,true),u32=i=>data.getUint32(i,true);
  must(u16(0)===18761 && u16(2)===42,'Expected a little-endian classic TIFF.');
  const off=u32(4);
  must(off>=8 && off+2<=data.byteLength,'Invalid TIFF directory.');
  const n=u16(off),end=off+2+12*n;
  must(n>0 && n<=32 && end+4<=data.byteLength && !u32(end),'Expected one complete page.');
  const tags=new Map();
  for(let j=0;j<n;j++){
    const pos=off+2+j*12,tag=u16(pos),type=u16(pos+2);
    must(!tags.has(tag) && u32(pos+4)===1,'Expected one uncompressed strip and unique tags.');
    if(tag===282 || tag===283){
      const offset=u32(pos+8);
      must(type===5 && offset>=end+4 && offset+8<=data.byteLength,'Invalid resolution metadata.');
      tags.set(tag,offset);
    }else{
      must([256,257,258,259,262,273,274,277,278,279,284,296,317,339].includes(tag) && (type===3 || type===4),'Unsupported TIFF metadata. Choose the original score.tif.');
      tags.set(tag,type===3?u16(pos+8):u32(pos+8));
    }
  }
  const get=t=>tags.get(t),w=get(256),h=get(257),first=get(273),size=get(279);
  must(w>0 && h>0 && w<=4096 && h<=4096 && w*h<=MAX,'Dimensions outside the supported range.');
  must(get(258)===32 && get(339)===3 && get(277)===1 && get(259)===1 && get(262)===1 &&
       [274,284,317].every(t=>!tags.has(t) || get(t)===1),'Expected uncompressed, top-left float32 grayscale score.tif.');
  must(get(278)>=h && first>=end+4 && size===4*w*h && first+size===data.byteLength &&
       [282,283].every(t=>!tags.has(t) || get(t)+8<=first),'Wrong strip dimensions or truncated pixel data.');
  const values=new Float32Array(w*h);
  for(let i=0;i<w*h;i++){
    const v=data.getFloat32(first+4*i,true);
    must(Number.isNaN(v) || (v>=0 && v<=1),'Scores must be between 0 and 1 or NaN.');
    values[i]=v;
  }
  return {w,h,values};
}
async function openPair(){
  const token=++generation;
  files=null;put('error','');
  if(!demo){image=null;render()}
  const f=$('fileA').files[0],g=$('fileB').files[0];
  if(!f || !g){put('status','Choose one TIFF for each map.');return}
  put('status','Checking both TIFFs…');
  try{
    const [a,b]=await Promise.all([readTIFF(f),readTIFF(g)]);
    if(token!==generation)return;
    must(a.w===b.w && a.h===b.h,'Map dimensions differ. Export the same ROI for both methods.');
    let n=0;
    for(let i=0;i<a.values.length;i++){
      const ok=Number.isFinite(a.values[i]);
      must(ok===Number.isFinite(b.values[i]),'The missing-pixel masks differ. Use the same stack and support mask.');
      if(ok)n++;
    }
    must(n>0,'Both maps are entirely missing.');
    files={w:a.w,h:a.h,a:a.values,b:b.values};
    put('status',a.w+' × '+a.h+' pixels · '+num(n)+' supported · '+num(a.w*a.h-n)+' missing. Change is B minus A.');
    if(!demo)switchMode(false);
  }catch(err){
    if(token===generation){put('error',err.message);put('status','')}
  }
}
for(const id of ['left','right']){
  for(const key of names)$(id).add(new Option(pretty(key),key));
  $(id).onchange=render;
}
for(const id of ['only','outline','change'])$(id).onchange=render;
DATA.fields.forEach((f,i)=>{
  $('field').add(new Option('Field '+fieldName(i)+'  ·  r '+f.rc[0]+'  c '+f.rc[1],String(i)));
});
const p=DATA.pooled;
put('headline','Pooled AP rose from '+ap(p.ap.mirror)+' for Mirror to '+ap(p.ap.weave)+' for Weave. Yet Weave lost AP in 14 of 21 fields with both classes.');
$('field').onchange=()=>selectField($('field').selectedIndex);
$('prev').onclick=()=>selectField(index-1);$('next').onclick=()=>selectField(index+1);
for(const [id,i] of [['gain',DATA.gain],['loss',DATA.loss],['center0',DATA.centers[0]],['center1',DATA.centers[1]]]){
  $(id).onclick=()=>selectField(i,true);
}
$('peak').onclick=peak;$('ranks').ontoggle=table;
$('fileA').onchange=openPair;$('fileB').onchange=openPair;
$('clear').onclick=()=>{$('fileA').value='';$('fileB').value='';openPair()};
$('demoTab').onclick=()=>switchMode(true);$('fileTab').onclick=()=>switchMode(false);
selectField(index,true);
</script></body></html>
"""


def build(ct, predictions, cache):
    data = payload(ct, predictions, cache)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    require("<" not in encoded and HTML.count("__PAYLOAD__") == 1, "Unsafe data")
    return HTML.replace("__PAYLOAD__", encoded).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ct", "predictions", "labels"):
        parser.add_argument("--" + key, type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write a new HTML file")
    action.add_argument(
        "--verify", action="store_true", help="Check the published inspector"
    )
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path")
    try:
        raw = build(args.ct, args.predictions, args.labels)
        if args.verify:
            require(raw == (ROOT / "inspect.html").read_bytes(), "Inspector differs")
        else:
            with args.output.open("xb") as f:
                f.write(raw)
        print("verified" if args.verify else "wrote", len(raw), sha256(raw).hexdigest())
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
