# SPDX-License-Identifier: MIT
"""Build a self-contained local field guide to the signed-depth warnings."""

import base64
import json

import depth_check as d
import numpy as np


def review_page(result, flags, values, *, repairs=None):
    """One contrast scale across all layers. All paths and project state stay local."""
    good = values[flags == 2]
    low, high = map(float, np.percentile(good, [1, 99])) if good.size else (0.0, 1.0)
    if high <= low:
        low, high = float(good.min()), float(good.max())
    if high <= low:
        low, high = low - 0.5, high + 0.5
    images = []
    palette = np.array(
        [[58, 54, 76], [152, 112, 64], [0, 0, 0], [254, 101, 142], [63, 216, 240]],
        np.uint8,
    )
    for layer, state in zip(values, flags, strict=True):
        rgb = palette[state]
        valid = state == 2
        gray = np.clip(
            np.rint((layer[valid].astype(np.float64) - low) * 255 / (high - low)),
            0,
            255,
        )
        rgb[valid] = gray.astype(np.uint8)[:, None]
        images.append(base64.b64encode(d.rgb_png(rgb)).decode("ascii"))
    stages = []
    if repairs is not None:
        for layer, state in repairs:
            rgb = palette[state]
            valid = state == 2
            rgb[valid] = np.clip(
                np.rint((layer[valid].astype(np.float64) - low) * 255 / (high - low)),
                0,
                255,
            ).astype(np.uint8)[:, None]
            stages.append(base64.b64encode(d.rgb_png(rgb)).decode("ascii"))
    doc = {
        "report": result,
        "repairs": stages,
        "images": images,
        "shape": list(flags.shape[1:]),
        "scale": [low, high],
    }
    payload = json.dumps(doc, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return PAGE.replace("@@PAYLOAD@@", payload)


PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>VC3D · Depth review</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#f4f2e8;background:#11171a;font:16px/1.48 system-ui,sans-serif}main{width:min(960px,100%);padding:24px 26px;margin:auto}
h1,h2,p,figure{margin:0}h1{font-size:clamp(24px,4vw,34px);line-height:1.2;letter-spacing:-.025em}h2{font-size:18px}
.top,nav,.actions,.key,.figs,.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.top,.bar{justify-content:space-between}header{margin-bottom:17px}.label{font-size:12px;color:#afc9c4;letter-spacing:.12em;font-weight:700;text-transform:uppercase}
#volume,code,small,footer,summary,.muted,.key{color:#c2cdcd;font-size:14px}#volume,code{overflow-wrap:anywhere}
button,select,input{border:1px solid #526269;background:#212b30;border-radius:7px;color:#f4f2e8;padding:9px 11px;font:inherit;min-height:44px;max-width:100%}
button,select,summary{cursor:pointer}button:hover,select:hover{border-color:#c4dad2}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #fcd480}
nav{margin-bottom:15px}button[aria-pressed=true],#copy{background:#f2d49e;color:#1b2529;border-color:#f2d49e;font-weight:650}
.figs{align-items:start;flex-wrap:nowrap;gap:14px}figure{flex:1;min-width:0}
figcaption{display:flex;justify-content:space-between;padding-bottom:6px;gap:4px;align-items:baseline;font-weight:600}
.frame{background:#070b0e;position:relative;display:grid;place-items:center;border-radius:8px;overflow:hidden;border:1px solid #344145;aspect-ratio:1.55}
.raster{position:relative;line-height:0;width:auto;height:100%;max-width:100%;max-height:100%;min-height:0;min-width:0}
img{display:block;width:100%;height:100%;image-rendering:pixelated}
.target{position:absolute;width:24px;height:24px;border:2px solid #ffe1a4;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 0 1px #171715,inset 0 0 0 1px #171715;pointer-events:none}
.target:after{content:"";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);border:1px solid #191c20;background:#fff3c6;border-radius:8px;width:3px;height:3px}
.key{gap:6px 16px;margin:10px 0 14px}.key span:before{content:"";display:inline-block;width:10px;height:10px;background:var(--c);margin-right:6px;border-radius:2px}
article{background:#1b2529;padding:16px 18px;border:1px solid #36474d;border-radius:12px;overflow-wrap:anywhere}
#remedy{margin:4px 0 12px}#xyz{font:600 19px ui-monospace,monospace;width:21ch;background:#10171b}
#reply{font-size:14px}.steps{margin-top:10px}.bar{margin-bottom:6px}.bar small{color:#e1cca4}details{margin-top:12px;border-top:1px solid #3d494d;padding-top:9px}
summary{font-weight:650}#more{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.5;display:block;margin-top:7px}
footer{margin-top:14px}footer div{margin-top:6px;font-size:12px}select{width:100%}[hidden]{display:none!important}
@media(max-width:650px){main{padding:16px 13px}.figs{gap:8px}.frame{aspect-ratio:1}.key{font-size:12px}.key span:before{width:8px;height:8px}figcaption{font-size:14px}figcaption small{display:none}.target{width:17px;height:17px}article{padding:13px}.top .label{font-size:11px}nav{gap:7px}nav button{padding:8px 10px;font-size:14px}h1{margin-top:4px}#volume{font-size:12px}#xyz{width:100%}}
</style></head>
<body><main><header><div class="top"><span class="label">VC3D / Depth review</span><span class="label" id="stats"></span></div>
<h1>Find the affected surface point</h1><p id="volume"></p></header>
<noscript>Enable JavaScript locally or use sites.json for the same coordinates.</noscript>
<nav id="nav" aria-label="Choose an affected region"></nav>
<div class="figs">
<figure><figcaption>Surface <small>0 voxels</small></figcaption><div class="frame"><div class="raster"><img id="base" alt="Intensity on the surface"><i class="target"></i></div></div></figure>
<figure><figcaption><span id="label"></span> <small id="grid"></small></figcaption><div class="frame"><div class="raster"><img id="layer" alt="CT at selected depth with unsupported samples colored"><i class="target"></i></div></div></figure>
</div>
<div class="key"><span style="--c:#fe658e">Outside crop</span><span style="--c:#3fd8f0">Missing block</span><span style="--c:#ffe1a4">Selected ray</span><span style="--c:#777284">No surface</span><span style="--c:#987040">No normal</span></div>
<div id="repair" hidden><div class="label">PHerc1447 · Compare the same +34 voxel depth</div>
<div class="actions" style="margin:6px 0"><button>Gap simulated</button><button>Block restored</button><button>Crop extended</button></div><p id="outcome" style="margin:0 0 12px" aria-live="polite"></p></div>
<article>
<div class="bar"><h2 id="title"></h2><small id="position"></small></div><p id="remedy"></p>
<div id="anchor"><div class="actions"><input id="xyz" readonly aria-label="Nearest surface voxel XYZ"><button id="copy">Copy Focus XYZ</button><span id="reply" role="status"></span></div>
<p class="steps">Open the matching volume in a disposable project. In <b>Viewer Controls → View → Focus</b>, replace all three numbers and press Enter.</p>
<p class="muted">The ring follows the same ray in both panels. Focus rounds the original surface point to a voxel. The warning concerns the requested depth on that ray.</p></div>
<details><summary>Frame, precision and display values</summary><code id="more"></code></details></article>
<footer><p id="scope"></p><div>Check the review with --check before reusing any point. This file contains CT and project identifiers. Keep it local.  Vesuvius Challenge data and derivatives © contributors, CC BY-NC 4.0. Tool prepared with OpenAI Codex.</div></footer>
<script type="application/json" id="payload">@@PAYLOAD@@</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const {report:r,shape:[h,w],images,scale,repairs}=JSON.parse($('payload').textContent);
const c=r.context, list=r.issues, labels={outside:'Outside crop',absent:'Missing block'};
const num=v=>v.toLocaleString('en-US'), triple=a=>a.join(', '), depth=v=>(v>0?'+':'')+v+' vx';
const precise=a=>a.map(q=>q.toFixed(5)).join(', ');
const title=q=>(q.point_id?'QA'+q.point_id:'No anchor')+' · '+labels[q.type]+' · '+num(q.pixels);
$('volume').textContent=c.volume_uuid;
$('stats').textContent=r.issued+' markers / '+r.omitted+' unanchored';
$('scope').textContent='This grid has '+num(r.missing_geometry)+' missing positions and '+num(r.undefined_normals)+' undefined normals. A marker identifies a review site only. An absent block can be intentional.';
$('grid').textContent=w+' × '+h;
const image=(id,k)=>{$(id).src='data:image/png;base64,'+images[k]};
function layout(){
 for(const box of document.querySelectorAll('.raster')){
  const outer=box.parentElement;
  const m=window.innerWidth<=650?18:26;\n  const s=Math.min((outer.clientWidth-m)/w,(outer.clientHeight-m)/h);
  box.style.width=(w*s)+'px';box.style.height=(h*s)+'px';
 }
}
window.addEventListener('resize',layout);layout();
image('base',c.offsets.indexOf(0));
let stage=0,chosen=0;
function draw(i){
 chosen=i;
 const q=list[i], k=q?c.offsets.indexOf(q.offset):c.offsets.indexOf(0);
 image('layer',k);$('label').textContent='Depth '+depth(c.offsets[k]);
 Array.from($('nav').querySelectorAll('button')).forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
 $('title').textContent=q?labels[q.type]+' · '+num(q.pixels)+(q.pixels===1?' sample':' samples'):'No outside or missing-block samples';
 $('position').textContent=q&&q.strip_rc?'Row '+q.strip_rc[0]+' · column '+q.strip_rc[1]:'';
 let action='Check missing positions and normals separately.';
 if(q&&q.type==='outside'){
   const sides=[];
   for(const [key,sign] of [['grow_low_xyz','−'],['grow_high_xyz','+']])
    q[key].forEach((v,j)=>{if(v)sides.push(sign+'XYZ'[j]+' by '+v)});
   action='Extend the crop toward '+sides.join(' and ')+' voxel'+(sides.length===1&&sides[0].endsWith(' by 1')?'':'s')+' for this region. Use real CT and update the coordinate frame.';
 }else if(q){
   action='Check '+(q.missing_zyx.length===1?'block':'blocks')+' ZYX '+q.missing_zyx.slice(0,5).map(a=>a.join('.')).join(', ')+(q.missing_zyx.length>5?' and '+(q.missing_zyx.length-5)+' more in sites.json':'')+'. Verify the source before restoring data. Rerun with the same offsets.';
 }
 const anchored=!!(q&&q.focus_xyz);
 $('remedy').textContent=action+(q&&!anchored?' No supported surface point in this region.':'');
 $('anchor').hidden=!anchored;$('reply').textContent='';$('xyz').value=anchored?triple(q.focus_xyz):'';
 for(const t of document.querySelectorAll('.target')){
  t.hidden=!anchored;
  if(anchored){t.style.left=((q.strip_rc[1]+.5)*100/w)+'%';t.style.top=((q.strip_rc[0]+.5)*100/h)+'%'}
 }
 const lines=['Surface ID  '+c.surface_uuid,'Volume shape ZYX  '+triple(c.shape_zyx),
   'Surface grid SHA-256  '+c.input_xyz_sha256,'Window (row, col, height, width)  '+triple(c.window_rc_hw),
   'Control subdivisions  '+c.subdivide,'CT display range  '+scale.map(x=>x.toFixed(2)).join(' to ')];
 if(anchored)lines.push('Stored point XYZ  '+precise(q.stored_xyz),'Failed sample XYZ  '+precise(q.endpoint_xyz),'Focus rounds XYZ to nearest integers, ties to even. Indices start at zero.');
 if(repairs.length){
  $('repair').hidden=false;
  Array.from($('repair').querySelectorAll('button')).forEach((b,j)=>{
   b.setAttribute('aria-pressed',String(j===stage));b.onclick=()=>{stage=j;draw(chosen)};
  });
  if(stage) $('layer').src='data:image/png;base64,'+repairs[stage-1];
  $('outcome').textContent=['67 samples unavailable. The diagnostic copy lacks one CT block. A separate group lies outside the crop.',
  '53 samples restored. The 14 pink samples still need CT beyond the crop.',
  'All 67 samples restored at the original depth. One extra plane of real CT supplied the last 14.'][stage];
  if(stage) $('title').textContent='Original warning · '+labels[q.type];
  if(stage===2 || (stage===1&&q.type==='absent'))$('remedy').textContent='This region is now supported. Focus still points to the surface in the original project.';
 }
 $('more').textContent=lines.join('\\n');
}
if(list.length>4){
 const select=document.createElement('select');select.setAttribute('aria-label','Warning region');
 list.forEach((q,i)=>select.add(new Option(title(q)+' at '+depth(q.offset),i)));
 select.onchange=()=>draw(select.selectedIndex);$('nav').append(select);
}else list.forEach((q,i)=>{const b=document.createElement('button');b.textContent=title(q);b.onclick=()=>draw(i);$('nav').append(b)});
$('copy').onclick=async()=>{
 const value=$('xyz').value;
 try{await navigator.clipboard.writeText(value);if(value===$('xyz').value)$('reply').textContent='Copied '+value}
 catch{if(value!==$('xyz').value)return;$('xyz').focus();$('xyz').select();$('reply').textContent='Selected. Use your device’s Copy command.'}
};
draw(0);
</script></main></body></html>
"""
