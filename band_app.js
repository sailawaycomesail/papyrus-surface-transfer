// SPDX-License-Identifier: MIT
(async function bandInspector(){
"use strict";
const $ = id => document.getElementById(id);
const put = (id,text) => { $(id).textContent = text; };
const fmt = n => n.toLocaleString("en-US");
const meta = JSON.parse($("meta").textContent);
const [oz,oy,ox] = meta.origin_zyx, D = meta.shape_zyx[0], L = 128, S = L*L, N = S*D;
const [start, stop] = meta.span;
const middle = start+Math.floor((stop-start)/2);
const drawIds = ["left","right","leftStrip","rightStrip"];
const volumes = ["published","restored","support"];
const points = new Map();
let z = middle, y=oy+64, x=ox+64;
let orientation="X", low=0, high=255, frames, autos;
let pub, res, mask, bySlice;
let firstZ=oz, displayed=D;
const positionWindow=()=>Math.max(oz,Math.min(z-64,oz+D-128));
function need(ok, message) { if (!ok) throw new Error(message); }
function signed(n) { return (n>0?"+":"") + n; }
const clipped = (a,m) => Math.min(Math.max(a,0),m-1);

async function unpack() {
  need(typeof DecompressionStream !== "undefined", "Use a current browser with built-in deflate support.");
  const b64=$("payload").textContent.trim();
  const compressed=new Uint8Array(b64.length/4*3);
  let at=0;
  for(let i=0;i<b64.length;i+=65536){
    const text=atob(b64.slice(i,i+65536));
    for(let j=0;j<text.length;j++) compressed[at++]=text.charCodeAt(j);
  }
  const stream=new Blob([compressed.subarray(0,at)]).stream().pipeThrough(new DecompressionStream("deflate"));
  const reader=stream.getReader(), all=new Uint8Array(N+N/8+meta.replaced);
  let size=0;
  while(true){
    const block=await reader.read();
    if(block.done) break;
    need(size+block.value.byteLength<=all.length,"Unexpected compressed data size.");
    all.set(block.value,size);
    size+=block.value.byteLength;
  }
  need(size===all.length,"Truncated image stream.");
  pub=all.subarray(0,N);
  res=pub.slice();
  mask=new Uint8Array(N);
  let ctr=N+N/8, changed=0;
  const hist=new Uint32Array(256);
  bySlice=new Uint32Array(D);
  for(let i=0;i<N;i++){
    if((all[N+(i>>3)]>>(i&7))&1){
      mask[i]=1;
      res[i]=all[ctr++];
      changed+=Number(res[i]!==pub[i]);
      bySlice[i>>14]++;
    }
    hist[res[i]]++;
  }
  need(ctr===size && changed===meta.changed,"Replacement counts do not match the report.");
  if (globalThis.crypto?.subtle) {
    for (const [k,a] of [["published",pub],["restored",res],["support",mask]]) {
      const hash=await crypto.subtle.digest("SHA-256",a);
      const str=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,"0")).join("");
      need(str===meta.sha256[k],"Damaged " + k + " data.");
    }
  }
  const quantile = q => {
    const cutoff=Math.max(1,Math.ceil((N-hist[0])*q));
    for(let i=1,n=0;i<=255;i++){ n+=hist[i]; if(n>=cutoff)return i; }
    return 0;
  };
  autos=[quantile(.01),quantile(.99)];
  if (autos[1]<=autos[0]) autos=[0,255];
}

function voxel() {
  const i=(z-oz)*S+(y-oy)*L+x-ox;
  return {z,y,x,published:pub[i],restored:res[i],support:mask[i],change:res[i]-pub[i]};
}
function slice(a) {
  const first=(z-oz)*S;
  return a.subarray(first,first+S);
}
function section(a, first=oz, width=D) {
  // Each output row holds a through-depth trace. Columns are increasing Z.
  const out=new Uint8Array(width*L);
  const origin=orientation==="X" ? (y-oy)*L : x-ox;
  const stride=orientation==="X" ? 1 : L;
  for(let r=0;r<L;r++) for(let d=0;d<width;d++) out[r*width+d]=a[(d+first-oz)*S+origin+r*stride];
  return out;
}
function paint(id, a, support) {
  const node=$(id), g=node.getContext("2d",{alpha:false});
  const image=g.createImageData(node.width,node.height), arr=image.data;
  const mul=255/(high-low), overlay=$("tint").checked && support;
  for(let i=0, j=0;i<a.length;i++,j+=4){
    const v=Math.min(255,Math.max(0,Math.round((a[i]-low)*mul)));
    if (overlay && support[i]){
      arr[j]=.68*v+81;arr[j+1]=.68*v+54;arr[j+2]=.68*v+8;
    } else {arr[j]=arr[j+1]=arr[j+2]=v;}
    arr[j+3]=255;
  }
  g.putImageData(image,0,0);
}
function repaint() {
  const isX=orientation==="X";
  const position=voxel();
  const filled=Boolean(position.support);
  const left=slice(pub), right=slice(res), sm=slice(mask);
  if(z<firstZ || z>=firstZ+displayed) firstZ=positionWindow();
  if (!frames || frames.firstZ!==firstZ || frames.displayed!==displayed) {
    for(const k of ["leftStrip","rightStrip"]) $(k).width=displayed;
    const style=document.querySelector(".sections").style;
    style.setProperty("--depth",displayed);
    style.setProperty("--start",100*(start-firstZ)/displayed+"%");
    style.setProperty("--width",100*(stop-start)/displayed+"%");
    $("zoom").setAttribute("aria-pressed", displayed!==D);
    put("zoom",displayed===D?"128 slices":"All slices");
    frames=null;
  }
  if(!frames || frames.orientation!==orientation || frames.fixed!==(isX?y:x)){
    const clip=a=>section(a,firstZ,displayed);
    frames={orientation, firstZ, displayed, fixed:isX?y:x, before:clip(pub), after:clip(res), support:clip(mask)};
  }
  paint("left",left);
  paint("right",right,sm);
  paint("leftStrip",frames.before);
  paint("rightStrip",frames.after,frames.support);
  for(const id of drawIds) {
    const sec=id.endsWith("Strip"), style=$(id).parentElement.style;
    style.setProperty("--x",100*(sec?(z-firstZ+.5)/displayed:(x-ox+.5)/L)+"%");
    style.setProperty("--y",100*(sec && isX ? x-ox+.5 : y-oy+.5)/L+"%");
  }
  $("views").classList.toggle("no-probe",!$("probe").checked);
  $("views").classList.toggle("no-edge",!$("edge").checked);
  $("alongX").setAttribute("aria-pressed",isX);
  $("alongY").setAttribute("aria-pressed",!isX);
  for(const el of document.querySelectorAll(".axis")) el.textContent = `${orientation} ↓  Z →`;
  put("station",(isX?`Fixed row Y ${y}`:`Fixed column X ${x}`)+(displayed===D?"":` · Z ${firstZ}–${firstZ+displayed-1}`));
  for (const [id,value] of [["z",z],["x",x],["y",y],["depth",z]]) $(id).value=value;
  put("ztitle",`Z ${z} · ${z>=start && z<stop?"Inside":"Outside"} band`);
  put("supportState",filled?"Replaced voxel":"Unchanged voxel");
  $("supportState").className=filled?"filled":"original";
  put("layerstat",fmt(bySlice[z-oz])+" of 16,384 replaced on this slice");
  put("summary",`Change ${signed(position.change)} · Support ${position.support}`);
  for (const id of ["pub","beforeByte"]) put(id,position.published);
  for (const id of ["res","afterByte"]) put(id,position.restored);
  const windowed = low===0 && high===255?"Raw contrast":`Window ${low}–${high}`;
  put("tintlabel",$("tint").checked ? "Amber = replaced" : windowed);
  put("save",points.has(`${z}-${y}-${x}`)?"Saved":"Save point");
  $("save").disabled=points.has(`${z}-${y}-${x}`);
}
function relocate(zz,yy,xx) {
  z=oz+clipped(zz-oz,D);
  y=oy+clipped(yy-oy,L);
  x=ox+clipped(xx-ox,L);
  repaint();
}
function orient(which) {orientation=which; repaint();}
function setupCanvas(id) {
  const el=$(id), sec=id.endsWith("Strip");
  el.width=sec?D:L; el.height=L;
  const layer=document.createElement("div");
  layer.className="overlay";
  layer.setAttribute("aria-hidden","true");
  layer.innerHTML=(sec?'<i class="bandline"></i>':'')+'<i class="line-x"></i><i class="line-y"></i><i class="marker"></i>';
  el.parentElement.append(layer);
  const pick = e => {
    const r=el.getBoundingClientRect();
    const a=Math.floor((e.clientX-r.left)*el.width/r.width);
    const b=Math.floor((e.clientY-r.top)*L/r.height);
    if(!sec) relocate(z,oy+b,ox+a);
    else if(orientation==="X") relocate(firstZ+a,y,ox+b);
    else relocate(firstZ+a,oy+b,x);
  };
  el.onpointerdown=e=>{
    if(!e.isPrimary || e.button!==0)return;
    el.setPointerCapture(e.pointerId);
    el.focus({preventScroll:true});
    pick(e);
  };
  el.onpointermove=e=>{ if(el.hasPointerCapture(e.pointerId)) pick(e); };
  el.onkeydown=e=>{
    let u=0,v=0;
    if(e.key==="ArrowUp")v=-1;
    else if(e.key==="ArrowDown")v=1;
    else if(e.key==="ArrowLeft")u=-1;
    else if(e.key==="ArrowRight")u=1;
    else return;
    e.preventDefault();
    if(!sec) relocate(z,y+v,x+u);
    else relocate(z+u,y+(orientation==="Y"?v:0),x+(orientation==="X"?v:0));
  };
}
function changeWindow(lo,hi){
  if (Number.isInteger(lo) && Number.isInteger(hi) && lo>=0 && hi<=255 && hi>lo) {
    low=lo;high=hi;
  }
  $("lo").value=low;$("hi").value=high;
  repaint();
}
function startView() {
  document.title=meta.name+" · CT band inspector";
  put("name",meta.name);
  put("kind",meta.simulated?"Simulated gap":"CT source comparison");
  $("kind").classList.toggle("sim",meta.simulated);
  put("span",`Target Z ${start}–${stop-1} inclusive · ${stop-start} slices · ${((stop-start)*meta.pitch_um/1000).toFixed(3)} mm`);
  put("info",`${D} slices × 128 rows × 128 columns · ${meta.pitch_um} µm per voxel · Origin Z ${oz}, Y ${oy}, X ${ox}`);
  const example=meta.simulated &&
    meta.sha256.published==="1bd0f799cc12603ec921422b174654d3988d550ebaf2eeef1c20cbb9b3850c40" &&
    meta.sha256.restored==="8c5a16913d587d9c63fc3345bf92563626f8dcf25cc35955cb4979628ee389c0";
  put("scope",example?
    "We masked 96 slices of real CT in the published view and restored them from an intact copy of the same scan. Inspect either boundary to see the original signal resume." : meta.simulated?
    "The published view has a deliberately masked band. Compare the replacement with the surrounding CT. This example simulates missing data.":
    "The target interval is highlighted below. Check the replacement mask and both boundaries before using the restored volume.");
  put("counts",`${fmt(meta.replaced)} voxels replaced in the crop. ${fmt(meta.replaced-meta.changed)} have the same byte as before.`);
  put("credit",meta.credit);
  put("dataset",example ?
    "Example derived from the Vesuvius Challenge CT data, PHerc0841. Geometry and CT contributors are credited in DATA.md. Source and reuse terms at scrollprize.org/data and creativecommons.org/licenses/by-nc/4.0/. The data were cropped and a band was masked for a controlled demonstration." :
    "The source credit comes from your local report. Display and export do not grant additional rights to these volumes.");
  $("app").style.setProperty("--depth", D);
  $("app").style.setProperty("--start",100*(start-oz)/D+"%");
  $("app").style.setProperty("--width",100*(stop-start)/D+"%");
  put("zmin",oz);put("zmax",oz+D-1);put("zband",`Band ${start}–${stop-1}`);
  for(const [id,o,l] of [["depth",oz,D],["z",oz,D],["y",oy,L],["x",ox,L]]){
    $(id).min=o;$(id).max=o+l-1;$(id).step=1;
  }
  $("before").disabled=start===oz;
  $("after").disabled=stop===oz+D;
  $("before").onclick=()=>relocate(start-1,y,x);
  $("after").onclick=()=>relocate(stop,y,x);
  $("mid").onclick=()=>relocate(middle,y,x);
  $("depth").oninput=()=>relocate(Number($("depth").value),y,x);
  $("coords").onsubmit=e=>{e.preventDefault();relocate(...["z","y","x"].map(k=>$(k).valueAsNumber));};
  $("alongX").onclick=()=>orient("X");
  $("alongY").onclick=()=>orient("Y");
  $("zoom").hidden=D<=128;
  $("zoom").onclick=()=>{
    displayed=displayed===D?128:D;
    firstZ=displayed===D?oz:positionWindow();
    repaint();
  };
  $("stacked").onclick=()=>{
    const big=$("views").classList.toggle("expand");
    $("stacked").setAttribute("aria-pressed",big);put("stacked",big?"Side by side":"Enlarge");
  };
  for(const key of ["tint","probe","edge"]) $(key).onchange=repaint;
  for(const key of ["lo","hi"]) $(key).onchange=()=>changeWindow($("lo").valueAsNumber,$("hi").valueAsNumber);
  $("auto").onclick=()=>changeWindow(...autos);
  $("raw").onclick=()=>changeWindow(0,255);
  document.addEventListener("keydown",e=>{
    if(e.altKey||e.metaKey||e.ctrlKey||e.target.tagName==="INPUT")return;
    if(e.key==="["||e.key==="]"){e.preventDefault();relocate(z+(e.key==="["?-1:1),y,x);}
  });
  for(const id of drawIds) setupCanvas(id);
  $("save").onclick=()=>{
    points.set(`${z}-${y}-${x}`,voxel());
    redrawPoints();repaint();
  };
  $("clear").onclick=()=>{points.clear();redrawPoints();repaint();};
  $("rows").onclick=e=>{
    const {goto,remove}=e.target.dataset;
    if(goto && points.has(goto)){const p=points.get(goto);relocate(p.z,p.y,p.x);$("app").scrollIntoView();}
    if(remove){points.delete(remove);redrawPoints();repaint();}
  };
  $("csv").onclick=pointCSV;
  $("cuts").onclick=()=>exportZIP(false);
  $("volume").onclick=()=>exportZIP(true);
  repaint();
  $("app").hidden=false;$("progress").hidden=true;
  document.body.dataset.ready="yes";
}

function redrawPoints() {
  put("count",`Saved points · ${points.size}`);
  $("csv").disabled=$("clear").disabled=$("points").hidden=points.size===0;
  $("rows").innerHTML=Array.from(points.entries(),([key,p])=>
    `<tr><td><button data-goto="${key}">${p.z} · ${p.y} · ${p.x}</button></td><td>${p.published}</td><td>${p.restored}</td><td>${signed(p.change)}</td><td>${p.support?"Yes":"No"}</td><td><button data-remove="${key}" aria-label="Remove ${key}">×</button></td></tr>`
  ).join("");
}

function download(name, data, type) {
  const a=document.createElement("a");
  a.download=name;
  a.href=URL.createObjectURL(new Blob([data],{type}));
  document.body.append(a);
  a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}

function pointCSV() {
  if(!points.size)return;
  const lines=["z,y,x,local_z,local_y,local_x,published,restored,change,support,pitch_um,simulated,published_sha256,restored_sha256,support_sha256"];
  for(const p of points.values()) {
    lines.push([p.z,p.y,p.x,p.z-oz,p.y-oy,p.x-ox,p.published,p.restored,p.change,p.support,meta.pitch_um,meta.simulated,...volumes.map(k=>meta.sha256[k])].join(","));
  }
  download("band-points.csv",lines.join("\r\n")+"\r\n","text/csv;charset=utf-8");
}

function exportZIP(full) {
  try {
    const files=[];
    const note={...meta,selection_zyx:[z,y,x],description:"Original input bytes. Support is 1 for a replaced voxel and 0 elsewhere. Source hashes cover all decoded ZYX bytes.",files:{}};
    const arrays=[pub,res,mask];
    volumes.forEach((k,i)=>{
      const a=arrays[i];
      if(full){
        files.push([k+".tif",tiff(a,[L,L],"ZYX")]);
        note.files[k+".tif"]={axes:"ZYX",origin_zyx:meta.origin_zyx};
      }else{
        const xy="xy-"+k+".tif", cross="section-"+k+".tif";
        files.push([xy,tiff(slice(a),[L,L])],[cross,tiff(section(a),[L,D])]);
        note.files[xy]={axes:"YX",fixed_z:z,origin_yx:[oy,ox]};
        note.files[cross]=orientation==="X"?{axes:"XZ",fixed_y:y,origin_xz:[ox,oz]}:{axes:"YZ",fixed_x:x,origin_yz:[oy,oz]};
      }
    });
    files.push(["report.json",utf8(JSON.stringify(note,null,2)+"\n")]);
    download(full?"band-stacks.zip":`band-z${z}-y${y}-x${x}-${orientation.toLowerCase()}z.zip`,zip(files),"application/zip");
    put("message","Download prepared. Keep the report and source terms with the images.");
  } catch(err){ put("message","Cannot export this selection. "+err.message); }
}

// Minimal TIFF and ZIP writers adapted from this project's MIT-licensed reader_export.js.
  const utf8 = s => new TextEncoder().encode(s);
  const u32max = 0xffffffff;
  const isArray = (a, type) => ArrayBuffer.isView(a) &&
    Object.prototype.toString.call(a) === "[object " + type + "Array]";
  const words = a => new Uint32Array(a.buffer, a.byteOffset, a.length);

  function check(ok, reason) {
    if (!ok) throw new Error(reason);
  }

  function dims(a, shape) {
    check(isArray(a, "Float32") || isArray(a, "Uint8"), "Expected float32 or uint8");
    check(Array.isArray(shape) && shape.length === 2, "Expected [height,width]");
    const [h, w] = shape, n = h * w;
    check(Number.isSafeInteger(h) && Number.isSafeInteger(w) && h > 0 && w > 0 &&
          a.length && a.length % n === 0, "Invalid dimensions or plane count");
    return a.length / n;
  }

  function tiff(a, shape, axes = "YX") {
    const pages = dims(a, shape), [h, w] = shape;
    check(axes === "YX" ? pages === 1 : axes === "ZYX" || axes === "CYX",
          "Expected YX, ZYX or CYX axes matching the array");
    const float = isArray(a, "Float32"), pageSize = h * w * a.BYTES_PER_ELEMENT;
    // Keep pixel bytes contiguous, even for 1 × 1 pages and odd strip lengths.
    const desc = utf8(JSON.stringify({shape: axes === "YX" ? shape : [pages, h, w], axes}) + "\0");
    // The first directory alone carries the shaped TIFF description.
    const size = 2 + 13 * 12 + 4;
    const ifd = p => p ? 8 + p * size + 12 : 8;
    const resolution = ifd(pages), text = resolution + 8;
    const pixels = Math.ceil((text + desc.length) / 4) * 4;
    const length = pixels + pages * pageSize;
    check(length <= u32max, "Crop exceeds classic TIFF size");
    const out = new Uint8Array(length), dv = new DataView(out.buffer);
    const u16 = (i, v) => dv.setUint16(i, v, true);
    const u32 = (i, v) => dv.setUint32(i, v, true);
    u16(0, 0x4949); u16(2, 42); u32(4, ifd(0));
    u32(resolution, 1); u32(resolution + 4, 1);
    out.set(desc, text);
    const src = float ? words(a) : a;
    for (let p = 0; p < pages; p++) {
      const start = pixels + p * pageSize, pos = p * h * w;
      let i = ifd(p);
      const tag = (id, type, value, count = 1) => {
        u16(i, id); u16(i + 2, type); u32(i + 4, count); u32(i + 8, value);
        i += 12;
      };
      u16(i, p === 0 ? 14 : 13); i += 2;
      tag(256, 4, w); tag(257, 4, h); tag(258, 3, float ? 32 : 8);
      tag(259, 3, 1); tag(262, 3, 1);
      if (p === 0) tag(270, 2, text, desc.length);
      tag(273, 4, start); tag(277, 3, 1); tag(278, 4, h); tag(279, 4, pageSize);
      tag(282, 5, resolution); tag(283, 5, resolution); tag(296, 3, 1);
      tag(339, 3, float ? 3 : 1);
      u32(i, p + 1 === pages ? 0 : ifd(p + 1));
      if (float) {
        for (let j = 0; j < h * w; j++) u32(start + j * 4, src[pos + j]);
      } else {
        out.set(src.subarray(pos, pos + pageSize), start);
      }
    }
    return out;
  }

  const table = Uint32Array.from({length: 256}, (_, n) => {
    for (let i = 0; i < 8; i++) n = (n >>> 1) ^ (n & 1 ? 0xedb88320 : 0);
    return n;
  });

  function zip(files) {
    const entries = files.map(([name, data]) => [utf8(name), data]);
    const directory = entries.reduce((n, [name, data]) => n + 30 + name.length + data.length, 0);
    const end = entries.reduce((n, [name]) => n + 46 + name.length, directory);
    check(end + 22 <= u32max && entries.length < 65535, "Crop exceeds ZIP32 size");
    const out = new Uint8Array(end + 22), dv = new DataView(out.buffer);
    const u16 = (i, v) => dv.setUint16(i, v, true);
    const u32 = (i, v) => dv.setUint32(i, v, true);
    let local = 0, central = directory;
    for (const [name, data] of entries) {
      let crc = u32max;
      for (let i = 0; i < data.length; i++) crc = table[(crc ^ data[i]) & 255] ^ (crc >>> 8);
      u32(local, 0x04034b50); u32(central, 0x02014b50); u16(central + 4, 0x0314);
      for (const i of [local + 4, central + 6]) {
        u16(i, 20); u16(i + 2, 0x0800); u16(i + 8, 33); // UTF-8, 1980-01-01
        u32(i + 10, ~crc); u32(i + 14, data.length); u32(i + 18, data.length);
        u16(i + 22, name.length);
      }
      u32(central + 38, 0x81a40000); u32(central + 42, local);
      out.set(name, central + 46); out.set(name, local + 30);
      out.set(data, local + 30 + name.length);
      local += 30 + name.length + data.length;
      central += 46 + name.length;
    }
    u32(end, 0x06054b50); u16(end + 8, entries.length); u16(end + 10, entries.length);
    u32(end + 12, end - directory); u32(end + 16, directory);
    return out;
  }



try { await unpack();startView(); }
catch(err) {
  put("progress","Cannot open this volume. "+err.message);
  put("kind","Load failed");
}
})();
