// SPDX-License-Identifier: MIT
/*
MIT License

Copyright (c) 2026 the contributors to this registration project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Offline PHerc0500P2 navigator. All controls address original level-2 pixels.
'use strict';
const $ = id => document.getElementById(id);
const meta=JSON.parse($('metadata').textContent), [H,W]=meta.shape, E=meta.edge;
const N=H*W, layers=Array.from({length:4},()=>new Uint8Array(N));
const [center,mirror,full,flags]=layers;
const num=n=>n.toLocaleString('en-US'), clamp=(n,a,b)=>Math.max(a,Math.min(b,n));
const signed=n=>(n>0?'+':n<0?'−':'')+Math.abs(n);
function add(parent,tag,text,cls=''){
  const e=document.createElement(tag);e.textContent=text;e.className=cls;parent.append(e);return e;
}
function check(v,msg){if(!v)throw Error(msg)}

// Invert the lossless local predictor in scan order, with zero boundary values.
function restore(raw,offset,target,y,x,h,w){
  let k=offset;
  for(let i=0;i<h;i++){
    let left=0,corner=0;
    for(let j=0,p=(y+i)*W+x;j<w;j++,p++){
      const up=i?target[p-W]:0;
      const d=clamp(left+up-corner,Math.min(left,up),Math.max(left,up));
      left=target[p]=(raw[k++]+d)&255;
      corner=up;
    }
  }
}
async function unpack(){
  if(!window.DecompressionStream)throw Error('Use a browser with built-in deflate decompression.');
  const pieces=[...document.querySelectorAll('script.block')];
  const count=Math.ceil(H/E)*Math.ceil(W/E);
  check(pieces.length===count,'Incomplete file. Download the complete HTML.');
  let index=0;
  for(let r=0;r<H;r+=E)for(let c=0;c<W;c+=E){
    const tag=pieces[index++],raw=atob(tag.textContent);
    tag.remove();tag.textContent='';
    const bytes=new Uint8Array(raw.length);
    for(let k=0;k<raw.length;k++)bytes[k]=raw.charCodeAt(k);
    const h=Math.min(E,H-r),w=Math.min(E,W-c);
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    const block=new Uint8Array(await new Response(stream).arrayBuffer());
    check(block.length===4*h*w,'Unexpected block length');
    for(let j=0;j<4;j++)restore(block,j*h*w,layers[j],r,c,h,w);
    $('progress').value=Math.round(index*100/count);
  }
  let valid=0,graded=0,positive=0;
  for(let k=0;k<N;k++){
    const f=flags[k];if(!f)continue;
    valid++;graded+=!!(f&16);positive+=!!(f&32);
  }
  check(valid===meta.valid&&graded===meta.graded&&positive===meta.positive,'Coverage totals differ');
}
function rgb(r,g,b){return new Uint32Array(new Uint8ClampedArray([r,g,b,255]).buffer)[0]}
function palette(n,p){
  return Uint32Array.from({length:n},(_,i)=>{
    const f=i*(p.length-1)/(n-1),k=Math.min(p.length-2,Math.floor(f));
    return rgb(...p[k].map((a,j)=>Math.round(a+(p[k+1][j]-a)*(f-k))));
  });
}
const scores=palette(256,[[10,18,32],[32,84,115],[41,146,142],[170,211,129],[255,239,163]]);
const changes=palette(65,[[255,153,95],[14,25,36],[83,230,208]]);
const cover={2:rgb(244,153,103),4:rgb(55,104,139),6:rgb(255,225,122)};
const gray=Uint32Array.from({length:256},(_,x)=>{const v=(x-25)*255/130;return rgb(v,v,v)});
const missing=rgb(5,9,16),marked=rgb(255,224,116),empty=rgb(57,87,113),unknown=rgb(35,47,60);
const labels=['CT · plane 10','Mirror · 4','Full · 8','Change','Reference','Coverage'];
const hints=['25 – 155','0 – 255','0 – 255','Full − Mirror','Known marks','2 / 4 / 6 windows'];
function tint(mode,ct,a,b,f){
  if(!f)return missing;
  switch(mode){
    case 0:return gray[ct];
    case 1:return scores[a];
    case 2:return scores[b];
    case 3:return changes[clamp(32+b-a,0,64)];
    case 4:return f&32?marked:f&16?empty:unknown;
    case 5:return cover[f&15];
  }
}
function boundary(k){
  return (flags[k]&32) && (k<W||k>=N-W||k%W===0||k%W===W-1||
    !(flags[k-1]&flags[k+1]&flags[k-W]&flags[k+W]&32));
}
function picture(cv,w,h,fill){
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
  const ctx=cv.getContext('2d',{alpha:false}),image=ctx.createImageData(w,h);
  fill(new Uint32Array(image.data.buffer));
  ctx.putImageData(image,0,0);
}
// Overview imagery averages only actual supported pixels in each small block.
// The discrete reference and context-count displays use a single sampled address.
function overview(){
  const mode=Number($('overview').value),factor=6;
  const w=Math.ceil(W/factor),h=Math.ceil(H/factor);
  picture($('surface'),w,h,out=>{
    let i=0;
    for(let r=0;r<H;r+=factor)for(let c=0;c<W;c+=factor){
      const bottom=Math.min(r+factor,H),right=Math.min(c+factor,W);
      if(mode>=4){
        const k=Math.floor((r+bottom)/2)*W+Math.floor((c+right)/2);
        out[i++]=tint(mode,0,0,0,flags[k]);continue;
      }
      let ct=0,a=0,b=0,n=0;
      for(let y=r;y<bottom;y++)for(let x=c,j=y*W+c;x<right;x++,j++){
        if(!flags[j])continue;
        ct+=center[j];a+=mirror[j];b+=full[j];n++;
      }
      out[i++]=n?tint(mode,Math.round(ct/n),Math.round(a/n),Math.round(b/n),1):missing;
    }
  });
}
let x=0,y=0,rowStart=0,left=0,side=512,held=true,busy=0;
const points=new Set(), maxSide=Math.min(2048,H,W);
function position(v,h){
  rowStart=clamp(Math.round(v-side/2),0,H-side);
  left=clamp(Math.round(h-side/2),0,W-side);
}
function bounds(n){
  const offset=$('anchor').value==='corner'?0:Math.floor(n/2);
  const r=clamp(y-offset,0,H-n),c=clamp(x-offset,0,W-n);
  return [r,c,r+n,c+n];
}
function setHeld(v){
  held=v;$('hold').textContent=held?'Point held':'Hold point';
  $('hold').setAttribute('aria-pressed',String(held));
}
function rings(){
  const visible=x>=left&&y>=rowStart&&x<left+side&&y<rowStart+side;
  for(const id of ['ra','rb']){
    const e=$(id);e.hidden=!visible;
    e.style.left=(x-left+.5)/side*100+'%';e.style.top=(y-rowStart+.5)/side*100+'%';
  }
}
function cropLabel(){
  const n=Number($('size').value),[r,c,v,u]=bounds(n);
  $('exportInfo').textContent='Rows '+r+'–'+(v-1)+' · columns '+c+'–'+(u-1)+' · '+n+' × '+n+' original pixels. The square stays inside the scan.';
}
function readout(){
  const k=y*W+x, f=flags[k], mark=!f?'No signal':f&32?'Marked':f&16?'Unmarked':'Ungraded';
  const info=$('point');info.replaceChildren();
  function cell(name,value){
    const s=add(info,'span',name+' ');return add(s,'b',value);
  }
  cell('Row',y);cell('Col',x);
  cell('CT',f?center[k]:'—');cell('Mirror',f?mirror[k]:'—');cell('Full',f?full[k]:'—');
  const d=f?full[k]-mirror[k]:0;
  const change=cell('Change',f?signed(d):'—');if(d)change.style.color=d>0?'var(--key)':'var(--coral)';
  cell('Windows',f&15);cell('Reference',mark).id='mark';
  const phone=$('mobileReadout');phone.replaceChildren();
  add(phone,'b','Row '+y+' · Col '+x);add(phone,'div',mark,'hot');
  if(f){
    add(phone,'div','CT '+center[k]+' · Δ '+signed(d));
    add(phone,'div','Mirror '+mirror[k]+' · Full '+full[k]);
  }
  $('uv').textContent='Level-0 bin  ·  rows '+(4*y)+'–'+(4*y+3)+'  ·  columns '+(4*x)+'–'+(4*x+3)+'  ·  control ('+((y+.5)/5).toFixed(1)+', '+((x+.5)/5).toFixed(1)+')';
  $('row').value=y;$('col').value=x;
  $('error').textContent='';$('save').textContent=points.has(k)?'Remove point':'Save point';
  for(const item of $('examples').querySelectorAll('button'))item.setAttribute('aria-pressed',String(item.dataset.key===String(k)));
  rings();cropLabel();
}
function detail(id,mode){
  const cv=$(id),sz=Math.min(1024,side),scale=side/sz;
  const outline=$('marks').checked && mode<=2;
  cv.style.imageRendering=side<cv.clientWidth?'pixelated':'auto';
  picture(cv,sz,sz,out=>{
    let i=0;
    for(let v=0;v<sz;v++){
      const addr=(rowStart+Math.floor((v+.5)*scale))*W+left;
      for(let u=0;u<sz;u++){
        const k=addr+Math.floor((u+.5)*scale);
        out[i++]=(outline&&boundary(k))?marked:tint(mode,center[k],mirror[k],full[k],flags[k]);
      }
    }
  });
}
function draw(){
  busy=0;
  const loc=$('locator');
  loc.style.top=rowStart/H*100+'%';loc.style.height=side/H*100+'%';
  loc.style.left=left/W*100+'%';loc.style.width=side/W*100+'%';
  for(const [id,slot] of [['a','left'],['b','right']]){
    const mode=Number($(slot).value);$(slot+'Legend').textContent=hints[mode];
    detail(id,mode);
  }
  $('span').textContent=side+' px';
  $('out').disabled=side>=maxSide;$('in').disabled=side<=32;
  rings();
}
function redraw(){if(!busy)busy=requestAnimationFrame(draw)}
function go(r,c,recenter=true){
  y=clamp(Math.floor(r),0,H-1);x=clamp(Math.floor(c),0,W-1);
  if(recenter){position(y,x);redraw()}
  readout();
}
function show(r,c){setHeld(true);go(r,c)}
function zoom(n){
  side=clamp(Math.round(n),32,maxSide);
  position(y,x);redraw();
}
function pair(i,j){$('left').value=String(i);$('right').value=String(j);redraw()}
function pageXY(cv,event){
  const box=cv.getBoundingClientRect();
  return [(event.clientY-box.top)/box.height,(event.clientX-box.left)/box.width];
}
function bind(cv,nav){
  let down;
  function select(e){
    const [r,c]=pageXY(cv,e);
    if(nav)show(r*H,c*W);
    else go(rowStart+clamp(Math.floor(side*r),0,side-1),left+clamp(Math.floor(side*c),0,side-1),false);
  }
  cv.onpointerdown=e=>{
    if(!e.isPrimary || e.button!==0)return;
    cv.setPointerCapture(e.pointerId);
    down={r:rowStart,c:left,pos:pageXY(cv,e),moved:false};
    if(nav)select(e);
  };
  cv.onpointermove=e=>{
    if(!e.isPrimary)return;
    if(!down){if(!nav&&!held&&e.pointerType==='mouse')select(e);return}
    if(nav){select(e);return}
    const [r,c]=pageXY(cv,e),dy=down.pos[0]-r,dx=down.pos[1]-c;
    if(!down.moved && Math.hypot(dy,dx)*cv.clientWidth<4)return;
    down.moved=true;setHeld(true);
    rowStart=clamp(Math.round(down.r+dy*side),0,H-side);
    left=clamp(Math.round(down.c+dx*side),0,W-side);
    go(rowStart+Math.floor(side/2),left+Math.floor(side/2),false);redraw();
  };
  cv.onpointerup=e=>{
    if(!e.isPrimary || !down)return;
    if(!down.moved){setHeld(true);select(e)}
    down=null;
  };
  cv.onpointercancel=cv.onlostpointercapture=()=>{down=null};
  cv.onkeydown=e=>{
    if(e.altKey||e.metaKey||e.ctrlKey)return;
    const n=e.shiftKey?16:1;
    const dir={ArrowLeft:[0,-n],ArrowRight:[0,n],ArrowUp:[-n,0],ArrowDown:[n,0]}[e.key];
    if(dir){
      const r=y+dir[0],c=x+dir[1];setHeld(true);
      go(r,c,r<rowStart||r>=rowStart+side||c<left||c>=left+side);
    }else if(e.key==='+'||e.key==='=')zoom(side/2);
    else if(e.key==='-')zoom(side*2);
    else if(e.key==='0')zoom(384);
    else if(e.key==='Escape')setHeld(false);
    else return;
    e.preventDefault();
  };
}
function jump(){
  const r=$('row').value.trim(),c=$('col').value.trim();
  if(!/^\d+$/.test(r)||!/^\d+$/.test(c)||Number(r)>=H||Number(c)>=W){
    $('error').textContent='Use rows 0–'+(H-1)+' and columns 0–'+(W-1)+'.';return;
  }
  show(Number(r),Number(c));
}

function download(name,parts,mime){
  const link=add(document.body,'a','');
  const url=URL.createObjectURL(new Blob(parts,{type:mime}));
  link.href=url;link.download=name;link.click();link.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function review(){
  const host=$('review');host.replaceChildren();$('csv').disabled=!points.size;
  $('listTitle').textContent='Review list · '+num(points.size);
  if(!points.size)return;
  const table=add(host,'table',''),head=add(table,'tr','');
  for(const title of ['Row, col','CT','Mirror','Full','Δ','Reference','Action'])add(head,'th',title);
  for(const k of points){
    const r=Math.floor(k/W),c=k%W,f=flags[k];
    const tr=add(table,'tr','');
    const jump=add(add(tr,'td',''),'button',r+', '+c);
    jump.onclick=()=>{show(r,c);$('app').scrollIntoView({block:'start'})};
    for(const n of [center[k],mirror[k],full[k],signed(full[k]-mirror[k])])add(tr,'td',f?n:'—');
    add(tr,'td',!f?'No signal':f&32?'Marked':f&16?'Unmarked':'Ungraded');
    add(add(tr,'td',''),'button','Remove').onclick=()=>{points.delete(k);readout();review()};
  }
}
function csvData(){
  const rows=['row,col,control_row,control_col,valid,coverage,center,mirror,full,full_minus_mirror,graded,mark'];
  for(const k of points){
    const r=Math.floor(k/W),c=k%W,f=flags[k];
    rows.push([r,c,(r+.5)/5,(c+.5)/5,Number(f!==0),f&15,
      f?center[k]:'',f?mirror[k]:'',f?full[k]:'',f?full[k]-mirror[k]:'',
      Number(!!(f&16)),f&16?Number(!!(f&32)):''].join(','));
  }
  return rows.join('\r\n')+'\r\n';
}

// A single-strip little-endian grayscale TIFF. The signed difference gets its
// own signed 16-bit samples. No display window or mark outline is baked in.
const encoder=new TextEncoder();
function tiff(name,n,row,col){
  const delta=name==='change',bps=delta?2:1;
  const desc=encoder.encode(JSON.stringify({sample:'PHerc0500P2',segment:'20250825181859--1',
    volume:'20250526151718',level:2,axes:'YX',origin_rc:[row,col],shape_rc:[n,n],
    map:name,license:'CC BY-NC 4.0',credit:'Vesuvius Challenge, see crop.json'})+'\0');
  const entries=12,metaAt=8+2+12*entries+4,first=(metaAt+desc.length+1)&~1;
  const size=n*n*bps;const u=new Uint8Array(first+size),v=new DataView(u.buffer);
  u[0]=u[1]=73;v.setUint16(2,42,true);v.setUint32(4,8,true);v.setUint16(8,entries,true);
  let at=10;
  function tag(id,type,value,count=1){
    v.setUint16(at,id,true);v.setUint16(at+2,type,true);v.setUint32(at+4,count,true);
    v.setUint32(at+8,value,true);at+=12;
  }
  tag(256,4,n);tag(257,4,n);tag(258,3,bps*8);tag(259,3,1);tag(262,3,1);
  tag(270,2,metaAt,desc.length);tag(273,4,first);tag(274,3,1);tag(277,3,1);
  tag(278,4,n);tag(279,4,size);tag(339,3,delta?2:1);
  u.set(desc,metaAt);
  const sources={center,mirror,full};
  const source=sources[name];let p=first;
  for(let r=row;r<row+n;r++){
    const k=r*W+col;
    if(source){u.set(source.subarray(k,k+n),p);p+=n;continue}
    for(let j=k;j<k+n;j++){
      const f=flags[j];
      if(delta){v.setInt16(p,full[j]-mirror[j],true);p+=2}
      else if(name==='coverage')u[p++]=f&15;
      else if(name==='valid')u[p++]=f?255:0;
      else u[p++]=(f&(name==='graded'?16:32))?255:0;
    }
  }
  check(p===u.length,'Unexpected image length');
  return u;
}
// ZIP32 stored entries. Max side 1024, fixed file list, no file-system access.
const crcTable=Uint32Array.from({length:256},(_,n)=>{
  for(let i=0;i<8;i++)n=(n>>>1)^((n&1)?0xedb88320:0);
  return n>>>0;
});
function crc(data){
  let n=-1;for(let j=0;j<data.length;j++)n=(n>>>8)^crcTable[(n^data[j])&255];
  return (n^-1)>>>0;
}
function zip(files){
  const local=[],directory=[];let offset=0,size=0;
  for(const [name,body] of files){
    const filename=encoder.encode(name),sum=crc(body);
    function header(central){
      const base=central?46:30,buf=new Uint8Array(base+filename.length),v=new DataView(buf.buffer);
      const u=(p,n)=>v.setUint16(p,n,true),i=(p,n)=>v.setUint32(p,n,true);
      i(0,central?0x02014b50:0x04034b50);
      if(central){u(4,0x0314);i(38,0x81a40000);i(42,offset)}
      const p=central?6:4;u(p,20);u(p+8,33);i(p+10,sum);
      i(p+14,body.length);i(p+18,body.length);u(p+22,filename.length);
      buf.set(filename,base);return buf;
    }
    const l=header(false),d=header(true);local.push(l,body);directory.push(d);
    offset+=l.length+body.length;size+=d.length;
  }
  const end=new Uint8Array(22),v=new DataView(end.buffer);
  v.setUint32(0,0x06054b50,true);v.setUint16(8,files.length,true);v.setUint16(10,files.length,true);
  v.setUint32(12,size,true);v.setUint32(16,offset,true);
  return [...local,...directory,end];
}
function exportCrop(){
  const n=Number($('size').value);
  check([128,256,384,512,1024].includes(n)&&n<=Math.min(H,W),'Invalid crop size');
  const [r,c]=bounds(n);
  const names=['center','mirror','full','change','valid','coverage','graded','marks'];
  const records=names.map(name=>[name+'.tif',tiff(name,n,r,c)]);
  const info={
    sample:'PHerc0500P2',segment:'20250825181859--1',volume:'20250526151718',level:2,
    axes:'YX',canvas_rc:[H,W],origin_rc:[r,c],shape_rc:[n,n],probe_rc:[y,x],
    control_rc:'(origin_rc + local_rc + 0.5) / 5',nominal_pitch_um:8.86,
    level0_bin_rc:'[4 * global_rc, 4 * global_rc + 4) per axis, nominal surface footprint',
    level0_origin_rc:[4*r,4*c],level0_shape_rc:[4*n,4*n],
    center:'Pooled CT plane 10 of 21. Keep valid.tif as the signal mask.',
    scores:'Mirror and Full are original uint8 score bytes. Change is signed int16 Full minus Mirror.',
    masks:'Valid is 255 where the stack has signal. Coverage counts contributing windows. Graded is 255 only within annotation support and valid. Ignore marks outside graded. Within graded, 255 means marked and 0 means unmarked.',
    method:'Cropped from the full score maps. No new inference, alignment or label interpolation.',
    credit:'Vesuvius Challenge CT and annotation contributors. https://scrollprize.org/data#how-to-cite',
    citation:"Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. Vesuvius Challenge – CT Scans of Herculaneum Papyri. Vesuvius Challenge.",
    model:'https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1',
    license:'CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/',
    sources:'https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.16.0/DATA.md',
    study:'https://github.com/sailawaycomesail/papyrus-surface-transfer/blob/v2.16.0/FRAGMENT.md',
    disclosure:'OpenAI Codex agents implemented and checked the software. No upstream endorsement.'
  };
  records.push(['crop.json',encoder.encode(JSON.stringify(info,null,2)+'\n')]);
  download('PHerc0500P2-r'+r+'-c'+c+'-'+n+'.zip',zip(records),'application/zip');
}
async function main(){
  await unpack();
  $('status').hidden=true;$('app').hidden=false;
  const inventory=$('inventory');
  add(inventory,'div',num(H)+' × '+num(W)+' · level 2 · 8.86 µm');
  add(inventory,'div',num(meta.valid)+' with signal · '+num(meta.graded)+' graded');
  for(const [id,index] of [['overview',2],['left',0],['right',2]]){
    const control=$(id);
    labels.forEach((label,i)=>control.add(new Option(label,i)));
    control.selectedIndex=index;control.onchange=id==='overview'?overview:redraw;
  }
  let presets=[...meta.examples];if(meta.outside)presets.push(meta.outside);
  presets.forEach(([r,c],i)=>{
    const button=add($('examples'),'button',i<meta.examples.length?'ABCD'[i]:'Ungraded');
    button.title='Row '+r+', column '+c;button.dataset.key=String(r*W+c);
    button.onclick=()=>{side=i===meta.examples.length?256:384;show(r,c)};
  });
  bind($('surface'),true);bind($('a'),false);bind($('b'),false);
  $('fit').onclick=()=>zoom(384);$('in').onclick=()=>zoom(side/2);$('out').onclick=()=>zoom(side*2);
  $('native').onclick=()=>zoom($('a').clientWidth);
  $('hold').onclick=()=>setHeld(!held);
  $('marks').onchange=redraw;$('go').onclick=jump;
  $('scorePair').onclick=()=>pair(1,2);$('diffPair').onclick=()=>pair(0,3);$('resetPair').onclick=()=>pair(0,2);
  for(const k of ['row','col']){
    $(k).onfocus=()=>setHeld(true);$(k).onkeydown=e=>{if(e.key==='Enter')jump()};
  }
  $('save').onclick=()=>{
    const k=y*W+x;if(points.has(k))points.delete(k);else points.add(k);
    setHeld(true);review();readout();
  };
  $('csv').onclick=()=>download('PHerc0500P2-points.csv',[csvData()],'text/csv;charset=utf-8');
  $('swap').onclick=()=>pair(Number($('right').value),Number($('left').value));
  $('anchor').onchange=$('size').onchange=cropLabel;
  $('crop').onclick=exportCrop;
  window.addEventListener('resize',redraw);
  overview();side=384;show(...presets[2]);
}
main().catch(err=>{
  $('app').hidden=true;$('status').hidden=false;
  $('progress').hidden=true;$('progressText').textContent='Could not open this copy. '+err.message;
});
