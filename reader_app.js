// Interactive layer inspection. Geometry, CT and scores are embedded in the page.
"use strict";
const $=id=>document.getElementById(id);
const model=JSON.parse($("catalog").textContent);
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const num=x=>x.toLocaleString("en-US");
const fixed=(x,k=5)=>Number.isFinite(x)?x.toFixed(k):"—";
const labels={smooth:"Smooth",unchanged:"Unchanged",axial:"Axial"};
const traceColors={smooth:"#19cadd",unchanged:"#ff922e",axial:"#e398ff"};
const score=["#15243b","#175070","#127d83","#49aa95","#accc82","#f8df74","#fff6cf"];
const gray=["#000000","#ffffff"];
const modes={
 stack:["December CT",gray,"Smooth transfer at the selected depth."],
 blended:["Blended score",score,"Overlapping windows with Hann weights."],
 isolated:["Isolated score",score,"One prediction per tile position."],
 spread:["Window spread",["#1a1b36","#564678","#a46585","#e79c67","#fff1ad"],"Weighted standard deviation."],
 count:["Coverage",["#27374c","#26857d","#fbdf73"],"Contributing windows per pixel."],
 previous:["Earlier CT",gray,"Earlier scan and grid, fixed plane 10."],
 unchanged:["Unchanged CT",gray,"December scan, old grid, fixed plane 10."],
 axial:["Axial CT",gray,"Axial correction, fixed plane 10."],
};
const presets={inspect:["stack","blended"],align:["unchanged","stack"],seams:["isolated","blended"]};
const lookups={};
for(const [key,[,colors]] of Object.entries(modes)){
 const stops=colors.map(s=>s.slice(1).match(/../g).map(k=>parseInt(k,16)));
 lookups[key]=Array.from({length:1025},(_,i)=>{
  const x=i*(stops.length-1)/1024,j=Math.min(stops.length-2,Math.floor(x));
  return stops[j].map((v,p)=>Math.round(v+(stops[j+1][p]-v)*(x-j)));
 });
}
let field,which=0,H,W,N,row,col,z=10,zoom=1,firstY=0,firstX=0,cache={},drag=null;
let activeSite=null,currentBox=null,lastStamp="";
const marks=new Map();
const isLocal=model.fields[0].group==="local";
function decode([slot,width,count]){
 const raw=atob($(slot).textContent);
 if(raw.length!==width*count)throw new Error("Incomplete map data");
 const b=new Uint8Array(raw.length);
 for(let i=0;i<b.length;i++)b[i]=raw.charCodeAt(i);
 if(width===1)return b;
 if(new Uint8Array(new Uint16Array([1]).buffer)[0]===1)return new Float32Array(b.buffer);
 const view=new DataView(b.buffer),a=new Float32Array(count);
 for(let i=0;i<count;i++)a[i]=view.getFloat32(i*4,true);
 return a;
}
function hasXYZ(i){return Number.isFinite(field.xyz[i]);}
function value(k,i){
 if(k==="stack")return hasXYZ(i)?field.stack[z*N+i]:NaN;
 if(["previous","unchanged","axial"].includes(k)&&!field.common[i])return NaN;
 return field[k][i];
}
const isCT=k=>modes[k][1]===gray;
function colors(k,v,r,c){
 if(!Number.isFinite(v)||(k==="count"&&v===0))return (r+c)%9<3?[117,133,132]:[177,188,183];
 const m=isCT(k)?($("boost").checked?(v-12)/168:v/255):k==="count"?v/9:k==="spread"?v*2:v;
 return lookups[k][clamp(Math.round(m*1024),0,1024)];
}
function texture(w,h,pixel){
 const cv=document.createElement("canvas");cv.width=w;cv.height=h;
 const ctx=cv.getContext("2d"),im=ctx.createImageData(w,h),d=im.data;
 for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++){
  const rgb=pixel(y,x);
  d[i++]=rgb[0];d[i++]=rgb[1];d[i++]=rgb[2];d[i++]=255;
 }
 ctx.putImageData(im,0,0);return cv;
}
function surface(k){
 if(!cache[k])cache[k]=texture(W,H,(r,c)=>colors(k,value(k,r*W+c),r,c));
 return cache[k];
}
function resize(cv){
 const d=Math.min(3,Math.max(2,window.devicePixelRatio||1));
 const w=Math.max(1,Math.round(cv.clientWidth*d)),h=Math.max(1,Math.round(cv.clientHeight*d));
 if(cv.width!==w)cv.width=w;
 if(cv.height!==h)cv.height=h;
 const ctx=cv.getContext("2d");
 ctx.imageSmoothingEnabled=false;
 return [ctx,w,h,d];
}
function path(ctx,x,y,u,v){ctx.moveTo(x,y);ctx.lineTo(u,v);}
function viewSize(){
 const k=clamp(W/H,.6,1.7);
 return [clamp(Math.round(Math.max(H,W/k)/zoom),1,H),clamp(Math.round(Math.max(W,H*k)/zoom),1,W)];
}
function visible(center=false){
 const [h,w]=viewSize();
 firstY=clamp(center?row-Math.floor(h/2):clamp(firstY,row-h+1,row),0,H-h);
 firstX=clamp(center?col-Math.floor(w/2):clamp(firstX,col-w+1,col),0,W-w);
}
function layout(cv){
 const [h,w]=viewSize(),d=cv.width/Math.max(1,cv.clientWidth);
 const s=Math.min(cv.width/w,cv.height/h);
 const cw=Math.max(3*d,s*w),ch=Math.max(3*d,s*h);
 return {h,w,cw,ch,dx:(cv.width-cw)/2,dy:(cv.height-ch)/2,sx:cw/w,sy:ch/h};
}
function paint(cv,k){
 const [ctx,width,height,d]=resize(cv);
 const {h,w,cw,ch,dx,dy,sx,sy}=layout(cv);
 ctx.fillStyle="#20383d";ctx.fillRect(0,0,width,height);
 ctx.save();ctx.translate(dx,dy);ctx.drawImage(surface(k),firstX,firstY,w,h,0,0,cw,ch);
 ctx.beginPath();ctx.rect(0,0,cw,ch);ctx.clip();
 const X=x=>(x-firstX+.5)*sx,Y=y=>(y-firstY+.5)*sy;
 if($("tiles").checked){
  ctx.setLineDash([4*d,4*d]);ctx.lineWidth=d;ctx.beginPath();
  for(let i=1;i<w;i++)if((field.origin[1]+firstX+i)%128===0)path(ctx,i*sx,0,i*sx,ch);
  for(let i=1;i<h;i++)if((field.origin[0]+firstY+i)%128===0)path(ctx,0,i*sy,cw,i*sy);
  ctx.strokeStyle="#fdf8e7";ctx.stroke();ctx.lineDashOffset=4*d;ctx.strokeStyle="#35454c";ctx.stroke();ctx.setLineDash([]);
 }
 if(field.anchors&&$("pins").checked){
  for(const a of field.anchors){
   if(a.index===null)continue;
   const [r,c]=a.local_rc;
   ctx.beginPath();ctx.arc(X(c),Y(r),4*d,0,2*Math.PI);ctx.fillStyle="#122d39";ctx.fill();
   ctx.lineWidth=1.5*d;ctx.strokeStyle="#ffbb7b";ctx.stroke();
  }
 }
 if(currentBox&&$("size").value!=="full"){
  const [r,c,h,w]=currentBox;
  ctx.lineWidth=2*d;ctx.strokeStyle="#ff982f";ctx.strokeRect(X(c-.5),Y(r-.5),sx*w,sy*h);
 }
 const x=X(col),y=Y(row),gap=Math.max(3*d,Math.min(sx,sy)/2),extent=gap+10*d;
 ctx.beginPath();path(ctx,x-extent,y,x-gap,y);path(ctx,x+gap,y,x+extent,y);
 path(ctx,x,y-extent,x,y-gap);path(ctx,x,y+gap,x,y+extent);
 ctx.lineWidth=3*d;ctx.strokeStyle="#172c34";ctx.stroke();ctx.lineWidth=1.35*d;ctx.strokeStyle="#ffe9aa";ctx.stroke();
 if(Math.min(sx,sy)>7*d){ctx.lineWidth=d;ctx.strokeRect(x-sx/2,y-sy/2,sx,sy);}
 ctx.restore();
}
function band(vertical){
 const id=vertical?"col":"row",cv=$(id+"-slice"),[ctx,w,h,d]=resize(cv);
 const start=vertical?firstY:firstX,n=viewSize()[vertical?0:1];
 const image=texture(n,21,(plane,t)=>{
  const i=vertical?(t+start)*W+col:row*W+t+start;
  return colors("stack",hasXYZ(i)?field.stack[plane*N+i]:NaN,plane,t+start);
 });
 ctx.drawImage(image,0,0,w,h);
 const x=((vertical?row:col)-start+.5)*w/n,y=(z+.5)*h/21;
 ctx.beginPath();path(ctx,0,y,w,y);path(ctx,x,0,x,h);ctx.strokeStyle="#fba756";ctx.lineWidth=d;ctx.stroke();
 $(id+"-title").textContent=(vertical?"Column ":"Row ")+(vertical?col+field.origin[1]:row+field.origin[0]);
}
function legend(j,k){
 const [,palette,note]=modes[k];
 $("desc"+j).textContent=k==="stack"?"Smooth transfer · plane "+z+".":note;
 $("scale"+j).style.background="linear-gradient(90deg,"+palette.join(",")+")";
 const ticks=isCT(k)?($("boost").checked?["≤12","96","≥180"]:["0","128","255"]):k==="spread"?["0","0.25","0.5"]:k==="count"?["0","4","9"]:["0","0.5","1"];
 $("ticks"+j).replaceChildren(...ticks.map(t=>{const e=document.createElement("span");e.textContent=t;return e;}));
 const v=value(k,row*W+col);
 $("val"+j).textContent=fixed(v,isCT(k)||k==="count"?0:6);
 $("val"+j).title=Number.isFinite(v)?String(v):"No sample";
}
function status(i){
 const [r,c]=field.origin,ok=hasXYZ(i);
 $("coords").querySelector("textarea")?.remove();
 $("r").value=r+row;$("c").value=c+col;
 $("state").textContent=field.support[i]?"Supported":ok?"No prediction":"Outside trace";
 $("state").dataset.empty=field.support[i]?"no":"yes";
 $("copy").disabled=!ok;$("copy").textContent="Copy XYZ";
 for(const [j,k] of ["x","y","z"].entries()){
  const v=field.xyz[j*N+i];
  $(k).title=ok?String(v):"Missing";$(k).textContent=fixed(v,5);
 }
 $("ct-label").textContent="CT · plane "+z;
 $("depth-title").textContent="Plane "+z+" / 20";
 $("offset").textContent=(model.offsets[z]>0?"+":"")+(model.offsets[z]*9.362).toFixed(2)+" µm";
 $("depth").value=z;
 for(const k of ["ct","count","blended","isolated","spread","delta"]){
  const v=k==="ct"?value("stack",i):k==="delta"?field.blended[i]-field.isolated[i]:field[k][i];
  $(k).textContent=fixed(v,k==="ct"||k==="count"?0:6);
  $(k).title=Number.isFinite(v)?String(v):"Missing";
 }
 $("mark").disabled=!ok;
}
function nearest(){
 let best=null,dist=Infinity;
 for(const [i,t] of field.anchors.entries()){
  if(t.index===null)continue;
  const d=(t.local_rc[0]-row)**2+(t.local_rc[1]-col)**2;
  if(d<dist){best=i;dist=d;}
 }
 return best;
}
function section(){
 if(!field.anchors)return;
 const j=nearest(),a=field.anchors[j],xy=$("xy"),[ctx,w,h,d]=resize(xy);
 const [r,c]=a.local_rc;
 const isPoint=row===r&&col===c;
 $("sites").value=j;
 $("site-text").textContent=(isPoint?"At the cursor":"Nearest available site")+" · UV "+(r+field.origin[0])+", "+(c+field.origin[1])+" · Z "+a.center_xyz[2];
 $("xy-caption").textContent="Native 161 × 161 voxels · X right, Y down. Center XYZ "+a.center_xyz.join(", ")+".";
 $("locate").disabled=isPoint;
 for(const [i,el] of Array.from($("grid-sites").children).entries())el.setAttribute("aria-pressed",String(j===i));
 if(activeSite!==j||!cache.xy){
  cache.xy=texture(161,161,(y,x)=>colors("stack",field.xy[a.index*161*161+y*161+x],y,x));
  activeSite=j;
 }
 ctx.drawImage(cache.xy,0,0,w,h);
 const missing=[];
 for(const mode of ["unchanged","axial","smooth"]){
  if(!$(mode).checked)continue;
  const [start,n]=a.segments[mode],data=field["trace_"+mode];
  if(!n){missing.push(labels[mode]);continue;}
  ctx.beginPath();
  for(let i=4*start;i<4*(start+n);i+=4){
   path(ctx,(data[i]+.5)*w/161,(data[i+1]+.5)*h/161,(data[i+2]+.5)*w/161,(data[i+3]+.5)*h/161);
  }
  ctx.lineCap="round";ctx.lineWidth=1.45*d;ctx.strokeStyle=traceColors[mode];ctx.stroke();
 }
 $("absent").textContent=missing.length?"No crossing inside this frame for "+missing.join(", ")+".":"";
}
function box(){
 const key=$("size").value;
 if(key==="full")return [0,0,H,W];
 if(key==="custom"){
  const [y,x,h,w]=["br","bc","bh","bw"].map(k=>$(k).valueAsNumber);
  const r=y-field.origin[0],c=x-field.origin[1];
  if([r,c,h,w].every(Number.isInteger)&&r>=0&&c>=0&&h>=1&&w>=1&&r+h<=H&&c+w<=W)return [r,c,h,w];
  return null;
 }
 const k=Number(key);
 return [clamp(row-k/2,0,H-k),clamp(col-k/2,0,W-k),k,k];
}
function outline(){
 currentBox=box();
 const stamp=which+"-"+JSON.stringify(currentBox);
 if(stamp===lastStamp)return;
 lastStamp=stamp;
 $("receipt").textContent="";$("export").disabled=!currentBox;
 if(!currentBox){
  $("extent").textContent="Enter whole pixel bounds inside the selected field.";
  $("files").textContent="";return;
 }
 const [r,c,h,w]=currentBox;
 let mesh=false,covered=0;
 for(let y=r;y<r+h;y++)for(let x=c;x<c+w;x++){
  const i=y*W+x;covered+=field.support[i];
  if(!mesh&&y>r&&x>c&&hasXYZ(i)&&hasXYZ(i-1)&&hasXYZ(i-W)&&hasXYZ(i-W-1))mesh=true;
 }
 $("extent").textContent=h+" × "+w+" from UV "+(r+field.origin[0])+", "+(c+field.origin[1])+" · "+num(covered)+" supported";
 $("files").textContent=(mesh?"Includes a Villa TIFXYZ grid, ":"No complete 2 × 2 cell. TIFFs only, including ")+
   "21 CT planes, XYZ, score maps, masks, metadata and credits.";
 $("export").textContent=mesh?"Download grid and TIFFs ↓":"Download TIFFs ↓";
}
function render(){
 overview();
 const pair=[$("left").value,$("right").value];
 for(const [id,[a,b]] of Object.entries(presets))$(id).setAttribute("aria-pressed",String(pair[0]===a&&pair[1]===b&&(id!=="align"||z===10)));
 for(const [j,k] of pair.entries()){paint($("map"+j),k);legend(j,k);}
 band(false);band(true);section();status(row*W+col);
}
function overview(){
 outline();
 $("zoom").textContent=zoom===1?"Fit":zoom+"× · Fit";
 $("minus").disabled=zoom===1;$("plus").disabled=zoom>=zoomLimit();
}
function choose(r,c,center=false){
 row=clamp(r,0,H-1);col=clamp(c,0,W-1);visible(center);render();
}
function depth(k){
 if(k!==z){z=clamp(k,0,20);delete cache.stack;}
 if($("left").value!=="stack"&&$("right").value!=="stack")$("left").value="stack";
 render();
}
function preset(id){
 const [a,b]=presets[id];
 $("left").value=a;$("right").value=b;
 $("tiles").checked=id==="seams";
 z=10;delete cache.stack;render();
}
function goSite(i){
 const a=field.anchors[i];
 if(a.index!==null)choose(...a.local_rc,true);
}
function setupSites(){
 $("sites").replaceChildren();$("grid-sites").replaceChildren();$("corr").replaceChildren();
 for(const [j,a] of field.anchors.entries()){
  const [r,c]=a.local_rc,label=(r+field.origin[0])+", "+(c+field.origin[1]);
  const q=new Option("Site "+(j+1)+" · "+label,String(j));
  q.disabled=a.index===null;$("sites").add(q);
  const b=document.createElement("button");b.disabled=q.disabled;b.textContent=q.disabled?"Gap":label;
  b.title="Site "+(j+1)+" · UV "+label;b.onclick=()=>goSite(j);$("grid-sites").append(b);
 }
 for(const key of ["unchanged","axial","smooth"]){
  const tr=document.createElement("tr");
  for(const t of [labels[key],fixed(field.corr[key],4)]){
   const td=document.createElement("td");td.textContent=t;tr.append(td);
  }
  $("corr").append(tr);
 }
}
function range(el,low,high){el.min=low;el.max=high;}
function show(index){
 which=(index+model.fields.length)%model.fields.length;
 const meta=model.fields[which];field={...meta};
 for(const [k,desc] of Object.entries(meta.buffers))field[k]=decode(desc);
 [H,W]=field.shape;N=H*W;z=10;zoom=1;row=Math.floor(H/2);col=Math.floor(W/2);
 cache={};firstY=firstX=0;activeSite=null;drag=null;lastStamp="";
 const [r,c]=field.origin;
 $("field").value=which;
 $("address").textContent=field.sample+" / "+field.case;
 $("area").textContent="Rows "+r+"–"+(r+H-1)+" · columns "+c+"–"+(c+W-1);
 $("volume").textContent="Volume "+field.volume+" · "+num(field.supported)+" of "+num(N)+" scored.";
 $("sections").hidden=!field.anchors;$("anchor-label").hidden=!field.anchors;
 if(field.anchors)setupSites();
 range($("r"),r,r+H-1);range($("c"),c,c+W-1);range($("br"),r,r+H-1);range($("bc"),c,c+W-1);
 range($("bh"),1,H);range($("bw"),1,W);
 $("br").value=r;$("bc").value=c;$("bh").value=H;$("bw").value=W;
 for(const opt of $("size").options)opt.disabled=Number(opt.value)>Math.min(H,W);
 $("size").value="full";$("custom").hidden=true;
 $("live").hidden=!isLocal;
 if(isLocal)$("live").textContent="Local crop · "+field.method+". Fixed scanner slices and alternate grids are available in the published examples.";
 if(!isLocal&&$("left").value==="unchanged"&&$("right").value==="stack")preset("align");
 else render();
}
function zoomLimit(){return Math.min(64,2**Math.ceil(Math.log2(Math.max(H,W))));}
function magnify(v){zoom=clamp(v,1,zoomLimit());visible(true);render();}
function hit(cv,e){
 const b=cv.getBoundingClientRect(),{dx,dy,sx,sy,h,w}=layout(cv);
 const x=((e.clientX-b.left)*cv.width/b.width-dx)/sx,y=((e.clientY-b.top)*cv.height/b.height-dy)/sy;
 return {x,y,h,w};
}
function connect(cv){
 cv.onpointerdown=e=>{
  if(!e.isPrimary||e.button!==0||drag)return;
  const pos=hit(cv,e);
  if(pos.x<0||pos.x>=pos.w||pos.y<0||pos.y>=pos.h)return;
  cv.setPointerCapture(e.pointerId);
  drag={cv,id:e.pointerId,pos,x:firstX,y:firstY,r:row,c:col,moved:false};
 };
 cv.onpointermove=e=>{
  if(!drag||drag.cv!==cv||e.pointerId!==drag.id||zoom===1)return;
  const p=hit(cv,e),dy=Math.round(drag.pos.y-p.y),dx=Math.round(drag.pos.x-p.x);
  if(!dx&&!dy&&!drag.moved)return;
  drag.moved=true;
  firstX=clamp(drag.x+dx,0,W-p.w);firstY=clamp(drag.y+dy,0,H-p.h);
  row=drag.r+firstY-drag.y;col=drag.c+firstX-drag.x;render();
 };
 cv.onpointerup=e=>{
  if(!drag||drag.cv!==cv||e.pointerId!==drag.id)return;
  const p=hit(cv,e);
  if(!drag.moved&&p.x>=0&&p.x<p.w&&p.y>=0&&p.y<p.h)choose(firstY+Math.floor(p.y),firstX+Math.floor(p.x));
  drag=null;
 };
 cv.onpointercancel=cv.onlostpointercapture=e=>{if(drag&&e.pointerId===drag.id)drag=null;};
}
function keydown(e){
 const d={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key];
 if(d){e.preventDefault();const n=e.shiftKey?8:1;choose(row+n*d[0],col+n*d[1]);}
}
function stripClick(e,vertical){
 const b=e.currentTarget.getBoundingClientRect(),n=viewSize()[vertical?0:1];
 const p=clamp(Math.floor((e.clientX-b.left)/b.width*n),0,n-1);
 if(vertical)row=firstY+p;else col=firstX+p;
 depth(clamp(Math.floor((e.clientY-b.top)/b.height*21),0,20));
}
function save(name,b,mime){
 const url=URL.createObjectURL(new Blob([b],{type:mime})),el=document.createElement("a");
 el.href=url;el.download=name;document.body.appendChild(el);el.click();el.remove();
 setTimeout(()=>URL.revokeObjectURL(url),60000);
}
function bundle(){
 try{
  const q=box();
  if(!q)throw new Error("Check the bounds");
  const b=PapyrusExport.bundle(field,q,{credit:model.credit,offsets:model.offsets,method:field.method,source:model.source});
  const [y,x,h,w]=q;
  save([field.sample,field.case,"r"+(y+field.origin[0]),"c"+(x+field.origin[1]),h+"x"+w].join("-")+".zip",b,"application/zip");
  $("receipt").dataset.error="no";$("receipt").textContent="Prepared "+num(b.length)+" bytes. Check your browser downloads.";
 }catch(e){$("receipt").dataset.error="yes";$("receipt").textContent="Export failed. "+e.message;}
}
function mark(){
 const i=row*W+col;
 if(!hasXYZ(i))return;
 const k=[field.sample,field.case,field.volume,row+field.origin[0],col+field.origin[1],z];
 marks.set(k.join(","),[...k,model.offsets[z],...([0,1,2].map(p=>field.xyz[p*N+i])),value("stack",i),
  field.blended[i],field.isolated[i],field.spread[i],field.count[i]].map(v=>Number.isNaN(v)?"":v).join(","));
 markState();
}
function markState(){
 $("csv").disabled=!marks.size;$("csv").textContent="CSV ("+marks.size+")";$("clear").hidden=!marks.size;
 $("marknote").textContent=marks.size?"Saved in this tab. Download CSV before closing.":"Points stay in this tab until you close it.";
}
function init(){
 for(const [i,v] of model.fields.entries()){
  const label=v.group==="edge"?"partial edge":v.id.split("-").slice(1).join(" ");
  $("field").add(new Option((i+1)+" / "+model.fields.length+" · "+v.sample+" · "+label,String(i)));
 }
 $("view-xy").hidden=isLocal;
 $("view-xy").onclick=()=>$("sections").scrollIntoView({block:"start"});
 $("view-export").onclick=()=>document.querySelector(".export").scrollIntoView({block:"center"});
 $("back").onclick=()=>document.querySelector(".tools").scrollIntoView({block:"start"});
 document.querySelector("nav").hidden=isLocal;$("align").hidden=isLocal;
 if(isLocal)document.querySelector(".tools .set").style.gridTemplateColumns="1fr 1fr";
 for(const sel of [$("left"),$("right")]){
  for(const [k,v] of Object.entries(modes))if(!isLocal||!["previous","unchanged","axial"].includes(k))sel.add(new Option(v[0],k));
  sel.onchange=render;
 }
 $("left").value="stack";$("right").value="blended";
 $("prev").onclick=()=>show(which-1);$("next").onclick=()=>show(which+1);$("field").onchange=e=>show(Number(e.target.value));
 for(const id of Object.keys(presets))$(id).onclick=()=>preset(id);
 $("depth").oninput=e=>depth(Number(e.target.value));$("reset").onclick=()=>depth(10);
 $("boost").onchange=()=>{cache={};render();};
 for(const k of ["pins","tiles"])$(k).onchange=render;
 for(const k of ["smooth","axial","unchanged"])$(k).onchange=section;
 $("sites").onchange=e=>goSite(Number(e.target.value));$("locate").onclick=()=>goSite(nearest());
 $("plus").onclick=()=>magnify(zoom*2);$("minus").onclick=()=>magnify(zoom/2);$("zoom").onclick=()=>magnify(1);
 $("goto").onsubmit=e=>{e.preventDefault();choose($("r").valueAsNumber-field.origin[0],$("c").valueAsNumber-field.origin[1],true);};
 $("size").onchange=()=>{
  if($("size").value==="custom"&&currentBox){
   const [r,c,h,w]=currentBox;
   $("br").value=r+field.origin[0];$("bc").value=c+field.origin[1];$("bh").value=h;$("bw").value=w;
  }
  $("custom").hidden=$("size").value!=="custom";render();
 };
 for(const k of ["br","bc","bh","bw"])$(k).oninput=render;
 $("export").onclick=bundle;
 $("copy").onclick=async()=>{
  const i=row*W+col,text=[0,1,2].map(p=>field.xyz[p*N+i]).join(", ");
  try{await navigator.clipboard.writeText(text);$("copy").textContent="Copied";}
  catch{const v=document.createElement("textarea");v.value=text;v.setAttribute("aria-label","XYZ to copy");
   $("coords").append(v);v.style.width="100%";v.readOnly=true;v.select();
   let copied=false;try{copied=document.execCommand("copy");}catch{}
   if(copied)v.remove();else{v.onblur=()=>v.remove();v.focus();v.select();}
   $("copy").textContent=copied?"Copied":"Selected";
  }
 };
 $("mark").onclick=mark;$("clear").onclick=()=>{marks.clear();markState();};
 $("csv").onclick=()=>save("papyrus-points.csv",
  ["scroll,case,volume,uv_row,uv_column,plane,offset_voxels,x,y,z,ct,blended,isolated,spread,windows",...marks.values()].join("\r\n")+"\r\n","text/csv;charset=utf-8");
 for(const id of ["map0","map1"])connect($(id));
 for(const id of ["map0","map1","row-slice","col-slice"])$(id).onkeydown=keydown;
 $("row-slice").onclick=e=>stripClick(e,false);$("col-slice").onclick=e=>stripClick(e,true);
 $("loading").hidden=true;$("app").hidden=false;show(0);
 let frame=0;
 window.addEventListener("resize",()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(render);});
 document.body.dataset.loaded="yes";
}
try{init();}catch(e){$("loading").hidden=false;$("loading").textContent="Unable to open this data. Save a new copy of the HTML file. "+e.message;throw e;}
