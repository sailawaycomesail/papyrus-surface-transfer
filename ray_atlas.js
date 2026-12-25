(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const text = (id, value) => { el(id).textContent = value; };
  const model = JSON.parse(el("model").textContent);
  const {methods, fields} = model;
  const names = {native:"Native", wide:"Wide tangent", smooth:"Gaussian", guard:"Local guard"};
  const short = {native:"Native", wide:"Wide", smooth:"Gauss.", guard:"Guard"};
  const num = x => x.toLocaleString("en-US");
  const fmt = (q, places = 2) => q.toFixed(places).replace(/^-0(\.0+)$/, "0$1");
  const clamp = (v,lo,hi) => Math.max(lo,Math.min(hi,v));
  const list = (a,b) => Array.from({length:b-a},(_,i)=>i+a);
  const types = ["corners","mask","movement"];
  const palette = {
    corners:[[222,233,230],[240,175,66],[177,54,43],[101,55,160]],
    mask:[[222,233,230],[169,72,45],[0,128,110],[113,53,176]],
    movement:[[222,233,230],[166,206,203],[69,157,155],[9,100,118],[35,50,85],[177,54,43]]
  };
  const captions = {
    corners:["Passes bound","Rejected by margin","Nonpositive at a plane","Only between planes"],
    mask:["Kept","Masked in native and this view","Restored","Newly masked"],
    movement:["≤ 10⁻¹⁰ voxel","Up to 0.01","0.01–0.1","0.1–0.5","0.5–1","Over 1 voxel"]
  };
  const labels = {
    corners:["Passes bound","Margin failure","Fails on a plane","Between planes"],
    mask:["Kept","Masked","Restored","Newly masked"],
    movement:["Unchanged","≤ 0.01 voxel","0.01–0.1 voxel","0.1–0.5 voxel","0.5–1 voxel","> 1 voxel"]
  };
  const descriptions = {
    corners:"127 × 127 quads. The cursor gives a quad’s upper-left vertex. A margin failure alone does not prove a reversal.",
    mask:"128 × 128 pixels. Each pixel needs four passing neighboring quads. Exterior veto means the only failing neighbors lie outside this field.",
    movement:"128 × 128 rays, including masked rays. Colors show 3D displacement from native at the farthest plane in voxels. Each bin includes its upper limit."
  };
  let active, bits, roster, mode = "corners", r = 0, c = 0, top = 0, left = 0, side = 127, spots = [];
  const cards = {};
  const size = () => mode === "corners" ? 127 : 128;
  const decode = encoded => {
    const b = atob(encoded), map = new Uint8Array(128*128);
    let start = 0;
    for(let i=0;i<b.length;i+=3){
      const end = b.charCodeAt(i) + 256*b.charCodeAt(i+1);
      if(end<=start || end>map.length)throw Error("Invalid map run");
      map.fill(b.charCodeAt(i+2),start,end);
      start = end;
    }
    if(start !== map.length)throw Error("Incomplete map");
    return map;
  };
  function category(key,i) {
    const v=bits[key][i];
    if(mode==="corners")return (v&4)?2:(v&2)?3:v&1;
    if(mode==="movement")return v>>5;
    return bits.native[i]&8 ? (v&8?1:2) : (v&8?3:0);
  }
  function paint(){
    const total=size();
    for(const id of types)el(id).setAttribute("aria-pressed",String(mode===id));
    el("legend").replaceChildren(...captions[mode].map((name,j)=>{
      const entry=document.createElement("span"), dot=document.createElement("i");
      dot.className="swatch";
      dot.style.backgroundColor="rgb("+palette[mode][j]+")";
      entry.append(dot,name);
      return entry;
    }));
    text("hint",descriptions[mode]+" Tap a map or use the arrow keys. Shift moves eight cells.");
    const i=r*128+c, focus=active.origin.map((x,j)=>x+[r,c][j]);
    text("point",(mode==="corners"?"Quad":"Pixel")+" at row "+focus[0]+", col "+focus[1]);
    text("coords","Local "+r+", "+c+" · Control "+focus.map((x,j)=>fmt((x+.5)*active.step[j],4)).join(", "));
    for(const [j,id] of ["row","col"].entries()){
      const node=el(id);node.min=active.origin[j];node.max=active.origin[j]+total-1;node.value=focus[j];
    }
    text("viewport","Local rows "+top+"–"+(top+side-1)+" · cols "+left+"–"+(left+side-1));
    for(const k of methods){
      const {map,mark,cv,number,state} = cards[k], t=active.table[k];
      cv.width=cv.height=side;
      const ctx=cv.getContext("2d"), im=ctx.createImageData(side,side);
      for(let y=0;y<side;y++)for(let x=0;x<side;x++){
        const idx=(y+top)*128+x+left, at=4*(y*side+x);
        const color=palette[mode][category(k,idx)];
        im.data[at]=color[0];im.data[at+1]=color[1];im.data[at+2]=color[2];im.data[at+3]=255;
      }
      ctx.putImageData(im,0,0);
      const xp=100*(c-left+.5)/side+"%", yp=100*(r-top+.5)/side+"%";
      map.style.setProperty("--x",xp);map.style.setProperty("--y",yp);
      mark.style.left=xp;mark.style.top=yp;
      number.textContent=mode==="corners"?num(t.reversed)+" nonpositive":mode==="mask"?num(t.masked)+" masked":num(t.changed)+" moved";
      let value=labels[mode][category(k,i)];
      if(mode==="mask" && (bits[k][i]&16))value+=" · Exterior veto";
      if(mode==="movement" && (bits[k][i]&8))value+=" · Masked";
      state.textContent=value;
      cv.setAttribute("aria-label",names[k]+" at "+focus.join(", ")+". "+value+". Use arrow keys to move.");
    }
    const idx=spots.indexOf(i);
    text("focus-result",spots.length ? (idx<0 ? num(spots.length)+" matches" : num(idx+1)+" of "+num(spots.length)) : "No match here");
    el("back").disabled=el("forward").disabled=!spots.length;
  }

  function move(y,x,center=false) {
    const total=size();
    r=clamp(y,0,total-1);c=clamp(x,0,total-1);
    side=Math.ceil(total/Number(el("zoom").value));
    const start=(q,o)=>clamp(center?q-Math.floor(side/2):clamp(o,q+1-side,q),0,total-side);
    top=start(r,top);left=start(c,left);
    paint();
  }
  function controls(){
    for(const k of methods){
      const card=document.createElement("article");
      card.innerHTML='<h3></h3><div class="number"></div><div class="map"><canvas width="127" height="127" tabindex="0"></canvas><span class="mark"></span></div><div class="state"></div>';
      el("cards").append(card);
      const find=s=>card.querySelector(s);
      find("h3").textContent=names[k];
      const cv=find("canvas");cv.id=k;
      cards[k]={map:find(".map"),mark:find(".mark"),cv,number:find(".number"),state:find(".state")};
      cv.addEventListener("click",e=>{
        const box=cv.getBoundingClientRect();
        const pos=(v,a,b)=>clamp(Math.floor((v-a)*side/b),0,side-1);
        move(top+pos(e.clientY,box.top,box.height),left+pos(e.clientX,box.left,box.width));
      });
      cv.addEventListener("keydown",e=>{
        const delta={ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]}[e.key];
        if(!delta)return;
        e.preventDefault();
        const d=e.shiftKey?8:1;
        move(r+d*delta[0],c+d*delta[1]);
      });
    }
  }

  function locate(value,follow=true) {
    el("spot").value=value;
    const [y,x]=active.trace.cell;
    const test = {
      minimum:i=>i===y*128+x,
      native:i=>bits.native[i]&2,
      guard:i=>bits.guard[i]&2,
      guardReject:i=>bits.guard[i]&1,
      between:i=>methods.some(k=>(bits[k][i]&6)===2),
      restored:i=>(bits.native[i]&8)&&!(bits.guard[i]&8),
      new:i=>!(bits.native[i]&8)&&(bits.guard[i]&8),
      edge:i=>methods.some(k=>bits[k][i]&16),
      moved:i=>bits.guard[i]>>5
    }[value];
    mode=["restored","new","edge"].includes(value)?"mask":value==="moved"?"movement":"corners";
    spots=[];
    for(let i=0;i<16384;i++)if(test(i))spots.push(i);
    if(follow && spots.length)move(Math.floor(spots[0]/128),spots[0]%128,true);
    else move(r,c,true);
  }
  function cycle(d){
    if(!spots.length)return;
    const idx=spots.indexOf(r*128+c);
    const i=spots[idx<0?(d>0?0:spots.length-1):(idx+d+spots.length)%spots.length];
    move(Math.floor(i/128),i%128,true);
  }

  const metrics = [
    ["sampled","At a recorded depth"],["reversed","Any depth"],["rejected","Rejected quads"],
    ["new_rejected","Newly rejected"],["masked","Masked pixels"],["new_masked","Newly masked"],
    ["restored","Restored pixels"],["changed","Moved rays"],["peak","Peak shift (vox)"],
    ["rms","RMS shift (vox)"],["square_sum","Sum of squares (vox²)"],["minimum","Minimum J (vox²)"]
  ];
  function table(){
    const box=el("metrics");
    box.tHead.innerHTML='<tr><th scope="col">Measure</th>'+methods.map(k=>'<th scope="col"><span class="fullnames">'+names[k]+'</span><span class="mininames">'+short[k]+'</span></th>').join("")+"</tr>";
    const body=box.tBodies[0];body.replaceChildren();
    for(const [key,title] of metrics){
      const line=body.insertRow();
      const heading=document.createElement("th");heading.scope="row";heading.textContent=title;line.append(heading);
      for(const k of methods){
        const t=active.table[k],datum=key==="rms"?Math.sqrt(t.square_sum/16384):t[key];
        const td=line.insertCell();
        td.textContent=key==="square_sum"?fmt(datum,2):["peak","minimum","rms"].includes(key)?fmt(datum,4):num(datum);
        td.title=String(datum);
      }
    }
  }

  function selectField(){
    active=roster[el("site").selectedIndex];
    const j=roster.indexOf(active);
    el("prev").disabled=j===0;el("next").disabled=j===roster.length-1;
    text("count",(j+1)+" of "+roster.length+" fields");
    text("name",active.scan+" · "+active.segment+" · Field "+active.site);
    const [y,x]=active.origin;
    text("extent","Rows "+y+"–"+(y+127)+" · columns "+x+"–"+(x+127)+" · "+active.voxel+" µm voxels");
    bits=Object.fromEntries(methods.map(k=>[k,decode(active.bits[k])]));
    el("zoom").value="1";
    el("depth").value="min";
    text("copy-result","");
    el("command").value=["python ray_render.py",active.scan,active.segment,y,x,"ray-output","--fetch"].join(" ");
    text("origin","Run from the project directory with a new output path. The command requests scan data for volume "+active.target+". This page itself stays offline.");
    r=active.trace.cell[0];c=active.trace.cell[1];
    const feature={bad:"native",retained:"guard",restored:"restored",new:"new",between:"between"}[el("filter").value];
    locate(feature||"minimum");
    table();profile();
  }

  function filter(){
    const sample=el("sample").value, predicate=el("filter").value, sort=el("sort").value;
    const query=el("search").value.trim();
    const ok = t=>({
      all:true,bad:t.native.reversed,retained:t.guard.reversed,restored:t.guard.restored,new:t.guard.new_masked,
      between:methods.some(k=>t[k].sampled<t[k].reversed),clean:!t.native.rejected
    }[predicate]);
    const rank = t=>({native:-t.native.reversed,guard:-t.guard.reversed,minimum:t.native.minimum,restored:-t.guard.restored,new:-t.guard.new_masked,id:0}[sort]);
    roster=fields.filter(a=>(!sample||a.scan===sample)&&a.segment.includes(query)&&ok(a.table));
    roster.sort((a,b)=>rank(a.table)-rank(b.table)||(a.id<b.id?-1:1));
    el("site").replaceChildren(...roster.map(s=>new Option(s.scan+" · "+s.segment+" · "+"Field "+s.site,s.id)));
    el("body").hidden=el("navigation").hidden=roster.length===0;
    el("empty").hidden=roster.length>0;
    if(roster.length)selectField();
  }

  // The diagrams use the original XYZ corners and unit ray directions, not
  // color-map values. All methods share the native basis and the same units.
  const plus=(a,b)=>a.map((v,i)=>v+b[i]);
  const sub=(a,b)=>a.map((v,i)=>v-b[i]);
  const times=(a,s)=>a.map(v=>v*s);
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  const cross=(a,b)=>a.map((_,i)=>a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3]);
  const dep=j=>9.596*(j-10)+1.1995;
  function determinant(k,um){
    const {p,n,at:[y,x]}=active.trace, v=n[k].quad;
    const edge=(i,j)=>plus(sub(p.quad[i],p.quad[j]),times(sub(v[i],v[j]),um/active.voxel));
    return dot(cross(edge(2+x,x),edge(2*y+1,2*y)),v[2*y+x]);
  }
  const value=(q,d=4)=>Math.abs(q)>0 && Math.abs(q)<Math.pow(10,-d)?q.toExponential(2):fmt(q,d);
  const color=["#a33822","#007066"];
  const svg=(w,h,content,label)=>'<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+label+'">'+content+'</svg>';
  const line=(p,q,c,width=1,extra="")=>'<line x1="'+p[0]+'" y1="'+p[1]+'" x2="'+q[0]+'" y2="'+q[1]+'" stroke="'+c+'" stroke-width="'+width+'" '+extra+'/>';
  const path=(pts,c,width=1,extra="")=>'<polyline fill="none" points="'+pts.map(v=>v.join(",")).join(" ")+'" stroke="'+c+'" stroke-width="'+width+'" '+extra+'/>';
  const label=(x,y,txt,align="middle",sz=11)=>'<text x="'+x+'" y="'+y+'" fill="#3a5555" text-anchor="'+align+'" font-size="'+sz+'">'+txt+'</text>';
  const dotSVG=(p,c,r)=>'<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+c+'"/>';
  function rays(pair,t){
    const {anchor:i,neighbor:j,p,n}=active.trace;
    const origin=p.line[i],a=n.native.line[i];
    const lateral=sub(p.line[j],origin);
    const b=sub(lateral,times(a,dot(lateral,a)));
    const u=times(b,Math.sign(j-i)/Math.sqrt(dot(b,b)));
    const project=v=>[dot(v,a),dot(v,u)];
    const points=(k,z)=>p.line.map((v,h)=>project(plus(times(sub(v,origin),active.voxel),times(n[k].line[h],z))));
    const both=pair.map(k=>[points(k,dep(0)),points(k,dep(20)),points(k,0),points(k,t)]);
    const coords=both.flat(2);
    const [xs,ys]=[0,1].map(h=>coords.map(arr=>arr[h]));
    const range=v=>Math.max(...v)-Math.min(...v), mid=v=>(Math.max(...v)+Math.min(...v))/2;
    const scale=Math.min(288/Math.max(range(xs),1),183/Math.max(range(ys),1));
    const mx=mid(xs),my=mid(ys);
    const display=([x,y])=>[155+(x-mx)*scale,102+(y-my)*scale];
    for(const [m,view] of both.entries()){
      const [start,end,surface,selected]=view.map(slice=>slice.map(display));
      let g="";
      for(const h of list(0,start.length))g+=line(start[h],end[h],"#9aafac",1.25);
      g+=path(surface,"#173c41",1.7);
      for(const h of [i,j])g+=line(start[h],end[h],color[m],2.2);
      for(const h of [i,j])g+=dotSVG(selected[h],"#fff",4.6)+dotSVG(selected[h],color[m],3.1);
      g+=line([12,213],[12+50*scale,213],"#173c41",2.5)+label(17+50*scale,217,"50 µm","start");
      g+=label(298,217,"Depth →","end");
      el("fig"+m).innerHTML=svg(310,225,g,names[pair[m]]+" projected rays, two neighbors highlighted");
      text("read"+m,"Corner J "+value(determinant(pair[m],t))+" vox²");
    }
  }
  function plot(pair,t){
    const p=active.trace;
    const lo=dep(0),hi=dep(20);
    const values=pair.map(k=>list(0,201).map(i=>determinant(k,lo+(hi-lo)*i/200)));
    const proof=determinant("native",p.depth*active.voxel);
    if(Math.abs(proof-active.table.native.minimum)>1e-8)throw Error("Profile disagrees with the recorded minimum");
    const min=Math.min(0,...values.flat(),proof), max=Math.max(0,...values.flat()), pad=Math.max(.002,(max-min)*.085);
    const x=z=>50+(z-lo)/(hi-lo)*329, y=v=>12+(max+pad-v)/(max-min+2*pad)*166;
    const zeros=y(0);
    let g='<rect x="50" y="'+zeros+'" width="329" height="'+(178-zeros)+'" fill="#f9e6dd"/>';
    for(const v of [max,0,min].filter((v,i,a)=>a.indexOf(v)===i)){
      const yy=y(v);if(v!==0&&Math.abs(yy-zeros)<13)continue;
      g+=line([50,yy],[379,yy],v===0?"#465858":"#d6dfdc",1);
      g+=label(44,yy+4,fmt(v,2),"end",11);
    }
    for(const z of [lo,0,hi]){
      g+=label(x(z),196,z===0?"0":fmt(z,1));
      g+=line([x(z),12],[x(z),178],"#dae3df",1);
    }
    g+=label(214,216,"Signed depth (µm)");
    g+=line([x(t),9],[x(t),178],"#172f31",1.2,'stroke-dasharray="3 3"');
    for(let m=0;m<2;m++){
      const k=pair[m],a=values[m];
      g+=path(a.map((v,i)=>[50+i/200*329,y(v)]),color[m],2.25,m?'stroke-dasharray="6 3"':"");
      for(const j of list(0,21))g+=dotSVG([x(dep(j)),y(a[10*j])],color[m],2.15);
      const mark=[x(t),y(determinant(k,t))];g+=dotSVG(mark,"white",4.8)+dotSVG(mark,color[m],3.2);
    }
    el("chart").innerHTML=svg(396,224,g,"Signed determinant against physical depth. Native solid line. Comparison dashed.");
    text("chart-note","Native solid · "+names[pair[1]]+" dashed · dots at 21 recorded depths");
  }
  function profile(){
    const q=active.trace;
    const pair=["native",el("compare").value],z=el("depth").value;
    const t=z==="min"?q.depth*active.voxel:z==="zero"?0:dep(+z);
    const addr=q.cell.map((x,i)=>x+active.origin[i]),vertex=addr.map((x,i)=>x+q.at[i]);
    const fixed=q.axis===0?"column "+vertex[1]:"row "+vertex[0];
    text("trace-intro","Fixed example in this field · quad "+addr.join(", ")+" · corner "+vertex.join(", ")+". Each projection follows 17 rays along "+fixed+". The dark line is the surface. The dots mark the selected depth.");
    text("compare-name",names[pair[1]]+" rays");
    text("section-info","Offset "+fmt(t,4)+" µm · "+fmt(t/active.voxel,4)+" voxels");
    el("minus").disabled=t<=dep(0)+1e-7;el("plus").disabled=t>=dep(20)-1e-7;
    el("depth").dataset.um=String(t);
    rays(pair,t);plot(pair,t);
  }

  function save(){
    const {id,scan,segment,site,origin,step,voxel,target,table,trace}=active;
    const record={
      id,scan,segment,site,volume:target,voxel_um:voxel,origin_rc:origin,step_rc:step,
      shape_rc:[128,128],depth_um:list(0,21).map(dep),methods:names,metrics:table,
      source_fields_sha256:model.source,
      conventions:[
        "Coordinates are zero-based. Stored control coordinates are (origin_rc + local_rc + 0.5) times step_rc.",
        "Continuous nonpositive corner counts are reversed. Sampled counts are sampled. Moved rays exceed 1e-10 voxel at the farthest plane.",
        "Cell masks use 127 rows by 127 columns. Pixel masks use 128 by 128. Each listed run is [row, first column, exclusive final column], in local coordinates.",
        "The native minimum trace uses quad coordinates cell, corner offset at, and depth in voxels. p is XYZ in level-0 voxels. n contains directions.",
        "Quad vertices are in row-major order. The line contains 17 vertices along axis (0 row, 1 column), including the anchor and its neighbor. Each trace index is zero-based.",
        "Geometry alone does not establish correct sheet identity, CT support or global separation."
      ],
      trace, runs:{},
      license:"CC BY-NC 4.0. https://creativecommons.org/licenses/by-nc/4.0/",
      sources:"Vesuvius Challenge – CT Scans of Herculaneum Papyri. https://scrollprize.org/data",
      credits:el("attribution").textContent,
      changes:"Independent surface transfer, ray orientation diagnostics and masks by OpenAI Codex agents. See DATA.md and RAY_ATLAS.md."
    };
    const runs=(test,width)=>{
      const out=[];
      for(let y=0;y<width;y++){
        let start=-1;
        for(let x=0;x<=width;x++){
          if(x<width && test(128*y+x)){if(start<0)start=x;}
          else if(start>=0){out.push([y,start,x]);start=-1}
        }
      }
      return out;
    };
    for(const k of methods){
      const data=bits[k];
      record.runs[k]={
        rejected_quads:runs(i=>data[i]&1,127),nonpositive_quads:runs(i=>data[i]&2,127),
        sampled_quads:runs(i=>data[i]&4,127),masked_pixels:runs(i=>data[i]&8,128),
        exterior_only_pixels:runs(i=>data[i]&16,128),changed_pixels:runs(i=>data[i]>>5,128)
      };
    }
    const a=document.createElement("a");
    a.href=URL.createObjectURL(new Blob([JSON.stringify(record)+"\n"],{type:"application/json"}));
    a.download=id.replace("/","-")+"-rays.json";
    document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }

  const switchField=d=>{el("site").selectedIndex+=d;selectField()};
  const stepPlane=d=>{
    const t=+el("depth").dataset.um;
    const options=list(0,21);
    const next=(d<0?options.reverse():options).find(i=>d*(dep(i)-t)>1e-7);
    if(next!==undefined){el("depth").value=String(next);profile()}
  };
  controls();
  for(const scan of Object.keys(model.samples))el("sample").add(new Option(scan,scan));
  for(const i of list(0,21))el("depth").add(new Option(i+" · "+fmt(dep(i),4)+" µm",i));
  for(const k of ["sample","sort","filter"])el(k).onchange=filter;
  el("search").oninput=filter;
  el("clear").onclick=()=>{
    el("sample").value=el("search").value="";
    el("filter").value="all";el("sort").value="native";filter();
  };
  el("site").onchange=selectField;
  el("prev").onclick=()=>switchField(-1);el("next").onclick=()=>switchField(1);
  el("zoom").onchange=()=>move(r,c,true);
  el("spot").onchange=()=>locate(el("spot").value);
  el("back").onclick=()=>cycle(-1);el("forward").onclick=()=>cycle(1);
  el("go").onsubmit=e=>{e.preventDefault();move(+el("row").value-active.origin[0],+el("col").value-active.origin[1],true)};
  for(const id of types)el(id).onclick=()=>locate({corners:"minimum",mask:"restored",movement:"moved"}[id],false);
  el("jump").onclick=()=>{
    locate("minimum");
    el("maps").scrollIntoView({block:"start"});
    el("native").focus({preventScroll:true});
  };
  el("compare").onchange=profile;el("depth").onchange=profile;
  el("minus").onclick=()=>stepPlane(-1);el("plus").onclick=()=>stepPlane(1);
  el("export").onclick=save;
  el("copy").onclick=async()=>{
    const field=el("command");
    try{
      await navigator.clipboard.writeText(field.value);
      text("copy-result","Command copied.");
    }catch{
      field.focus();field.select();field.setSelectionRange(0,field.value.length);
      let copied=false;
      try{copied=document.execCommand("copy")}catch{}
      text("copy-result",copied?"Command copied.":"Command selected. Use your device’s copy action.");
    }
  };
  text("summary",fields.length+" fields · "+new Set(fields.map(f=>f.scan+"/"+f.segment)).size+" surfaces · "+Object.keys(model.samples).length+" scrolls");
  filter();
  document.body.dataset.ready="yes";
})();
