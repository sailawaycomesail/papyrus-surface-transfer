(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const show = (id,text) => { $(id).textContent = text; };
  const number = x => x.toLocaleString("en-US");
  const clamp = (v,low,high) => Math.max(low,Math.min(high,v));
  const option = (id,text,key) => $(id).add(new Option(text,key));
  const name = s => s[0].toUpperCase()+s.slice(1);
  function difference(v) {
    if (v==null) return "—";
    if (!v) return "0.000";
    const a=Math.abs(v);
    return (v>0?"+":"−")+(a<.00005?a.toExponential(0):a.toFixed(a<.0005?4:3));
  }
  const color = v => v>0?"gain":v<0?"loss":"";
  function ramp(stops) {
    return Array.from({length:256},(_,i)=>{
      const amount=i*(stops.length-1)/255, j=Math.min(stops.length-2,Math.floor(amount));
      return stops[j].map((v,c)=>Math.round(v+(stops[j+1][c]-v)*(amount-j)));
    });
  }
  function start() {
    const atlas=JSON.parse($("model").textContent), encoded=$("payload").textContent;
    const {areas,channels,methods,segments}=atlas;
    const scores=ramp([[22,36,58],[32,92,106],[40,153,135],[185,217,120],[255,241,173]]);
    const changes=ramp([[255,155,88],[38,50,62],[108,230,202]]);
    const excluded=[138,105,186], empty=[16,27,34], outline=[255,148,202];
    const views={
      overlap:["Overlap","64-pixel stride"],
      change:["Change","Overlap − fixed"],
      marks:["Marks","Coarse majority"],
      gates:["Excluded","By active support"]
    };
    const areaButtons=[];
    let index=0, mode="overlap", metric=0, data, area, cursor, bounds;
    const fieldsPerSide=128/atlas.bin;
    const method=()=>$("method").value;
    const scope=()=>$("panel").value;
    const gate=()=>scope()==="primary"?"guard":"common";
    const scoreKey=c=>(scope()==="primary"?"primary":method())+"_"+c;
    const frames=all(".frame");
    const maps=all("canvas");
    const labels=all(".target");
    if (atlas.bin!==4 || channels.length!==23 || areas.reduce((sum,a)=>sum+36*a.cells,0)!==encoded.length) {
      throw Error("Unexpected atlas size");
    }
    $("synthetic").hidden=!atlas.synthetic;
    for (const m of ["guard",...methods.filter(m=>m!=="guard")]) option("method",name(m),m);
    const lists=new Map();
    areas.forEach((a,i)=>{
      option("area",a.segment+" · Area "+a.area,i);
      if (!lists.has(a.segment)) {
        const div=document.createElement("div"), heading=document.createElement("h3");
        heading.textContent=a.segment; div.append(heading); $("areas").append(div);
        lists.set(a.segment,div);
      }
      const b=document.createElement("button"), text=document.createElement("span");
      b.className="areaButton"; text.textContent="Area "+a.area;
      b.append(text,document.createElement("span"),document.createElement("span"));
      b.onclick=()=>{choose(i);backToMaps();};
      lists.get(a.segment).append(b); areaButtons.push(b);
    });
    function backToMaps() {
      if (window.innerWidth<=1010) $("top").scrollIntoView();
    }
    function load(a) {
      const bytes=Uint8Array.from(atob(encoded.slice(a.offset,a.offset+36*a.cells)),c=>c.charCodeAt(0));
      const view=new DataView(bytes.buffer), [h,w]=a.shape, slots=h*w;
      const addresses=new Int32Array(a.cells);
      const d={addresses};
      for(let j=0;j<a.cells;j++) {
        const p=view.getUint32(4*j,true);
        if (p>=slots || (j && p<=addresses[j-1])) throw Error("Unexpected cell ordering");
        addresses[j]=p;
      }
      channels.forEach((k,i)=>{
        const plane=d[k]=new Uint8Array(slots);
        const base=(4+i)*a.cells;
        for(let j=0;j<a.cells;j++) plane[addresses[j]]=bytes[base+j];
      });
      return d;
    }
    function localIndex(r,c) {
      const y=r-area.start[0]/4,x=c-area.start[1]/4;
      return y<0||x<0||y>=area.shape[0]||x>=area.shape[1]?-1:y*area.shape[1]+x;
    }
    function coords(i) {
      return [area.start[0]/4+Math.floor(i/area.shape[1]),area.start[1]/4+i%area.shape[1]];
    }
    function field() { return cursor.map(x=>Math.floor(x/fieldsPerSide)*128); }
    function meanPair(row, measure=metric) {
      const pair=row[scope()][method()];
      const fixed=pair[0][measure], overlap=pair[1][measure];
      return [fixed,overlap,fixed==null||overlap==null?null:overlap-fixed];
    }
    function rankings() {
      const losses=[0,0], missing=[0,0];
      areas.forEach((a,i)=>{
        const button=areaButtons[i];
        const deltas=[0,1].map(which=>meanPair(a.stats,which)[2]);
        deltas.forEach((d,k)=>{
          const value=button.children[k+1];
          value.className=color(d);value.textContent=difference(d);
          if(d===null)missing[k]++;
          else if(d<0)losses[k]++;
        });
        button.classList.toggle("active",i===index);
        button.setAttribute("aria-current",String(i===index));
        button.setAttribute("aria-label",a.segment+" area "+a.area+", AP change "+difference(deltas[0])+", AUC change "+difference(deltas[1]));
      });
      const declineMetric=losses[metric]?metric:1-metric;
      $("decline").dataset.measure=String(declineMetric);
      $("decline").disabled=!losses[declineMetric];
      show("decline",losses[declineMetric]?"Next "+(declineMetric?"AUC":"AP")+" decline →":"No declines");
      show("areaNote","AP fell in "+losses[0]+" of "+areas.length+" areas. AUC fell in "+losses[1]+"."+
        (missing[0]||missing[1]?" Dashes mark undefined comparisons.":"")+" All share one scroll.");
      const tbody=$("rows");
      tbody.replaceChildren();
      for(const [label,stats] of [
        ["Area",area.stats],["Segment",segments[area.segment]],["Pooled",atlas.pooled],["Equal mean",atlas.macro]
      ]) {
        const tr=tbody.insertRow(), th=document.createElement("th");
        th.scope="row"; th.textContent=label; tr.append(th);
        tr.insertCell().textContent=stats.retained?number(stats.retained[scope()==="primary"?0:1]):"3 seg.";
        const [fixed,overlap,delta]=meanPair(stats);
        for(const v of [fixed,overlap]) tr.insertCell().textContent=v==null?"—":v.toFixed(3);
        const td=tr.insertCell(); td.textContent=difference(delta); td.className=color(delta);
      }
      const kept=area.retained[scope()==="primary"?0:1];
      show("scope",name(method())+" · "+(scope()==="primary"?"Guard-accepted":"six-way shared")+
        " centers. This area excludes "+number(area.total-kept)+" of "+number(area.total)+
        " supervised pixels. Ranks use original scores. Equal mean weights the three segments equally.");
      $("gateJump").disabled=kept===area.total;
    }
    function layout() {
      if (!area) return;
      const b=frames[0].clientWidth;
      if (!b) return;
      const ratio=bounds.w/bounds.h;
      const h=Math.min(b/ratio,450);
      for(const frame of frames) {
        frame.style.height=Math.max(116,h)+"px";
        frame.firstElementChild.style.width=(h*ratio)+"px";
        frame.firstElementChild.style.height=h+"px";
      }
    }
    function mapBounds() {
      const [r,c]=field();
      bounds=$("zoom").checked
        ?{r:r/4,c:c/4,h:fieldsPerSide,w:fieldsPerSide}
        :{r:area.start[0]/4,c:area.start[1]/4,h:area.shape[0],w:area.shape[1]};
    }
    function contours(i) {
      const w=area.shape[1];
      return data.mark[i]===2 && (i%w===0||i%w===w-1||data.mark[i-1]!==2||data.mark[i+1]!==2||
        data.mark[i-w]!==2||data.mark[i+w]!==2);
    }
    function draw() {
      mapBounds();
      const {r,c,h,w}=bounds;
      const ctx=maps.map(el=>{
        el.width=w; el.height=h;
        return el.getContext("2d");
      });
      const img=ctx.map(x=>x.createImageData(w,h));
      const fixed=data[scoreKey("fixed")], over=data[scoreKey("overlap")];
      const keep=data[gate()], grid=$("grid").checked, marks=$("marks").checked;
      for (let y=0;y<h;y++) for(let x=0;x<w;x++) {
        const i=localIndex(y+r,x+c), count=data.support[i];
        let left=empty,right=empty;
        if (count) {
          left=keep[i]?scores[fixed[i]]:excluded;
          if(mode==="gates") {
            right=!keep[i]?[255,142,82]:keep[i]<count?[222,186,85]:[49,92,93];
          } else if(mode==="marks") {
            right=data.mark[i]===2?outline:data.mark[i]===1?[46,69,84]:[101,101,100];
          } else if(!keep[i]) right=excluded;
          else if (mode==="change") right=changes[clamp(Math.round(127.5+(over[i]-fixed[i])*2.5),0,255)];
          else right=scores[over[i]];
          if(marks && contours(i)) {
            left=outline;
            if(mode==="overlap"||mode==="change") right=outline;
          }
        }
        const stripe=grid && (((y+r)%32===0 && (x+c)%4<2)||((x+c)%32===0 && (y+r)%4<2));
        const off=4*(y*w+x);
        for(let k=0;k<3;k++) {
          img[0].data[off+k]=stripe?215:left[k];
          img[1].data[off+k]=stripe?215:right[k];
        }
        img[0].data[off+3]=img[1].data[off+3]=255;
      }
      ctx.forEach((v,i)=>v.putImageData(img[i],0,0));
      layout(); inspect();
    }
    function inspect() {
      const [r,c]=cursor, p=localIndex(r,c), n=data.support[p]||0;
      const used=data[gate()][p]||0;
      const tile=field();
      show("address",[4*r,4*c].join(", "));
      show("origin",tile.join(", "));
      show("count",used+" / "+n);
      const pair=used?[data[scoreKey("fixed")][p],data[scoreKey("overlap")][p]]:null;
      show("scores",pair?pair.map(x=>(x/255).toFixed(3)).join(" → "):"—");
      const k=method(), available=(k==="raw"||k==="reference")?n:data[k][p]||0;
      show("cellInfo",n?[
        "Rows "+(4*r)+"–"+(4*r+3)+" · columns "+(4*c)+"–"+(4*c+3),
        name(k)+" valid "+available+"/"+n,
        "Restored "+data.restored[p]+" · lost "+data.lost[p],
        pair?"Bytes "+pair.join(" → ")+" · Δ score ≈ "+difference((pair[1]-pair[0])/255):"Excluded"
      ].join("  /  "):"This cell lies outside the selected area’s supervision.");
      const methodKey=["reference","raw"].includes(k)?"guard":k;
      show("command",n?["python eight_patch.py",area.segment,...tile,"--method",methodKey,"--check"].join(" "):
        "Select a supervised cell to inspect its field.");
      for(const mark of labels) {
        mark.hidden=!$("cursor").checked;
        mark.style.left=(c-bounds.c+.5)*100/bounds.w+"%";
        mark.style.top=(r-bounds.r+.5)*100/bounds.h+"%";
      }
    }
    function keyChip(rgb,title) {
      const chip=document.createElement("i");
      chip.className="chip"; chip.style.background="rgb("+rgb.join(",")+")";
      $("key").append(chip,document.createTextNode(title));
    }
    function updateMode() {
      const [title,sub]=views[mode];
      show("rightTitle",title);show("rightSub",sub);
      $("right").setAttribute("aria-label",title+" map");
      all("[data-view]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===mode)));
      $("key").replaceChildren();
      if(mode==="change") {
        const gradient=document.createElement("i"); gradient.className="ramp diff";
        $("key").append("−0.20",gradient,"+0.20");
      } else if(mode==="marks") {
        keyChip(outline,"Majority mark");keyChip([101,101,100],"Too sparse");
      } else if(mode==="gates") {
        keyChip([255,142,82],"All excluded");keyChip([222,186,85],"Some excluded");
      }
      show("explanation",({
        overlap:"Both maps average scores over the same retained centers in each 4 × 4 cell. Point or tap to inspect.",
        change:"Orange means lower predicted ink scores, mint higher. The display clips at ±0.20. A rise can be right or wrong.",
        marks:"Pink marks a strict majority in cells with at least eight supervised pixels. Sparse cells are gray. This overlay is approximate.",
        gates:"Orange cells lose every supervised pixel under the current rule. Yellow cells lose some. Teal cells retain them all."
      })[mode]);
      draw();
    }
    function choose(i) {
      index=(i+areas.length)%areas.length;
      area=areas[index]; data=load(area);
      $("area").selectedIndex=index;
      let best=Infinity;
      const [h,w]=area.shape;
      const retained=data[gate()];
      for(const j of data.addresses) {
        const d=(Math.floor(j/w)-(h-1)/2)**2+(j%w-(w-1)/2)**2+(retained[j]?0:h*h+w*w);
        if (d<best) {cursor=coords(j);best=d;}
      }
      rankings(); updateMode();
    }
    for(const el of maps) {
      function point(e) {
        const rect=el.getBoundingClientRect();
        cursor=[
          bounds.r+clamp(Math.floor((e.clientY-rect.top)*bounds.h/rect.height),0,bounds.h-1),
          bounds.c+clamp(Math.floor((e.clientX-rect.left)*bounds.w/rect.width),0,bounds.w-1)
        ];
        inspect();
      }
      el.addEventListener("pointermove",e=>{if(e.pointerType!=="touch")point(e);});
      el.addEventListener("click",point);
      el.addEventListener("keydown",e=>{
        const n=e.shiftKey?8:1;
        const offsets={ArrowLeft:[0,-n],ArrowRight:[0,n],ArrowUp:[-n,0],ArrowDown:[n,0]};
        if(!Object.hasOwn(offsets,e.key))return;
        const [dr,dc]=offsets[e.key];
        e.preventDefault();
        cursor=[clamp(cursor[0]+dr,bounds.r,bounds.r+bounds.h-1),clamp(cursor[1]+dc,bounds.c,bounds.c+bounds.w-1)];
        inspect();
      });
    }
    $("area").onchange=()=>choose($("area").selectedIndex);
    $("prev").onclick=()=>choose(index-1);
    $("next").onclick=()=>choose(index+1);
    $("method").onchange=()=>{
      if(method()!=="guard") $("panel").value="common";
      rankings(); draw();
    };
    $("panel").onchange=()=>{
      if(scope()==="primary") $("method").value="guard";
      rankings(); draw();
    };
    all("[data-view]").forEach(b=>b.onclick=()=>{mode=b.dataset.view;updateMode();});
    all("[data-metric]").forEach(b=>b.onclick=()=>{
      metric=Number(b.dataset.metric);
      all("[data-metric]").forEach(t=>t.setAttribute("aria-pressed",String(t===b)));
      rankings();
    });
    $("decline").onclick=()=>{
      const k=$("decline").dataset.measure;
      if(Number(k)!==metric) document.querySelector('[data-metric="'+k+'"]').click();
      for(let step=1;step<=areas.length;step++) {
        const i=(index+step)%areas.length;
        if(meanPair(areas[i].stats)[2]<0){choose(i);backToMaps();return;}
      }
    };
    $("gateJump").onclick=()=>{
      const p=localIndex(...cursor), retained=data[gate()];
      let target;
      for(const j of data.addresses) if(retained[j]<data.support[j]) {
        if (target===undefined) target=j;
        if (j>p) {target=j;break;}
      }
      if(target!==undefined) {
        cursor=coords(target); mode="gates";$("cursor").checked=true;updateMode();
      }
    };
    $("grid").onchange=$("marks").onchange=$("zoom").onchange=draw;
    $("cursor").onchange=inspect;
    document.addEventListener("keydown",e=>{
      if(e.altKey||e.ctrlKey||e.metaKey||e.target.matches("select,input"))return;
      const k=e.key.toLowerCase();
      if(k==="["||k==="]")choose(index+(k==="["?-1:1));
      else if(k==="m")$("marks").click();
      else if(k==="g")$("grid").click();
      else return;
      e.preventDefault();
    });
    window.addEventListener("resize",layout);
    const total=areas.map(a=>a.total);
    choose(total.indexOf(Math.max(...total)));
    $("failure").hidden=true;
  }
  try {start();}
  catch (error) {
    show("failure","The atlas could not be read. Check the file against the release digest.");
    throw error;
  }
})();
