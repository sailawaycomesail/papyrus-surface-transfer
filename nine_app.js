// Local data only. Each padded field has independent base64 boundaries.
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  function start() {
    const model = JSON.parse($("model").textContent);
    const {fields, order, pooled} = model;
    const payload = $("payload").textContent;
    const pixels = 128 * 128, n = order.length;
    const record = Math.ceil((2 * n * pixels + (n + 2) * pixels / 8) / 3) * 4;
    if (payload.length !== fields.length * record) throw Error("Incomplete field data");
    const titles = {
      previous: "Previous", unchanged: "Unchanged", axial: "Axial", reference: "Reference",
      native: "Native", wide: "Wide", smooth: "Smooth", guard: "Guard", raw: "Raw"
    };
    const panels = {
      common: "Eight-way common",
      native_guard: "Native ∩ Guard",
      guard_accepted: "Guard accepted",
      guard_restored: "Guard restored",
      triple: "Native ∩ Guard ∩ Raw",
      raw_common: "Common ∩ Raw"
    };
    const number = v => v.toLocaleString("en-US");
    const option = (id, label, key) => $(id).add(new Option(label, key));
    const pad = i => String(i).padStart(2, "0");
    const clamp = v => Math.max(0, Math.min(127, v));
    const names = () => [$("left").value, $("right").value];
    const map = $("map");
    const marks = document.querySelectorAll(".mark");
    const tiles = document.querySelectorAll(".tile");
    const [guard, native, raw] = ["guard", "native", "raw"].map(m => order.indexOf(m));
    const ramp = [[17,29,44], [35,88,96], [49,155,139], [188,214,125], [255,243,187]];
    const palette = Array.from({length:256}, (_, v) => {
      const t = 4 * v / 255, j = Math.min(3, Math.floor(t));
      return ramp[j].map((a,k) => Math.round(a + (t-j) * (ramp[j+1][k]-a)));
    });
    let active = 0, row = 64, col = 64, data;
    $("notice").hidden = !model.synthetic;
    $("credits").textContent = model.credits;
    fields.forEach(({origin:[r,c]},i) => option("field", pad(i+1) + " / " + fields.length + " · " + r + ", " + c, i));
    for (const m of order) {
      for (const id of ["left", "right"]) option(id, titles[m], m);
      if (m !== "raw" && m !== "reference") option("export", titles[m], m);
    }
    $("left").value = "unchanged";
    $("right").value = "guard";
    $("export").value = "guard";

    function decode(index) {
      const rawBytes = atob(payload.slice(index * record, (index+1) * record));
      const bytes = Uint8Array.from(rawBytes, c => c.charCodeAt(0));
      const ct = bytes.subarray(0, pixels*n);
      const score = bytes.subarray(pixels*n, pixels*n*2);
      const packed = bytes.subarray(pixels*n*2);
      const bits = new Uint8Array((n+2) * pixels);
      for (let k=0; k<bits.length; k++) bits[k] = (packed[k>>3] >> (k&7)) & 1;
      const valid = bits.subarray(0, n*pixels);
      const validation = bits.subarray(n*pixels, (n+1)*pixels);
      const rawFinite = bits.subarray((n+1)*pixels);
      const counts = new Uint32Array(256);
      let total = 0;
      const common = new Uint8Array(pixels).fill(1);
      for (let k=0; k<valid.length; k++) {
        if (valid[k]) { counts[ct[k]]++; total++; }
        else if (k < raw*pixels) common[k % pixels] = 0;
      }
      function percentile(q) {
        const target = Math.max(1, Math.ceil(total * q));
        let sum = 0;
        for (let i=0; i<256; i++) if ((sum+=counts[i]) >= target) return i;
        return 255;
      }
      const low = percentile(.01), high = percentile(.99);
      return {ct,score,valid,validation,rawFinite,common,window:low<high?[low,high]:[0,255]};
    }

    const axes = [0,1].map(k => fields.map(f => f.origin[k]/128));
    const [r0,c0] = axes.map(a => Math.min(...a));
    const [r1,c1] = axes.map(a => Math.max(...a));
    const pitch = 546 / Math.max(r1-r0+1, c1-c0+1);
    const locations = fields.map(({origin:[r,c]}) => [
      300 + (c/128 - (c0+c1)/2) * pitch,
      300 + (r/128 - (r0+r1)/2) * pitch
    ]);
    map.width = map.height = 600;
    for (const range of ["Rows " + 128*r0 + "–" + (128*r1+127), "Cols " + 128*c0 + "–" + (128*c1+127)]) {
      const text=document.createElement("span");
      text.textContent=range; $("extent").append(text);
    }
    function drawMap() {
      const ctx = map.getContext("2d"), [cx,cy] = locations[active];
      ctx.clearRect(0,0,600,600);
      const box = (x,y,size) => ctx.fillRect(x-size/2,y-size/2,size,size);
      ctx.fillStyle = "#dfe2da";
      const step = pitch * Math.ceil(32 / pitch);
      for (let y=cy%step; y<600; y+=step) {
        for (let x=cx%step; x<600; x+=step) box(x,y,4);
      }
      ctx.fillStyle="#b6c5bb";
      ctx.fillRect(cx-1, 0, 2, 600);
      ctx.fillRect(0, cy-1, 600, 2);
      ctx.fillStyle="#508b80";
      for (const [x,y] of locations) box(x,y,pitch*.85);
      ctx.fillStyle="#fff9df"; box(cx,cy,pitch+5);
      ctx.fillStyle="#af4b19"; box(cx,cy,pitch*.91);
      ctx.beginPath();
      ctx.arc(cx,cy,Math.max(15,pitch*.86),0,Math.PI*2);
      ctx.lineWidth=4;
      ctx.strokeStyle="#873e18";
      ctx.stroke();
    }
    map.addEventListener("click", e => {
      const b = map.getBoundingClientRect();
      const x = (e.clientX-b.left)*600/b.width, y = (e.clientY-b.top)*600/b.height;
      const dist = locations.map(([u,v]) => Math.hypot(u-x,v-y));
      const best = Math.min(...dist);
      if (best <= Math.max(.72*pitch,18)) {
        choose(dist.indexOf(best));
        if (getComputedStyle($("jump")).display !== "none") $("top").scrollIntoView();
      }
    });

    function matched(i) {
      if (!data.validation[i]) return false;
      const g = data.valid[guard*pixels+i], a = data.valid[native*pixels+i], finite = data.rawFinite[i];
      switch ($("panel").value) {
        case "common": return data.common[i];
        case "native_guard": return a && g;
        case "guard_accepted": return g && finite;
        case "guard_restored": return g && !a && finite;
        case "triple": return g && a && finite;
        case "raw_common": return data.common[i] && finite;
      }
    }
    function paint(id, j, heat, [lo,hi], dim) {
      const ctx = $(id).getContext("2d"), image = ctx.createImageData(128,128);
      const dst = image.data;
      for (let i=0, k=pixels*j; i<pixels; i++, k++) {
        let rgb;
        if (!data.valid[k] || (heat && j===raw && !data.rawFinite[i])) {
          rgb = ((i%128+(i>>7))&4) ? [113,48,75] : [189,114,131];
        } else if (heat) {
          rgb = palette[data.score[k]];
        } else {
          const g = Math.max(0, Math.min(255, Math.round((data.ct[k]-lo) * 255/(hi-lo))));
          rgb = [g,g,g];
        }
        const f = dim[i] ? .18 : 1;
        for (let t=0;t<3;t++) dst[i*4+t] = Math.round(rgb[t]*f);
        dst[i*4+3] = 255;
      }
      ctx.putImageData(image,0,0);
    }
    function draw() {
      const range = $("contrast").checked ? data.window : [0,255];
      $("windowLabel").textContent = "Window " + range.join("–") + " · both sides";
      const dim = new Uint8Array(pixels), mode=$("focus").value;
      if (mode!=="all") {
        for (let i=0;i<pixels;i++) dim[i] = !(mode==="matched" ? matched(i) : data.validation[i]);
      }
      names().forEach((method,i) => {
        const side = i===0 ? "A":"B", j = order.indexOf(method);
        paint("ct"+side, j, false, range, dim);
        paint("score"+side, j, true, range, dim);
      });
      inspect();
    }
    function inspect() {
      const [top,left] = fields[active].origin, i = row*128+col;
      $("position").textContent = (top+row) + ", " + (left+col);
      $("pixelState").textContent = "Local " + row + ", " + col + " · " +
        (matched(i) ? "In ranking" : data.validation[i] ? "Validation only" : "Outside validation");
      for (const mark of marks) {
        mark.hidden = !$("cursor").checked;
        mark.style.left = (col+.5)*100/128+"%";
        mark.style.top = (row+.5)*100/128+"%";
      }
      names().forEach((method,l) => {
        const side=l===0?"A":"B", j=order.indexOf(method), k=j*pixels+i;
        $("ctVal"+side).textContent = data.valid[k] ? data.ct[k] : "—";
        $("scoreVal"+side).textContent = data.valid[k] && (j!==raw || data.rawFinite[i])
          ? (data.score[k]/255).toFixed(3) : "—";
      });
    }
    function rank() {
      const mode=$("panel").value, el=$("metrics");
      el.replaceChildren();
      let missingRaw = false, undefinedRank = false;
      for (const [label, panel] of [["Field",fields[active].panels], ["Pooled",pooled]]) {
        const current=panel[mode];
        const heading=el.insertRow();
        heading.className="section";
        for (const text of [label, number(current.n)+" px"]) {
          const th = document.createElement("th");
          th.textContent=text;
          if (heading.childElementCount) th.colSpan=2;
          heading.append(th);
        }
        for (const [i,metric] of ["AP","AUC"].entries()) {
          const tr=el.insertRow();
          const th = document.createElement("th");
          th.textContent=metric; tr.append(th);
          for (const m of names()) {
            let score = current.scores[m];
            if (m==="raw" && mode==="common") {
              if (current.n === panel.raw_common.n) score=panel.raw_common.scores.raw;
              else missingRaw=true;
            }
            if (score && score[i]==null) undefinedRank=true;
            tr.insertCell().textContent = score && score[i]!=null ? score[i].toFixed(3) : "—";
          }
        }
      }
      $("rankNote").textContent = missingRaw ? "Raw has missing predictions on this support. Unmatched results are hidden." :
        undefinedRank ? "A dash means no scored pixels or only one class. Ranks use the original scores." :
        "Full-precision scores · one segment. Nearby fields may share texture.";
    }
    function command() {
      const [r,c] = fields[active].origin, m=$("export").value;
      $("command").value = "python nine_export.py " + r + " " + c + " r" + r + "-c" + c + "-" + m + " --method " + m;
      $("copyMsg").textContent="";
    }
    function compare() {
      const selected=names(), last=$("panel").value;
      $("panel").replaceChildren();
      for (const [key,title] of Object.entries(panels)) {
        if (key==="common" || selected.every(m => m in pooled[key].scores)) option("panel",title,key);
      }
      if (Array.from($("panel").options).some(o => o.value===last)) $("panel").value=last;
      rank(); draw();
    }
    function choose(i) {
      active = (i+fields.length)%fields.length;
      $("field").selectedIndex=active;
      data = decode(active);
      $("location").textContent = fields[active].origin.join(", ");
      drawMap(); command(); compare();
    }
    function swap() {
      const [a,b]=names();
      $("left").value=b; $("right").value=a; compare();
    }
    for (const canvas of tiles) {
      function move(e) {
        const b=canvas.getBoundingClientRect();
        row = clamp(Math.floor((e.clientY-b.top)*128/b.height));
        col = clamp(Math.floor((e.clientX-b.left)*128/b.width));
        inspect();
      }
      canvas.addEventListener("pointermove", e=>{ if (e.pointerType!=="touch") move(e); });
      canvas.addEventListener("click",move);
      canvas.addEventListener("keydown",e=>{
        const step=e.shiftKey?8:1;
        if (e.key==="ArrowRight") col=clamp(col+step);
        else if (e.key==="ArrowLeft") col=clamp(col-step);
        else if (e.key==="ArrowUp") row=clamp(row-step);
        else if (e.key==="ArrowDown") row=clamp(row+step);
        else return;
        e.preventDefault();
        inspect();
      });
    }
    document.addEventListener("keydown",e=>{
      if (e.altKey || e.ctrlKey || e.metaKey || e.target.matches("select, input, textarea")) return;
      if (e.key==="[") choose(active-1);
      else if (e.key==="]") choose(active+1);
      else if (e.key.toLowerCase()==="s") swap();
      else return;
      e.preventDefault();
    });
    $("prev").onclick=()=>choose(active-1);
    $("next").onclick=()=>choose(active+1);
    $("field").onchange=()=>choose($("field").selectedIndex);
    $("jump").onclick=()=>$("mapSection").scrollIntoView({block:"center"});
    $("swap").onclick=swap;
    function preset(method, support) {
      $("left").value=method; $("right").value="guard";
      compare();
      $("panel").value=support;
      rank(); draw();
      if (getComputedStyle($("jump")).display !== "none") $("top").scrollIntoView();
    }
    $("primary").onclick=()=>preset("unchanged","common");
    $("control").onclick=()=>preset("raw","guard_accepted");
    const restored = fields.map((f,i) => f.panels.guard_restored.n ? i : -1).filter(i => i>=0);
    $("restored").hidden = !restored.length;
    $("restored").onclick=()=>{
      const next = restored.find(i => i>active) ?? restored[0];
      $("left").value="raw"; $("right").value="guard";
      $("focus").value="all"; $("cursor").checked=true;
      choose(next);
      $("panel").value="guard_restored";
      let best=Infinity;
      for (let i=0; i<pixels; i++) {
        const r=i>>7, c=i%128;
        const distance=(r-63.5)**2+(c-63.5)**2;
        if (distance<best && matched(i)) {
          best=distance; row=r; col=c;
        }
      }
      rank(); draw();
      if (getComputedStyle($("jump")).display !== "none") $("top").scrollIntoView();
    };
    $("left").onchange=$("right").onchange=compare;
    $("panel").onchange=()=>{rank();draw();};
    $("cursor").onchange=inspect;
    $("contrast").onchange=$("focus").onchange=draw;
    $("export").onchange=command;
    $("copy").onclick=async()=>{
      const command=$("command");
      try {
        await navigator.clipboard.writeText(command.value);
        $("copyMsg").textContent="Copied";
      } catch {
        command.focus(); command.select();
        $("copyMsg").textContent="Selected for copying";
      }
    };
    const coverage=fields.map(f=>f.panels.common.n);
    choose(coverage.indexOf(Math.max(...coverage)));
    $("failure").hidden=true;
  }
  try { start(); }
  catch (err) {
    $("failure").textContent="Unable to read this local copy. Check the file against the release digest.";
    throw err;
  }
})();
