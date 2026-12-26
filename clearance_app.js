// SPDX-License-Identifier: MIT
(function runExplorer(){
"use strict";
const {fields, pairs, sources, pitch} = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const put = (id, value) => { $(id).textContent = value; };
const fmt = n => n.toLocaleString("en-US");
const um = n => n.toFixed(2);
const xy = p => p.map(v => v.toFixed(4)).join(", ");
const fieldId = f => `${f.case}-${f.origin.join("-")}`;
const label = f => `${f.case} · ${f.origin.join(" · ")}`;
const idForPoint = (wrap, rc) => `${wrap}-${rc.map(i => Math.floor(i / 128) * 128).join("-")}`;
const lookup = new Map(fields.map(f => [fieldId(f), f]));
const candidates = [...new Set(fields.map(f => f.case))].sort();
const addressSort = (a,b) => a.case.localeCompare(b.case) || a.origin[0] - b.origin[0] || a.origin[1] - b.origin[1];
const sum = rows => rows.reduce((n, f) => n + f.joint, 0);
let active = lookup.get(idForPoint(pairs[0].case, pairs[0].candidate));
let visible = [];
let plane = "XY", controlPlane = "XY";
let zoom = false;
let compactGap = 3;
const currentPair = () => pairs[Number($("witness").value)];
const dist = (f, area, source) => f[area].dist[source];

function closest(f, area, mode = $("source").value, metric = "um") {
  const options = sources.filter(q => mode === "all" || q === mode || (mode === "other" && q !== f.case));
  const source = options.reduce((a,b) => dist(f,area,b)[metric] < dist(f,area,a)[metric] ? b : a);
  return {source, ...dist(f, area, source)};
}
function limiting(f) { return closest(f, "context", "all", "depth_lower"); }
function eligible(f) {
  if ($("region").value !== "all" && $("region").value !== f.case) return false;
  switch ($("filter").value) {
    case "near": return closest(f,"context").um <= 250;
    case "tile": return closest(f,"tile").um <= 250;
    case "same": return closest(f,"context").um === 0;
    case "pass": return f.strict;
    case "fail": return !f.strict;
    case "missing": return f.context.missing > 0;
    default: return true;
  }
}
function order(a,b) {
  const key = $("sort").value;
  const by = key === "joint" ? b.joint - a.joint :
    key === "lower" ? limiting(b).depth_lower - limiting(a).depth_lower :
    key === "address" ? 0 : closest(a,key).um - closest(b,key).um;
  return by || addressSort(a,b);
}

// Absolute XYZ vectors determine the projection. Fit both points without stretching either axis.
function projection(pair, plane, plot, delta, controls) {
  const diff = pair.other_xyz.map((n,i) => (n - pair.candidate_xyz[i]) * pitch);
  const axes = [...plane].map(k => "XYZ".indexOf(k));
  const [u,v] = axes.map(k => diff[k]);
  const distance = pair.nearest ?? pair.um;
  const scale = Math.min(270 / Math.max(Math.abs(u), .001), 104 / Math.max(Math.abs(v), .001));
  const points = [[220 - u * scale / 2, 94 + v * scale / 2], [220 + u * scale / 2, 94 - v * scale / 2]];
  const [[x,y],[x2,y2]] = points;
  const power = 10 ** Math.floor(Math.log10(90 / scale));
  const bar = Number(([1,2,2.5,5].filter(i => i * power * scale <= 90).pop() * power).toPrecision(3));
  const grid = bar * scale / 2;
  let lines = "";
  for (let X = 220 % grid; X <= 450; X += grid) lines += `M${X} 0v185`;
  for (let Y = 94 % grid; Y <= 185; Y += grid) lines += `M0 ${Y}h450`;
  $(plot).innerHTML = `
    <path d="${lines}" stroke="#23434a" stroke-width=".8"/>
    <g stroke="#8ea7a7" fill="none"><path d="M23 53V24l-3 5m3-5 3 5M23 53H52l-5-3m5 3-5 3"/>
    <path d="M22 156v6h${bar*scale}v-6" stroke="#b9d9d6" stroke-width="1.8"/></g>
    <g fill="#c4d7d6" font-family="monospace" font-size="13"><text x="19" y="18">${plane[1]}</text>
      <text x="58" y="57">${plane[0]}</text><text x="22" y="179">${bar} µm</text>
      <text x="433" y="171" text-anchor="end">${plane} distance ${um(Math.hypot(u,v))} µm</text></g>
    <path d="M${x} ${y}H${x2}V${y2}" stroke="#679098" stroke-width="1.5" stroke-dasharray="4,5" fill="none"/>
    <path d="M${x} ${y}L${x2} ${y2}" stroke="#d6f2eb" stroke-width="2.2"/>
    <circle cx="${x}" cy="${y}" r="18" fill="#6be1cc" fill-opacity=".12"/>
    <circle cx="${x}" cy="${y}" r="11" fill="#6be1cc"/>
    <rect x="${x2-11}" y="${y2-11}" width="22" height="22" rx="4" fill="#f6bd6b"/>
    <g fill="#102d35" text-anchor="middle" font-family="monospace" font-size="14" font-weight="700">
      <text x="${x}" y="${y+5}">A</text><text x="${x2}" y="${y2+5}">B</text></g>`;
  if (Math.hypot(u,v) === 0) {
    $(plot).innerHTML = `
      <circle cx="225" cy="65" r="17" fill="#6be1cc"/>
      <rect x="218" y="58" width="14" height="14" rx="3" fill="#f6bd6b"/>
      <text x="225" y="124" text-anchor="middle" font-size="17" fill="#dbf9f2">${distance === 0 ? "A and B share the same XYZ" : "A and B coincide in this projection"}</text>`;
  }
  $(plot).setAttribute("aria-label", `Scan ${plane} projection ${um(Math.hypot(u,v))} micrometers. Three-dimensional distance ${um(distance)} micrometers.`);
  $(delta).innerHTML = diff.map((d,i) => `<span>Δ${"XYZ"[i]} ${d>=0?"+":"−"}${um(Math.abs(d))}</span>`).join("") + "<span>µm · B − A</span>";
  for (const b of $(controls).children) b.setAttribute("aria-pressed", b.textContent === plane);
}

function project() {
  projection(currentPair(), plane, "plot", "delta", "planes");
}
function showControls() {
  if (!active) return;
  const pair = closest(active,$("controlkind").value);
  put("controlname", `A ${active.case} → B ${pair.source} · ${um(pair.um)} µm in 3D`);
  projection(pair, controlPlane, "controlplot", "controldelta", "controlplanes");
}

function witness() {
  const p = currentPair();
  put("distance", um(p.nearest));
  $("pairlink").href = "#pair-" + p.case + "-" + p.source;
  put("pointA", `${p.case} · r${p.candidate[0]} c${p.candidate[1]}`);
  put("pointB", `${p.source} · r${p.old[0]} c${p.old[1]}`);
  const k = p.thresholds["100"].n ? 100 : 250;
  const t = p.thresholds[k];
  put("nearby", `${fmt(t.n)} ${p.case} positions in ${t.fields} field${t.fields !== 1 ? "s":""} within ${k} µm of checked ${p.source} supervision.`);
  $("positions").innerHTML =
    `<p class="num">A (${xy(p.candidate_xyz)})<br>B (${xy(p.other_xyz)})</p>
     <p class="help">Scan XYZ in voxels. Shifting either address by −1, 0 or +1 pooled pixel on each axis gives ${um(p.phase_low)}–${um(p.phase_high)} µm over 81 combinations. This tests sampling phase only.</p>`;
  project();
}

function describe(f) {
  const t = closest(f,"tile"), h = closest(f,"context");
  return `r${f.origin[0]} c${f.origin[1]} · Tile ${um(t.um)} / halo ${um(h.um)} µm · ${fmt(f.joint)} sites`;
}
function tileColor(f) {
  if ($("metric").value === "strict") return f.context.missing ? "hole" : f.strict ? "cold" : "warm";
  const d = closest(f, $("metric").value).um;
  return d <= 25 ? "closest" : d <= 50 ? "near" : d <= 100 ? "hot" : d <= 250 ? "warm" : d <= 1250 ? "cool" : "cold";
}
function redrawMap() {
  const caseName = active.case;
  const full = fields.filter(f => f.case === caseName);
  const shown = visible.filter(f => f.case === caseName);
  const rowSet = [...new Set(full.map(f => f.origin[0]))].sort((a,b) => a-b);
  const c0 = Math.min(...full.map(f => f.origin[1]));
  const c1 = Math.max(...full.map(f => f.origin[1]));
  const n = (c1-c0)/128 + 1;
  const map = $("map");
  const fits = $("mapbox").clientWidth - 60;
  compactGap = innerWidth <= 460 ? 2 : 3;
  const size = zoom ? 50 : Math.max(10,Math.min(42, Math.floor((fits - (n+1) * compactGap) / n)));
  map.style.setProperty("--cell", size + "px");
  map.style.gridTemplateColumns = `36px repeat(${n}, var(--cell))`;
  put("maptitle", `${caseName} map`);
  put("mapnote", `${shown.length} of ${full.length} fields here · ${fmt(sum(shown))} supported positions`);
  $("maps").innerHTML = candidates.map(q => `<button data-wrap="${q}" aria-pressed="${caseName === q}">${q}</button>`).join("");
  const headerCols = size >= 24 ? [0,Math.floor((n-1)/2), n-1] : [0,n-1];
  const html = headerCols.map((i,j) => {
    let start = i + 2, span = 2;
    if (j === headerCols.length-1) start -= 1;
    if (size < 18) { span = 3; if (j) start--; }
    const align = !j ? "start" : j === headerCols.length-1 ? "end" : "center";
    return `<span class="axis" style="grid-row:1;grid-column:${start}/span ${span};justify-self:${align}">${c0 + i*128}</span>`;
  });
  let last = null, row = 1;
  for (const r of rowSet) {
    if (last !== null && r > last+128) {
      html.push(`<span class="gap" style="grid-row:${++row};grid-column:2/-1">Rows ${last+128}–${r-1} omitted</span>`);
    }
    html.push(`<span class="axis first" style="grid-row:${++row};grid-column:1">${r}</span>`);
    for (const f of full.filter(g => g.origin[0] === r)) {
      const col = 2 + (f.origin[1] - c0) / 128;
      const on = shown.includes(f);
      const focus = f === active;
      const text = on ? describe(f) + (f.strict ? " · Meets screen" : " · Outside screen") : "Filtered field";
      const mark = focus ? "●" : on && $("metric").value === "strict" && f.strict ? "✓" : "";
      html.push(`<button class="cell ${on?tileColor(f):"off"} ${focus?"selected":""}" style="grid-column:${col};grid-row:${row}"
          data-id="${fieldId(f)}" title="${text}" aria-label="${caseName} ${text}" aria-pressed="${focus}" tabindex="${focus?0:-1}" ${on?"":"disabled"}>${mark}</button>`);
    }
    last = r;
  }
  map.innerHTML = html.join("");
  const key = $("metric").value === "strict" ?
    [["cold","Meets screen"],["warm","Outside"],["hole","Missing controls"]] :
    [["closest","≤25"],["near",">25–50"],["hot",">50–100"],["warm",">100–250"],["cool",">250–1,250"],["cold",">1,250 µm"]];
  if (shown.length !== full.length) key.push(["off","Filtered"]);
  $("legend").innerHTML = key.map(([c,txt]) => `<span><i class="${c}"></i>${txt}</span>`).join("");
  put("hovertext",describe(active));
  if (zoom) {
    const panel = $("mapbox"), mark = map.querySelector(".selected");
    const x = mark.getBoundingClientRect().left - panel.getBoundingClientRect().left;
    if (x < 0 || x + size > panel.clientWidth) panel.scrollLeft += x - panel.clientWidth/2 + size/2;
  }
}

function pairDetail(kind, result) {
  const area = active[kind];
  return `<p><b>${kind === "tile" ? "Tile" : "Halo"} · ${active.case} → ${result.source} · ${um(result.um)} µm</b><br>
    Candidate control <code>${result.candidate_rc.join(", ")}</code><br>
    XYZ <code>(${xy(result.candidate_xyz)})</code><br>
    Reference control <code>${result.other_rc.join(", ")}</code><br>
    XYZ <code>(${xy(result.other_xyz)})</code></p>
    <p class="help">Surface bound ${um(result.surface_lower)} µm · Depth bound ${um(result.depth_lower)} µm<br>
    ${fmt(area.count)} valid candidate controls · ${fmt(area.missing)} missing</p>`;
}

function drawField() {
  const f = active;
  const t = closest(f,"tile"), h = closest(f,"context"), low = limiting(f);
  put("fieldTitle", label(f));
  put("support", `${fmt(f.joint)} of 16,384 sites supported`);
  $("permalink").href = "#field-" + fieldId(f);
  $("prev").disabled = visible[0] === f;
  $("next").disabled = visible[visible.length-1] === f;
  for (const [name, p] of [["tile", t],["context",h]]) {
    $(name).innerHTML = `${um(p.um)} <span>µm</span>`;
    put(name+"note", `${p.source} · ${p.source === f.case ? "same wrap" : "other wrap"} · ${name==="tile" ? "0 px" : "+127 px"} each side`);
  }
  const miss = f.context.missing;
  const minText = `Smallest halo depth bound ${um(low.depth_lower)} µm across all six.`;
  const tie = sources.filter(q => dist(f,"context",q).depth_lower === low.depth_lower);
  $("decision").className = "decision" + (f.strict ? " pass" : "");
  $("decision").innerHTML = `<b>${f.strict ? "Meets" : "Outside"} the exploratory 250 µm screen</b>${minText}
    ${tie.length > 1 ? `${tie.length} references share this minimum.` : `Limiting reference ${low.source}.`}
    ${miss ? `${fmt(miss)} missing candidate halo controls.` : "Candidate halo complete."}`;
  showControls();
  $("paircoords").innerHTML = `<p class="help">Grid row and column, followed by scan XYZ in 2.399 µm voxels. These indices are distinct from pooled addresses.</p>` +
    pairDetail("tile", t) + pairDetail("context", h);
  $("references").tBodies[0].innerHTML = sources.map(q => {
    const hc = dist(f,"context",q), tc = dist(f,"tile",q);
    return `<tr class="${q === h.source ? "active" : ""}"><td><button data-source="${q}" aria-label="Compare to ${q}">${q}</button></td>
     <td>${um(tc.um)}</td><td>${um(hc.um)}</td><td>${um(hc.surface_lower)}</td><td>${um(hc.depth_lower)}</td></tr>`;
  }).join("");
  $("jumpWrap").value=f.case;
  $("yr").value=f.origin[0];
  $("xc").value=f.origin[1];
}

function drawList() {
  $("results").tBodies[0].innerHTML = visible.map(f => {
    const t = closest(f, "tile"), h = closest(f, "context");
    return `<tr class="${f === active ? "active" : ""}"><td><button data-id="${fieldId(f)}"><span class="labelwrap">${f.case} · </span>${f.origin.join(" · ")}</button></td>
     <td>${fmt(f.joint)}</td><td>${um(h.um)}</td><td>${h.source}</td><td>${um(t.um)}</td>
     <td>${um(limiting(f).depth_lower)}</td><td>${f.strict ? "Meets" : f.context.missing ? "Holes" : "Outside"}</td></tr>`;
  }).join("");
  put("tableTitle",`Field list · ${visible.length}`);
}

function render(preferred = active) {
  visible = fields.filter(eligible).sort(order);
  active = visible.includes(preferred) ? preferred : visible.find(f => f.case === preferred?.case) || visible[0] || null;
  put("stats", `${visible.length} of ${fields.length} fields · ${fmt(sum(visible))} supported positions · ${visible.filter(f=>f.strict).length} meet the screen`);
  for (const id of ["workspace","list"]) $(id).hidden = !active;
  $("empty").hidden = Boolean(active);
  $("csv").disabled = $("toTable").disabled = !active;
  put("jumpmsg","");
  $("jumpmsg").classList.remove("error");
  if (active) {
    redrawMap();
    drawField();
    drawList();
  }
}

function clearFilters() {
  for (const id of ["region","source","filter","sort","metric"]) $(id).selectedIndex = 0;
}

function locate(p) {
  clearFilters();
  render(lookup.get(idForPoint(p.case,p.candidate)));
  $("yr").value=p.candidate[0];
  $("xc").value=p.candidate[1];
  put("jumpmsg",`Pair A lies in the selected field at local row ${p.candidate[0]%128}, column ${p.candidate[1]%128}.`);
}

function selected(f, focus = false) {
  if (!f || !visible.includes(f)) return;
  render(f);
  if (focus) $("map").querySelector(".selected").focus({preventScroll:true});
}

function goHash() {
  if (location.hash.startsWith("#pair-")) {
    const id = pairs.findIndex(p => "#pair-" + p.case + "-" + p.source === location.hash);
    if (id < 0) return false;
    $("witness").value = String(id);
    witness();
    locate(currentPair());
    window.scrollTo(0,0);
    return true;
  }
  if (!location.hash.startsWith("#field-")) return false;
  const f = lookup.get(location.hash.slice(7));
  if (!f) return false;
  if (!visible.includes(f)) clearFilters();
  render(f);
  $("detail").scrollIntoView({block:"start"});
  return true;
}

function move(e) {
  const directions = {ArrowLeft:[0,-1], ArrowRight:[0,1], ArrowUp:[-1,0], ArrowDown:[1,0]};
  if (!(e.key in directions)) return;
  e.preventDefault();
  const [dr,dc] = directions[e.key];
  const [y,x] = active.origin;
  const ranked = visible.filter(f => f.case===active.case).map(f => {
    const dy=f.origin[0]-y, dx=f.origin[1]-x;
    return {f,along:dy*dr+dx*dc, across:Math.abs(dy*dc+dx*dr)};
  }).filter(z => z.along>0).sort((a,b) => a.across-b.across || a.along-b.along);
  if (ranked.length) {
    selected(ranked[0].f, true);
    $("map").querySelector(".selected").scrollIntoView({block:"nearest"});
  }
}

function csv(name, data) {
  const head = Object.keys(data[0]);
  const quote = val => '"' + String(val).replaceAll('"','""') + '"';
  const rows = [head,...data.map(d => head.map(k => d[k]))];
  const raw = rows.map(row => row.map(quote).join(",")).join("\r\n") + "\r\n";
  const url = URL.createObjectURL(new Blob([raw], {type:"text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
function ends(obj, key, p) {
  for (const side of ["candidate","other"]) {
    for (const [i,axis] of [..."xyz"].entries()) obj[`${key}${side}_${axis}_voxel`] = p[side+"_xyz"][i];
  }
}
function fieldCSV() {
  if (!visible.length) return;
  csv("PHerc1667-fields.csv", visible.map(f => {
    const obj = {scan:"20251217075048", voxel_um:pitch, wrap:f.case, field_row:f.origin[0], field_col:f.origin[1],
      joint_support:f.joint, reference_filter:$("source").value, screen_all_six:f.strict,
      all_halo_lower_um:limiting(f).depth_lower};
    for (const [name,key] of [["tile","tile"],["context","halo"]]) {
      const p=closest(f,name), a=f[name];
      Object.assign(obj, {
        [key+"_reference"]:p.source, [key+"_controls_um"]:p.um,
        [key+"_surface_lower_um"]:p.surface_lower, [key+"_depth_lower_um"]:p.depth_lower,
        [key+"_candidate_valid"]:a.count, [key+"_candidate_missing"]:a.missing,
        [key+"_candidate_grid_row"]:p.candidate_rc[0], [key+"_candidate_grid_col"]:p.candidate_rc[1],
        [key+"_other_grid_row"]:p.other_rc[0], [key+"_other_grid_col"]:p.other_rc[1]
      });
      ends(obj,key+"_",p);
    }
    return obj;
  }));
}
function pairCSV() {
  csv("PHerc1667-pairs.csv", pairs.map(p => {
    const obj = {scan:"20251217075048", voxel_um:pitch, wrap:p.case, candidate_row:p.candidate[0], candidate_col:p.candidate[1],
      reference:p.source, reference_row:p.old[0], reference_col:p.old[1], distance_um:p.nearest,
      phase_min_um:p.phase_low, phase_max_um:p.phase_high};
    ends(obj,"",p);
    for (const threshold of [25,50,100,250]) {
      obj[`within_${threshold}um_positions`] = p.thresholds[threshold].n;
      obj[`within_${threshold}um_fields`] = p.thresholds[threshold].fields;
    }
    return obj;
  }));
}

for (const [i,p] of pairs.entries()) $("witness").add(new Option(`${p.case} → ${p.source} · ${um(p.nearest)} µm`, String(i)));
for (const q of sources) $("source").add(new Option(`${q} only`,q));
$("planes").onclick = e => { if (e.target.tagName === "BUTTON") {plane = e.target.textContent; project();} };
$("controlplanes").onclick = e => { if (e.target.tagName === "BUTTON") {controlPlane=e.target.textContent; showControls();} };
$("controlkind").onchange = showControls;
$("witness").onchange = () => {witness(); locate(currentPair());};
$("locate").onclick = () => locate(currentPair());
$("jump").onsubmit = e => {
  e.preventDefault();
  const wrap = $("jumpWrap").value, y=Number($("yr").value), x=Number($("xc").value);
  const f = lookup.get(idForPoint(wrap,[y,x]));
  if (!f) {
    $("jumpmsg").classList.add("error");
    put("jumpmsg","No audited field contains this address.");
    return;
  }
  clearFilters();
  render(f);
  $("yr").value=y;
  $("xc").value=x;
  put("jumpmsg",`Local row ${y%128}, column ${x%128}. Filters reset. Individual pixel support is unknown from a field count.`);
};
for (const id of ["region","source","filter","metric","sort"]) $(id).onchange = () => render();
$("reset").onclick = () => locate(currentPair());
$("maps").onclick = e => {
  if (!e.target.dataset.wrap) return;
  $("region").value=e.target.dataset.wrap;
  render();
};
$("zoom").onclick=() => {
  zoom = !zoom;
  $("zoom").setAttribute("aria-pressed",zoom);
  put("zoom", zoom ? "Fit map" : "Enlarge map");
  redrawMap();
};
$("map").onkeydown=move;
$("map").onclick=e => selected(lookup.get(e.target.dataset.id), true);
$("map").onmouseover = e => {
  const f=lookup.get(e.target.dataset.id);
  if (f && !e.target.disabled) put("hovertext",describe(f));
};
$("map").onmouseleave=() => {if (active) put("hovertext",describe(active));};
$("references").onclick=e => {
  const q=e.target.dataset.source;
  if (!q) return;
  $("source").value=q;
  if (!eligible(active)) $("filter").value="all";
  render();
};
$("results").onclick=e => {
  const f = lookup.get(e.target.dataset.id);
  if (!f) return;
  selected(f);
  $("detail").scrollIntoView({block:"start"});
};
$("toTable").onclick=() => $("list").scrollIntoView({block:"start"});
$("prev").onclick=() => selected(visible[visible.indexOf(active)-1]);
$("next").onclick=() => selected(visible[visible.indexOf(active)+1]);
$("csv").onclick=fieldCSV;
$("paircsv").onclick=pairCSV;
window.addEventListener("resize",() => {if (active) redrawMap();});
window.addEventListener("hashchange",goHash);
witness();
if (!goHash()) locate(currentPair());
document.body.dataset.ready="yes";
})();
