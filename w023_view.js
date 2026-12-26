// SPDX-License-Identifier: MIT
"use strict";

const el = id => document.getElementById(id);
const {keys, top: start, report, palette, cost} = JSON.parse(el("metadata").textContent);
const fields = report.fields, area = 128 * 128;
const names = {mirror: "Mirror", diagonal: "Diagonal", weave: "Weave", full: "Full", single: "Single"};
const measures = {ap: "Average precision", auroc: "AUROC", top_tenth: "Top tenth"};
const count = n => n.toLocaleString("en-US");
const format = n => n == null ? "—" : n.toFixed(5);
const signed = (n, digits = 5) => n == null ? "—" : (n > 0 ? "+" : "") + n.toFixed(digits);
const tone = n => n > 0 ? "plus" : n < 0 ? "minus" : "";
const gap = (a, b) => a == null || b == null ? null : b - a;
const clamp = x => Math.min(127, Math.max(0, x));
const rowCol = f => f.origin.join(", ");
const method = () => el("mode").value;
const delta = f => gap(f.mirror.ap, f[method()].ap);
const choices = [
  ["mirror", "Mirror", "0", "255", ""],
  ["score", "Diagonal", "0", "255", ""],
  ["diff", "Change", "−32", "+32", "diff"],
  ["marks", "Annotations", "", "", ""],
  ["ct", "CT plane 10", "25", "155", "grey"]
];
const locators = new Map();
let index = 27, localRow = 64, localCol = 64, options = [], bytes;

function channel(name) {
  const start = (index * keys.length + keys.indexOf(name)) * area;
  return bytes.subarray(start, start + area);
}

function totals() {
  const m = method(), pool = report[el("pool").value];
  el("totals").innerHTML = Object.entries(measures).map(([key, label]) => {
    const a = pool.mirror[key], b = pool[m][key], d = gap(a, b);
    return '<div class="summary">' + label + '<strong>' + format(a) + " → " + format(b) +
      '</strong><small class="' + tone(d) + '">' + signed(d) + " vs Mirror</small></div>";
  }).join("");
  const rise = fields.filter(f => delta(f) > 0).length;
  const fall = fields.filter(f => delta(f) < 0).length;
  const tie = fields.filter(f => delta(f) === 0).length;
  el("counts").textContent = "Pool · " + count(pool.n) + " positions, " + count(pool.marked) +
    " marked. Across all 52 fields, " + names[m] + " had higher AP in " + rise +
    ", lower AP in " + fall + ", tied in " + tie + ". The other " + (fields.length - rise - fall - tie) + " had one class.";
  el("cost").textContent = "Views per window · Mirror 4 / " + names[m] + " " + (cost[m] / 285);
}

function selectField(i) {
  const f = fields[i];
  index = i;
  el("field").value = String(i);
  el("address").textContent = "Field " + (i + 1) + " · " + rowCol(f);
  el("screen").textContent = f.strict ? "Passed screen" : "Other field";
  el("mark-count").textContent = count(f.marked) + " marked / " + count(f.n) + " graded";
  el("other").textContent = names[method()];
  el("label-score").textContent = names[method()];
  el("score").setAttribute("aria-label", names[method()] + " score");
  el("metrics").innerHTML = Object.entries(measures).map(([key, label]) => {
    const a = f.mirror[key], b = f[method()][key], d = gap(a, b);
    return "<tr><td>" + label + "</td><td>" + format(a) + "</td><td>" + format(b) +
      '</td><td class="' + tone(d) + '">' + signed(d) + "</td></tr>";
  }).join("");
  for (const [j, button] of locators) {
    button.classList.toggle("chosen", i === j);
    button.setAttribute("aria-pressed", String(i === j));
  }
  paint();
  // Start at the closest graded site to the center, breaking ties in row order.
  const mask = channel("mask");
  let best = Infinity;
  for (let p = 0; p < area; p++) {
    if (!mask[p]) continue;
    const x = p % 128, y = p >> 7, d = (x - 64) ** 2 + (y - 64) ** 2;
    if (d < best) {
      best = d;
      localRow = y;
      localCol = x;
    }
  }
  inspect(localRow, localCol);
}

function list(preferred) {
  const filter = el("filter").value;
  const ok = {
    all: () => true, clearance: f => f.strict, remaining: f => !f.strict,
    gain: f => delta(f) > 0, loss: f => delta(f) < 0, one: f => delta(f) == null
  };
  options = fields.map((f, i) => i).filter(i => ok[filter](fields[i]));
  if (options.length === 0) {
    el("filter").value = "all";
    return list(preferred);
  }
  el("field").replaceChildren(...options.map(i => {
    const f = fields[i], d = delta(f);
    return new Option((i + 1) + " · " + rowCol(f) + "  /  " + (d == null ? "one class" : signed(d) + " AP"), i);
  }));
  selectField(options.includes(preferred) ? preferred : options[0]);
}

function jump(i) {
  el("filter").value = "all";
  list(i);
}

function extreme(direction) {
  const mixed = fields.map((f, i) => i).filter(i => delta(fields[i]) != null);
  mixed.sort((a, b) => direction * (delta(fields[a]) - delta(fields[b])));
  jump(mixed[0]);
}

// Render color bytes without overlays in the bitmap. The CSS ring is shared.
function paint() {
  const ma = channel("mask"), raw = channel("ct"), marks = channel("marks");
  const a = channel("mirror"), b = channel(method());
  const diff = [];
  for (let d = -255; d <= 255; d++) {
    const target = d > 0 ? [100, 226, 208] : [255, 171, 136];
    diff[d + 255] = [29, 40, 53].map((v, k) => v + (target[k] - v) * Math.min(1, Math.abs(d) / 32));
  }
  const colors = {
    mirror: i => palette[a[i]], score: i => palette[b[i]],
    marks: i => marks[i] ? [255, 250, 224] : [43, 63, 83],
    ct: i => { const x = (raw[i] - 25) * 255 / 130; return [x, x, x]; },
    diff: i => diff[b[i] - a[i] + 255]
  };
  for (const [id] of choices) {
    const ctx = el(id).getContext("2d");
    const im = ctx.createImageData(128, 128), rgb = im.data;
    for (let i = 0; i < area; ++i) {
      const c = ma[i] ? colors[id](i) : [23, 34, 46];
      rgb[4*i] = c[0];
      rgb[4*i+1] = c[1];
      rgb[4*i+2] = c[2];
      rgb[4*i+3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }
}

function inspect(row, col) {
  localRow = clamp(row);
  localCol = clamp(col);
  const f = fields[index], pos = localRow * 128 + localCol, ok = channel("mask")[pos];
  const a = channel("mirror")[pos], b = channel(method())[pos];
  const values = {
    mirror: a, score: b, diff: signed(b - a, 0),
    marks: channel("marks")[pos] ? "marked" : "unmarked", ct: channel("ct")[pos]
  };
  const line = ["Row " + (f.origin[0] + localRow) + " · Col " + (f.origin[1] + localCol)];
  for (const [id] of choices) {
    el("value-" + id).textContent = ok ? values[id] : "—";
    if (ok) line.push(el("label-" + id).textContent + " " + values[id]);
  }
  if (!ok) line.push("Outside the graded mask");
  el("read").innerHTML = line.map(s => "<span>" + s + "</span>").join("");
  el("plots").style.setProperty("--x", (localCol + 0.5) / 128 * 100 + "%");
  el("plots").style.setProperty("--y", (localRow + 0.5) / 128 * 100 + "%");
}

function setup() {
  for (const [id, label, left, right, cls] of choices) {
    const fig = document.createElement("figure");
    const scale = id === "marks" ? '<span class="bar">Cream = marked</span>' :
      '<span class="bar">' + left + '<i class="' + cls + '"></i>' + right + "</span>";
    fig.innerHTML = '<figcaption><span id="label-' + id + '">' + label + '</span><b id="value-' +
      id + '"></b></figcaption><div class="frame"><canvas id="' + id +
      '" class="map" tabindex="0" width="128" height="128" aria-label="' + label +
      '"></canvas><span class="pin"></span></div>' + scale;
    el("plots").append(fig);
    el(id).onclick = e => {
      const r = e.currentTarget.getBoundingClientRect();
      inspect(Math.floor((e.clientY - r.top) * 128 / r.height), Math.floor((e.clientX - r.left) * 128 / r.width));
    };
    el(id).onkeydown = e => {
      const d = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[e.key];
      if (d) {
        e.preventDefault();
        inspect(localRow + d[0], localCol + d[1]);
      }
    };
  }
  for (let k = 0; k < 63; k++) {
    const i = fields.findIndex(f => f.origin[0] === start[0] + (k / 9 | 0) * 128 &&
      f.origin[1] === start[1] + (k % 9) * 128);
    const cell = document.createElement(i < 0 ? "div" : "button");
    if (i >= 0) {
      cell.className = fields[i].strict ? "screen" : "";
      cell.title = "Field " + (i + 1) + ", " + rowCol(fields[i]) + (fields[i].strict ? ", passed screen" : ", other");
      cell.setAttribute("aria-label", cell.title);
      cell.onclick = () => jump(i);
      locators.set(i, cell);
    }
    el("locator").append(cell);
  }
  el("filter").onchange = () => list(index);
  el("field").onchange = () => selectField(Number(el("field").value));
  el("mode").onchange = () => {
    const before = index, row = localRow, col = localCol;
    totals();
    list(index);
    if (index === before) inspect(row, col);
  };
  el("pool").onchange = totals;
  for (const [id, step] of [["prev", -1], ["next", 1]]) {
    el(id).onclick = () => selectField(options[(options.indexOf(index) + step + options.length) % options.length]);
  }
  el("best").onclick = () => extreme(-1);
  el("worst").onclick = () => extreme(1);
  totals();
  list(index);
  el("notice").hidden = true;
  el("app").hidden = false;
}

async function loadFields() {
  const packed = Uint8Array.from(atob(el("payload").textContent), ch => ch.charCodeAt(0));
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate"));
  bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  if (bytes.length !== fields.length * keys.length * area) throw Error("Unexpected field size");
  setup();
}

loadFields().catch(error => {
  el("notice").textContent = "Could not open the local data. Use a current browser and the complete HTML file. " + error.message;
});
