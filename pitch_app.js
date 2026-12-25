(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const {fields, credits} = JSON.parse(el("model").textContent);
  const {zip, tiff, surfaceGrid, utf8} = globalThis.PitchExport;
  const buffer = Uint8Array.from(atob(el("payload").textContent), c => c.charCodeAt(0)).buffer;
  const n = 128 * 128, stack = n * 21, stride = 3 * stack + 24 * n;
  if (new Uint8Array(new Uint32Array([1]).buffer)[0] === 0) {
    const data = new DataView(buffer);
    for (let i = 0; i < fields.length; i++) {
      for (let j = i * stride + 3 * stack; j < (i + 1) * stride; j += 4) {
        data.setUint32(j, data.getUint32(j, true), false);
      }
    }
  }
  let row = 64, col = 64, raw = false, score = false;
  const clamp = (v, m) => Math.min(m - 1, Math.max(0, v));
  const field = () => fields[el("site").selectedIndex];
  const base = () => stride * el("site").selectedIndex;
  const volume = i => new Uint8Array(buffer, base() + i * stack, stack);
  const prediction = i => new Float32Array(buffer, base() + 3 * stack + i * 4 * n, n);
  const xyz = () => new Float32Array(buffer, base() + 3 * stack + 12 * n, 3 * n);
  el("credits").textContent = credits;
  fields.forEach(({meta}, i) => el("site").add(new Option(
    (i + 1) + " · " + meta.origin_rc.join(", "), String(i + 1)
  )));

  function draw(canvas, values, scores) {
    const ctx = canvas.getContext("2d");
    const image = ctx.createImageData(128, canvas.height), pixels = image.data;
    for (let i = 0; i < values.length; i++) {
      const v = Math.round(scores ? 255 * values[i] : raw ? values[i] : (values[i] - 10) * 255 / 180);
      pixels[i*4] = pixels[i*4+1] = pixels[i*4+2] = v;
      pixels[i*4+3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  }

  function pick(e, strip) {
    const box = e.currentTarget.getBoundingClientRect();
    col = clamp(Math.floor((e.clientX - box.left) * 128 / box.width), 128);
    const y = (e.clientY - box.top) / box.height;
    if (strip) el("depth").value = clamp(Math.floor(y * 21), 21);
    else row = clamp(Math.floor(y * 128), 128);
    paint();
  }

  const panels = ["reference", "native", "aligned"].map((key, i) => {
    const node = el("panel").content.firstElementChild.cloneNode(true);
    const [map, strip] = node.querySelectorAll("canvas");
    const title = ["Fine reference", "Native spacing", "Matched spacing"][i];
    node.querySelector("h2").textContent = title;
    node.querySelector("p").textContent = spacing[i];
    map.id = key;
    map.setAttribute("aria-label", title + ". Use arrow keys to inspect a point.");
    strip.setAttribute("aria-label", title + " depth strip");
    map.addEventListener("click", e => pick(e, false));
    strip.addEventListener("click", e => pick(e, true));
    map.addEventListener("keydown", e => {
      if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
      e.preventDefault();
      const d = e.shiftKey ? 8 : 1;
      col = clamp(col + d * ((e.key === "ArrowRight") - (e.key === "ArrowLeft")), 128);
      row = clamp(row + d * ((e.key === "ArrowDown") - (e.key === "ArrowUp")), 128);
      paint();
    });
    el("compare").append(node);
    return {map, strip, metric:node.querySelector(".metric")};
  });

  const fmt = x => x === null ? "undefined" : x.toFixed(3);
  function paint() {
    const z = +el("depth").value, f = field(), m = f.meta, idx = row * 128 + col;
    const style = el("compare").style;
    style.setProperty("--col", (col + 0.5) / 1.28 + "%");
    style.setProperty("--row", (row + 0.5) / 1.28 + "%");
    style.setProperty("--plane", (z + 0.5) * 100 / 21 + "%");
    el("plane").textContent = z;
    el("offset").textContent = (m.depth_um[z] > 0 ? "+" : "") + m.depth_um[z].toFixed(4) + " µm";
    el("score").setAttribute("aria-pressed", String(score));
    el("raw").setAttribute("aria-pressed", String(raw));
    panels.forEach(({map, strip, metric}, i) => {
      const ct = volume(i), s = prediction(i);
      draw(map, score ? s : ct.subarray(z * n, (z + 1) * n), score);
      const lines = new Uint8Array(128 * 21);
      for (let p = 0; p < 21; p++) {
        const j = p * n + row * 128;
        lines.set(ct.subarray(j, j + 128), p * 128);
      }
      draw(strip, lines, false);
      const r = i ? "CT r " + fmt(f.ct[i-1]) + " · Score r " + fmt(f.scores[i-1]) : "Cross-scan reference";
      metric.innerHTML = "<b>" + r + "</b><br>CT " + ct[z*n+idx] + " · Score " + s[idx].toFixed(5);
    });
    const a = xyz();
    el("position").textContent = "Row " + (m.origin_rc[0]+row) + " · Col " + (m.origin_rc[1]+col) +
      " · XYZ " + [0,1,2].map(i => a[i*n+idx].toFixed(3)).join(", ");
    el("history").textContent = "New fine reference · " +
      (f.prior ? f.prior + " CT chunk positions flagged in earlier work" : "No prior CT chunk flags");
    el("hint").textContent = (score ? "Maps show uncalibrated detector scores from 0 to 1. A bright response can be an artifact. The slider changes the strips only. " : "") +
      "The CT display uses a common " + (raw ? "0–255" : "10–190") + " gray window.";
  }

  function save() {
    const m = field().meta, shape = [128,128], ct = volume(2);
    const files = [
      ["stack.tif", tiff(ct, shape, "ZYX")],
      ["surface.tif", tiff(ct.subarray(10*n, 11*n), shape)],
      ["xyz.tif", tiff(xyz(), shape, "CYX")],
      ["score.tif", tiff(prediction(2), shape)],
      ["DATA.md", utf8(credits)]
    ];
    const name = "PHerc0814-" + m.site + "-matched";
    const folder = surfaceGrid(files, xyz().slice(), 128, 128, name);
    if (!folder) throw new Error("Incomplete grid");
    files.push(["map.json", utf8(JSON.stringify({...m, dense_grid:folder}, null, 2) + "\n")]);
    const url = URL.createObjectURL(new Blob([zip(files)], {type:"application/zip"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = name + ".zip";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    el("status").textContent = "Prepared field " + el("site").value + " as a ZIP file.";
  }

  el("site").onchange = () => { el("status").textContent = ""; paint(); };
  el("score").onclick = () => { score = !score; paint(); };
  el("raw").onclick = () => { raw = !raw; paint(); };
  el("depth").oninput = paint;
  el("save").onclick = save;
  el("reset").onclick = () => {
    row = col = 64;
    raw = score = false;
    el("depth").value = 10;
    el("status").textContent = "";
    paint();
  };
  paint();
})();
