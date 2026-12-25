// The ZIP contains the guarded arrays. Display resampling affects only the supplied view.
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const {fields, credits} = JSON.parse(el("data").textContent);
  el("data").remove();
  const {zip, tiff, surfaceGrid, utf8} = globalThis.RayExport;
  const n = 256 * 256, count = n * 21, clip = a => Math.min(255, Math.max(0,a));
  const signed = (x, decimals) => (x > 0 ? "+" : "") + x.toFixed(decimals);
  let row, col, field, image;
  for (const [id, item] of Object.entries(fields)) {
    const suffix = item.side === 256 ? " · control" : item.geometry.native.reversed ? " · fold" : "";
    el("site").add(new Option(id + suffix, id));
  }
  function load() {
    field = fields[el("site").value];
    const bin = atob(field.payload), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; ++i) bytes[i] = bin.charCodeAt(i);
    let index = 0;
    function read(length) {
      const result = bytes.subarray(index,index+length);
      index += length;
      return result;
    }
    function words(type, length) {
      const view = read(length*4);
      if (new Uint8Array(new Uint32Array([1]).buffer)[0] === 0) {
        for (let j=0; j<view.length; j+=4) view.subarray(j,j+4).reverse();
      }
      return new type(view.slice().buffer);
    }
    const edits = words(Uint32Array,field.diff), values = read(field.diff);
    const original = read(21*field.side**2), stack = read(count);
    const xyz = words(Float32Array,3*n), normal = words(Float32Array,3*n);
    const valid = read(n), quad = read(255**2), nativeValid = read(n);
    if (index !== bytes.length) throw new Error("Unexpected field length");
    const native = stack.slice();
    edits.forEach((pos,i) => {native[pos] = values[i];});
    image = {original, stack, xyz, normal, valid, quad, native, nativeValid};
    const g = field.geometry;
    el("fit").textContent = "Canvas origin " + field.meta.origin_rc.join(", ") +
      (field.side === 64 ? " · 4× per axis" : " · same density control");
    el("reversed").textContent = g.native.reversed;
    el("after").textContent = g.guard.reversed;
    el("moved").textContent = g.guard.changed.toLocaleString("en-US");
    el("restored").textContent = g.guard.restored;
    el("evidence").textContent = "At the original layer centers, an independent CT replay gives r = " +
      field.check.r.toFixed(5) + ", mean absolute error " + field.check.mae.toFixed(2) +
      " gray levels. A four-pixel tangent leaves " + g.physical.reversed +
      " reversals and moves " + g.physical.changed.toLocaleString("en-US") + " rays here.";
    el("find").textContent = g.guard.restored ? "Inspect a restored ray" : "Jump to a restored ray";
    el("status").textContent = "";
    reset();
  }
  function reset() {
    row = col = 128;
    el("depth").value = 0;
    el("native").checked = el("raw").checked = false;
    el("linear").checked = el("cursor").checked = true;
    paint();
  }
  function reference(k,y,x) {
    if (el("native").checked) return image.native[k*n+y*256+x];
    if (field.side === 256) return image.original[k*n+y*256+x];
    const a = image.original, base = k*4096;
    if (!el("linear").checked) return a[base + (y>>2)*64 + (x>>2)];
    const u = Math.min(63,Math.max(0,(x+.5)/4-.5)), v = Math.min(63,Math.max(0,(y+.5)/4-.5));
    const i = Math.floor(u), j = Math.floor(v), dx = u-i, dy = v-j;
    const mix = b => a[base+b*64+i]*(1-dx) + a[base+b*64+Math.min(i+1,63)]*dx;
    return Math.round(mix(j)*(1-dy)+mix(Math.min(j+1,63))*dy);
  }
  function draw(id, left, strip, level, max) {
    const canvas = el(id), ctx = canvas.getContext("2d");
    const pixels = ctx.createImageData(256, canvas.height);
    const native = el("native").checked;
    const cross = el("cursor").checked;
    let p = 0;
    for (let j=0; j<canvas.height; ++j) {
      const k = strip ? j : level, y = strip ? row : j;
      for (let x=0; x<256; ++x) {
        const pos = y*256+x, value = left ? reference(k,y,x) : image.stack[k*n+pos];
        const missing = left ? native && !image.nativeValid[pos] : !image.valid[pos];
        const color = clip(Math.round(255*value/max));
        const a = Math.abs(x-col), b = Math.abs(j-(strip?level:row));
        const mark = cross && (strip ? (a === 0 || (b===0 && (x<6 || x>249))) :
          ((a===0 && b>=4 && b<21) || (b===0 && a>=4 && a<21)));
        pixels.data[p++] = mark ? 105 : missing ? 255 : color;
        pixels.data[p++] = mark ? 255 : missing ? 177 : color;
        pixels.data[p++] = mark ? 203 : missing ? 70 : color;
        pixels.data[p++] = 255;
      }
    }
    ctx.putImageData(pixels,0,0);
  }
  function paint() {
    const native = el("native").checked, dense = field.side === 256;
    const d = Number(el("depth").value), k = d+10, max = el("raw").checked ? 255 : 220;
    el("minus").disabled = d === -10;
    el("plus").disabled = d === 10;
    el("offset").textContent = signed(d,0) + "  /  " + signed(d*2.399,3) + " µm";
    el("window").textContent = "Shared gray window 0–" + max;
    el("linear").disabled = native || dense;
    el("before").textContent = native ? "Native rays" : "Supplied layers";
    el("ref").textContent = native ? "256 × 256 · direct" : dense ? "256 × 256 · control" :
      "64 × 64 · " + (el("linear").checked ? "bilinear" : "nearest");
    draw("left",true,false,k,max);
    draw("right",false,false,k,max);
    draw("leftStrip",true,true,k,max);
    draw("rightStrip",false,true,k,max);
    const pos = row*256+col, ok = image.valid[pos];
    const v = native && !image.nativeValid[pos] ? "excluded" : reference(k,row,col);
    const w = ok ? image.stack[k*n+pos] : "excluded";
    const xyz = ok ? [0,1,2].map(i => image.xyz[i*n+pos].toFixed(2)).join(", ") : "excluded";
    el("inspect").textContent = "Row " + row + "  Col " + col + "  ·  Left " + v + "  Right " + w + "\nXYZ  " + xyz;
    el("note").textContent = !ok ? "The guard excludes this ray." :
      !image.nativeValid[pos] ? "The native mask excludes this ray. The corrected ray passes." : "";
    el("note").hidden = !el("note").textContent;
  }
  function save() {
    const {stack,xyz,normal,valid,quad} = image, shape = [256,256], m = field.meta;
    const files = [
      ["stack.tif",tiff(stack,shape,"ZYX")],
      ["surface.tif",tiff(stack.subarray(10*n,11*n),shape)],
      ["xyz.tif",tiff(xyz,shape,"CYX")], ["normal.tif",tiff(normal,shape,"CYX")],
      ["valid.tif",tiff(valid,shape)], ["quad_ok.tif",tiff(quad,[255,255])],
      ["DATA.md",utf8(credits)]
    ];
    const uid = m.segment + "-on-" + m.volume + "-r" + m.origin_rc[0] + "-c" + m.origin_rc[1] + "-guard-d10";
    const dense_grid = surfaceGrid(files,xyz.slice(),256,256,uid);
    if (!dense_grid) throw new Error("No complete grid quad");
    files.push(["map.json",utf8(JSON.stringify({...m,dense_grid},null,2)+"\n")]);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([zip(files)],{type:"application/zip"}));
    link.download = "ray-" + m.segment + ".zip";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href),60000);
    el("status").textContent = "Prepared " + link.download + " with the complete guarded field.";
  }
  for (const id of ["left","right","leftStrip","rightStrip"]) {
    const canvas = el(id);
    const point = e => {
      const rect = canvas.getBoundingClientRect();
      col = clip(Math.floor((e.clientX-rect.left)*256/rect.width));
      const y = (e.clientY-rect.top)/rect.height;
      if (id.endsWith("Strip")) el("depth").value = Math.max(-10,Math.min(10,Math.floor(y*21)-10));
      else row = clip(Math.floor(y*256));
      el("cursor").checked = true;
      paint();
    };
    canvas.onpointerdown = e => {canvas.setPointerCapture(e.pointerId); point(e);};
    canvas.onpointermove = e => {if (canvas.hasPointerCapture(e.pointerId)) point(e);};
    canvas.onkeydown = e => {
      const delta = {ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowDown:[1,0],ArrowUp:[-1,0]}[e.key];
      if (!delta) return;
      e.preventDefault();
      row = clip(row+delta[0]); col = clip(col+delta[1]);
      el("cursor").checked = true;
      paint();
    };
  }
  el("find").onclick = () => {
    if (!field.geometry.guard.restored) {
      el("site").value = "20260226110425";
      load();
    }
    const hits = [];
    image.valid.forEach((ok,i) => {if(ok && !image.nativeValid[i]) hits.push(i);});
    const i = hits[Math.floor(hits.length/2)];
    row = i>>8;
    col = i%256;
    el("cursor").checked = el("native").checked = true;
    el("depth").value = 10;
    paint();
  };
  el("depth").oninput = paint;
  for (const id of ["raw","native","linear","cursor"]) el(id).onchange = paint;
  el("minus").onclick = () => {el("depth").stepDown(); paint();};
  el("plus").onclick = () => {el("depth").stepUp(); paint();};
  el("site").onchange = load;
  el("zero").onclick = reset;
  el("download").onclick = save;
  load();
})();
