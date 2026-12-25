// Offline crop export. Arrays are planar and row-major throughout.
// TIFF 6.0, little endian, one uncompressed monochrome strip per physical page.
// ZIP 2.0, stored members, fixed order and timestamp. No browser APIs required.
(() => {
  "use strict";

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

  // Copy whole sample words, preserving float32 NaN payloads and signed zero.
  function slice(a, shape, box) {
    const planes = dims(a, shape), [H, W] = shape;
    check(Array.isArray(box) && box.length === 4, "Expected [row,column,height,width]");
    const [r, c, h, w] = box;
    check([r, c, h, w].every(Number.isSafeInteger) && r >= 0 && c >= 0 &&
          h > 0 && w > 0 && r + h <= H && c + w <= W, "Crop outside field");
    const float = isArray(a, "Float32");
    const src = float ? words(a) : a;
    const dst = float ? new Uint32Array(planes * h * w) : new Uint8Array(planes * h * w);
    for (let p = 0; p < planes; p++) {
      for (let y = 0; y < h; y++) {
        const i = ((p * H) + r + y) * W + c;
        dst.set(src.subarray(i, i + w), (p * h + y) * w);
      }
    }
    return float ? new Float32Array(dst.buffer) : dst;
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

  // Raw xyz.tif was already written. Only Villa's grid uses the -1 hole sentinel.
  function surfaceGrid(files, xyz, h, w, uuid) {
    if (h < 2 || w < 2) return null;
    const n = h * w, valid = new Uint8Array(n);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    let complete = false;
    for (let i = 0; i < n; i++) {
      if (!(xyz[i] >= 0 && xyz[n + i] >= 0 && xyz[2 * n + i] >= 0)) {
        xyz[i] = xyz[n + i] = xyz[2 * n + i] = -1;
        continue;
      }
      valid[i] = 1;
      if (i > w && i % w && valid[i - 1] && valid[i - w] && valid[i - w - 1]) complete = true;
      for (let k = 0; k < 3; k++) {
        const v = xyz[k * n + i];
        lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v);
      }
    }
    if (!complete) return null;
    const folder = uuid + ".tifxyz";
    for (let p = 0; p < 3; p++) {
      const channel = xyz.subarray(n * p, n * (p + 1));
      files.push([folder + "/" + "xyz"[p] + ".tif", tiff(channel, [h, w])]);
    }
    const meta = {format: "tifxyz", type: "seg", scale: [1, 1], uuid, bbox: [lo, hi]};
    files.push([folder + "/meta.json", utf8(JSON.stringify(meta, null, 2) + "\n")]);
    return folder;
  }

  function bundle(field, box, extra) {
    const {origin, shape, id, sample, volume} = field;
    const {credit, source, offsets} = extra;
    check([id, field.case, sample, volume, credit, source].every(s =>
      typeof s === "string" && s.trim()), "Missing source or field metadata");
    check([sample, field.case, volume].every(s => /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$/.test(s)),
          "Unsafe grid identifier");
    check(extra.method === undefined || typeof extra.method === "string", "Invalid method");
    check(Array.isArray(offsets) && offsets.length === 21 &&
          Array.from(offsets).every(Number.isFinite), "Expected 21 CT offsets in voxels");
    check(Array.isArray(origin) && origin.length === 2 &&
          Array.from(origin).every(v => Number.isSafeInteger(v) && v >= 0), "Invalid UV origin");
    const crop = (name, type, n = 1) => {
      const a = field[name];
      check(isArray(a, type) && dims(a, shape) === n, "Invalid " + name + " array");
      return slice(a, shape, box);
    };
    const stack = crop("stack", "Uint8", 21), xyz = crop("xyz", "Float32", 3);
    const score = crop("blended", "Float32"), isolated = crop("isolated", "Float32");
    const spread = crop("spread", "Float32"), support = crop("support", "Uint8");
    const coverage = crop("count", "Uint8"), [r, c, h, w] = box, n = h * w;
    const ink = new Uint8Array(n), rc = [origin[0] + r, origin[1] + c];
    check([rc[0] + h, rc[1] + w].every(Number.isSafeInteger), "UV coordinate overflow");
    let valid = 0, common = 0;
    for (let i = 0; i < n; i++) {
      const ok = support[i] === 1, x = score[i], s = spread[i], y = isolated[i];
      check(support[i] <= 1 && ok === (coverage[i] > 0), "Inconsistent coverage");
      check(ok ? x >= 0 && x <= 1 && s >= 0 && s <= 0.5 :
            Number.isNaN(x) && Number.isNaN(s), "Inconsistent blend or spread");
      check(Number.isNaN(y) || (y >= 0 && y <= 1), "Invalid isolated score");
      for (let p = 0; p < 3; p++) {
        const q = xyz[p * n + i];
        check(Number.isFinite(q) || Number.isNaN(q), "Infinite XYZ coordinate");
      }
      if (ok) {
        valid++;
        if (Number.isFinite(y)) common++;
        ink[i] = Math.floor(Math.fround(x * 255));
        support[i] = 255;
      }
    }
    const files = [], arrays = {};
    function add(name, data, axes = "YX") {
      files.push([name + ".tif", tiff(data, [h, w], axes)]);
      arrays[name] = {
        axes, shape: axes === "YX" ? [h, w] : [data.length / n, h, w],
        dtype: isArray(data, "Float32") ? "float32" : "uint8"
      };
    }
    add("stack", stack, "ZYX"); add("xyz", xyz, "CYX");
    add("surface", stack.subarray(10 * n, 11 * n));
    add("score", score); add("isolated", isolated); add("spread", spread);
    add("ink", ink); add("support", support); add("coverage", coverage);
    const uuid = [sample, field.case, volume, "r" + rc[0], "c" + rc[1], "h" + h, "w" + w].join("-");
    const tifxyz = surfaceGrid(files, xyz, h, w, uuid);
    const meta = {
      tifxyz, method: extra.method ?? "Single pass without test-time augmentation",
      source, field_id: id, case: field.case, sample, volume,
      field_origin_rc: origin, field_shape_rc: shape, box_rchw: box,
      origin_rc: rc, shape_rc: [h, w], ct_plane: 10, ct_offsets_voxels: offsets,
      nominal_pitch_um: {pooled_uv: 9.596, volume: 9.362},
      coordinates: "Zero-based pooled UV. box_rchw gives local row, column, height and width. Add origin_rc to a crop index for the absolute pooled address.",
      supported_pixels: valid, comparison_pixels: common,
      detector: "ScrollPrize ink_9um hybrid seed 42 step 75000",
      window_px: 128, stride_px: 64,
      conventions: [
        "xyz.tif pages X, Y, Z locate the transferred surface in December volume voxels. Missing coordinates use NaN.",
        "A tifxyz directory is included only for a complete 2 × 2 surface cell. It uses unit scale and (-1, -1, -1) for holes.",
        "stack.tif pages 0 to 20 sample signed offsets along the local normal (row tangent crossed with column tangent). surface.tif is page 10, which has a small nonzero offset.",
        "score.tif contains uncalibrated Hann-weighted sigmoid scores. isolated.tif uses stride 128. Missing float predictions use NaN.",
        "support.tif is 255 where the blend is available and 0 elsewhere. coverage.tif counts positive-weight windows. spread.tif gives their weighted population standard deviation.",
        "ink.tif truncates float32(score × 255) to uint8. Zero also fills missing predictions. Use the support mask. Detector responses cannot establish writing."
      ],
      license: "CC BY-NC 4.0", license_url: "https://creativecommons.org/licenses/by-nc/4.0/",
      credits: "Vesuvius Challenge contributors. See DATA.md for sources and changes. Research software by OpenAI Codex agents.",
      arrays
    };
    files.push(["map.json", utf8(JSON.stringify(meta, null, 2) + "\n")], ["DATA.md", utf8(credit)]);
    return zip(files);
  }

  globalThis.PapyrusExport = {bundle, tiff, slice};
})();
