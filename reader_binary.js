// Test driver for reader_binary.py. Node 18+, no packages or DOM.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
require("./reader_export.js");
const {bundle, slice, tiff} = globalThis.PapyrusExport;
const file = name => path.join(process.argv[2], name);
const {row, boxes, extra} = JSON.parse(fs.readFileSync(file("input.json"), "utf8"));
const field = {...row};

// Deliberately use views with nonzero byte offsets, like a packed browser buffer.
for (const key of ["stack", "count", "support", "xyz", "blended", "isolated", "spread"]) {
  const raw = fs.readFileSync(file(key + ".raw"));
  const Type = ["stack", "support", "count"].includes(key) ? Uint8Array : Float32Array;
  const bytes = new Uint8Array(raw.length + 48);
  bytes.set(raw, 32);
  field[key] = new Type(bytes.buffer, 32, raw.length / Type.BYTES_PER_ELEMENT);
}
for (const [i, box] of boxes.entries()) {
  const data = bundle(field, box, extra);
  assert(data instanceof Uint8Array);
  assert.deepEqual(data, bundle(field, box, extra), "Non-reproducible ZIP");
  fs.writeFileSync(file(i + ".zip"), data, {flag: "wx"});
}

const tiny = [0, 0, 1, 1];
for (const box of [[0, 0, 1], [0, 0, 0, 1], [-1, 0, 1, 1], [0, 0, NaN, 1],
                   [0, 1, 1, row.shape[1]], [0, 0, 1, Infinity], [0, 0, 1, 0.1]]) {
  assert.throws(() => bundle(field, box, extra));
}
for (const bad of [{stack: new Uint8Array(2)}, {xyz: new Float64Array(10)},
                   {origin: [-1, 0]}, {origin: [1.3, 0]}, {sample: "../unsafe"},
                   {case: "foo\\evil"}, {volume: "a/b"}, {id: ""}, {case: "a:b"}]) {
  assert.throws(() => bundle({...field, ...bad}, tiny, extra));
}
for (const bad of [{method: {}}, {offsets: Array(21)}, {credit: ""}, {source: ""},
                   {offsets: [NaN, ...extra.offsets.slice(1)]}]) {
  assert.throws(() => bundle(field, tiny, {...extra, ...bad}));
}
for (const [key, value] of [["support", 2], ["blended", Infinity], ["xyz", Infinity],
                            ["isolated", -1], ["spread", 0.6]]) {
  const a = field[key].slice();
  a[0] = value;
  assert.throws(() => bundle({...field, [key]: a}, tiny, extra));
}

// Also exercise a noncanonical quiet NaN payload and negative zero.
const a = Float32Array.of(-0, 1, 2, 3);
new Uint32Array(a.buffer)[3] = 0x7fc12345;
assert.deepEqual(new Uint32Array(slice(a, [2, 2], [1, 1, 1, 1]).buffer),
                 Uint32Array.of(0x7fc12345));
fs.writeFileSync(file("bits.tif"), tiff(a, [2, 2]), {flag: "wx"});
assert.throws(() => tiff(a, [1, 1]));
assert.throws(() => tiff(a, [2, 2], "XY"));
assert.throws(() => slice(a, [0, 0], tiny));
assert.throws(() => slice(new Float64Array(4), [2, 2], tiny));
