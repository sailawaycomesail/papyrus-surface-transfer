"""Offline checks for the fixed-depth browser tool. JavaScript checks use optional Node."""

import json
import shutil
import subprocess
import tempfile
import unittest
from base64 import b64decode
from hashlib import sha256
from pathlib import Path

import numpy as np
import tifffile

from bridge_depth import plan, select
from bridge_tool import ALIGNED, HERE, PUBLISHED, REFERENCE, SOURCE, check, from_kit

NODE = shutil.which("node")
SCRIPT = HERE / "bridge_tool.js"

# Exercise the exact reader, writer and matcher embedded in the standalone page.
RUNNER = r"""
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const tool = require(process.argv[1]), base = process.argv[2];
const read = k => Uint8Array.from(fs.readFileSync(path.join(base, k+'.tif'))).buffer;
const plan = JSON.parse(fs.readFileSync(path.join(base, 'plan.json')));
const results = {};
for (const key of ['source','reversed','blank','ambiguous']) {
  const src = tool.readTiff(read(key),82), ref = tool.readTiff(read('ref'),21);
  const mask = tool.support(tool.readTiff(read('valid'),1));
  const result = tool.select(src,ref,plan,mask);
  results[key] = result.decision;
  if (result.aligned) {
    const arr = tool.writeTiff(result.aligned);
    assert.deepEqual(tool.readTiff(arr,21),result.aligned);
    fs.writeFileSync(path.join(base,key+'-result.tif'),new Uint8Array(arr));
  }
}
for (const key of ['wrong-count','too-small','minwhite','uint16','big','tiled','rotated','deflate']) {
  assert.throws(()=>tool.readTiff(read(key),21));
}
assert.throws(()=>tool.support(new Uint8Array(128*128).fill(2)));
assert.throws(()=>tool.readTiff(new ArrayBuffer(8*1024*1024+1),82));
assert.throws(()=>tool.readTiff(read('source').slice(0,100),82));
function damaged(change) {
  const buf = tool.writeTiff(new Uint8Array(128*128*21));
  const view = new DataView(buf);
  const put=(p,x)=>view.setUint32(p,x,true);
  change(put,view);
  assert.throws(()=>tool.readTiff(buf,21));
}
damaged(put=>put(4,0xfffffffc));
damaged(put=>put(10+13*12,8));
damaged(put=>put(10+5*12+4,0xffffffff));
damaged(put=>put(10+5*12+8,8));
damaged((put, view)=>put(10+5*12+8+178,view.getUint32(10+5*12+8,true)));
damaged((put, view)=>view.setUint16(10+12,256,true));
process.stdout.write(JSON.stringify(results));
"""


# Check the numerical kernel with the separate cross-scroll trial's saved candidates.
# The exact half-level symmetric control is constructed in memory. The user-facing
# TIFF reader deliberately accepts unsigned 8-bit stacks only.
TRIAL = r"""
const fs = require('node:fs');
const {choose} = require(process.argv[1]);
const schedule = JSON.parse(fs.readFileSync(process.argv[2])).fields;
const data = fs.readFileSync(0);
const side = 128, plane = side*side, length = 21*plane;
const cube = (field, key) => data.subarray((32*key+field)*length, (32*key+field+1)*length);
const all = new Uint8Array(plane).fill(1);
const valid = all.map((_, i) => Number(i%side < side-16));
const result = schedule.map(({other_reference},i) => {
  const f=cube(i,0), b=cube(i,1), t=cube(i,2);
  const sym = new Float64Array(length), shift = new Uint8Array(length);
  for(let j=0; j<21; j++) {
    for(let k=0; k<plane; k++) {
      const p=j*plane+k;
      sym[p]=(t[p]+t[(20-j)*plane+k])/2;
      if(valid[k]) shift[p]=t[p+16];
    }
  }
  return {
    paired:choose(t,f,b,all),
    other:choose(cube(other_reference,2),f,b,all),
    symmetric:choose(sym,f,b,all),
    shifted:choose(shift,f,b,valid)
  };
});
process.stdout.write(JSON.stringify(result));
"""


class TestMatcher(unittest.TestCase):
    @unittest.skipUnless(NODE, "Optional JavaScript tests require Node.js")
    def test_saved_trial(self):
        folder = PUBLISHED.parent
        expected = json.loads((folder / "trial.json").read_bytes())["fields"]
        with np.load(folder / "pairs.npz", allow_pickle=False) as src:
            data = b"".join(
                src[k].tobytes() for k in ("forward", "reverse", "reference")
            )
        run = subprocess.run(
            [NODE, "-e", TRIAL, SCRIPT, folder / "protocol.json"],
            input=data,
            capture_output=True,
            check=False,
            timeout=60,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        actual = json.loads(run.stdout)
        self.assertEqual(len(actual), 32)
        for i, (record, source) in enumerate(zip(actual, expected, strict=True)):
            self.assertEqual(set(record), set(source["results"]))
            for case, decision in record.items():
                with self.subTest(field=i, case=case):
                    self.assert_decision(decision, source["results"][case])

    def assert_decision(self, result, expected):
        for key in ("reason", "direction", "pairs", "support"):
            self.assertEqual(result[key], expected[key])
        for order, metrics in expected["scores"].items():
            for metric, score in metrics.items():
                other = result["scores"][order][metric]
                if score is None:
                    self.assertIsNone(other)
                else:
                    self.assertAlmostEqual(other, score, places=13)

    def test_pinned_inputs(self):
        arrays = []
        page = from_kit(PUBLISHED.with_name("kit-A.zip"))
        raw = b64decode(
            page.split(b'id="payload" type="application/octet-stream">')[1].split(
                b"</script>"
            )[0],
            validate=True,
        )
        a = np.frombuffer(raw, np.uint8).reshape(103, 128, 128)
        for x, pin in ((a[:82], SOURCE), (a[82:], REFERENCE)):
            check(x, len(x), pin)
            arrays.append(x)
        aligned, decision = select(*arrays, plan())
        self.assertEqual(decision["direction"], "reverse")
        self.assertEqual(sha256(aligned.tobytes()).hexdigest(), ALIGNED)
        with self.assertRaises(ValueError):
            check(a[:82, ::-1], 82, SOURCE)

    @unittest.skipUnless(NODE, "Optional JavaScript tests require Node.js")
    def test_javascript_against_python(self):
        rng = np.random.default_rng(42)
        ref = rng.integers(0, 256, size=(21, 128, 128), dtype="u1")
        recipe = plan()
        src = rng.integers(0, 256, size=(82, 128, 128), dtype="u1")
        src[recipe["forward"]] = ref
        mask = rng.random((128, 128)) < 0.70
        ambiguous = src.copy()
        ambiguous[recipe["reverse"]] = ref
        cases = {
            "source": src,
            "reversed": src[::-1],
            "blank": np.zeros_like(src),
            "ambiguous": ambiguous,
        }
        with tempfile.TemporaryDirectory() as t:
            folder = Path(t)
            (folder / "plan.json").write_text(json.dumps(recipe), encoding="utf-8")

            def write(name, a, **kwargs):
                opts = {"photometric": "minisblack", "metadata": None}
                opts.update(kwargs)
                tifffile.imwrite(folder / f"{name}.tif", a, **opts)

            write("ref", ref, byteorder=">", rowsperstrip=11)
            write("valid", mask.astype("u1") * 255)
            for name, a in cases.items():
                write(name, a, rowsperstrip=7)
            write("wrong-count", ref[:-1])
            write("too-small", ref[:, 1:])
            write("minwhite", ref, photometric="miniswhite")
            write("uint16", ref.astype("<u2"))
            write("big", ref, bigtiff=True)
            write("tiled", ref, tile=(32, 32))
            write("rotated", ref, extratags=[(274, "H", 1, 4, False)])
            write("deflate", ref, compression="deflate")
            run = subprocess.run(
                [NODE, "-e", RUNNER, SCRIPT, folder],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            actual = json.loads(run.stdout)
            for name, a in cases.items():
                aligned, expected = select(a, ref, recipe, mask)
                result = actual[name]
                self.assert_decision(result, expected)
                path = folder / f"{name}-result.tif"
                if aligned is None:
                    self.assertFalse(path.exists())
                else:
                    with tifffile.TiffFile(path) as tiff:
                        self.assertEqual(len(tiff.pages), 21)
                        actual_ct = np.stack([page.asarray() for page in tiff.pages])
                    self.assertEqual(actual_ct.tobytes(), aligned.tobytes())


if __name__ == "__main__":
    unittest.main()
