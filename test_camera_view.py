# SPDX-License-Identifier: MIT
"""Offline tests of the self-contained comparison page. No user files required."""

import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

VIEW = Path(__file__).resolve().parent / "results" / "camerapair" / "compare.html"
COMMIT = "7e96b969d3a1407504db4826543136573bda78b8"


class Resources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.csp = ""

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if "id" in fields:
            self.ids.append(fields["id"])
        for key in ("src", "href", "srcset", "action"):
            if key in fields:
                self.links.append((tag, key, fields[key]))
        if fields.get("http-equiv") == "Content-Security-Policy":
            self.csp = fields["content"]


class CameraView(unittest.TestCase):
    def test_local_page(self):
        source = VIEW.read_text(encoding="utf-8")
        parsed = Resources()
        parsed.feed(source)
        self.assertEqual(len(set(parsed.ids)), len(parsed.ids))
        for name in ("demo", "mine", "masks", "a", "b", "compare", "export", "reset"):
            self.assertIn(name, parsed.ids)
        self.assertEqual(
            parsed.links,
            [
                (
                    "a",
                    "href",
                    f"https://github.com/DomRusso2/ir-truth-9um/tree/{COMMIT}/data",
                )
            ],
        )
        for rule in ("default-src 'none'", "connect-src 'none'", "form-action 'none'"):
            self.assertIn(rule, parsed.csp)
        for label in ("Synthetic example", "Domenico Russo", "Vesuvius Challenge"):
            self.assertIn(label, source)
        self.assertNotRegex(
            source, r"data:image|fetch\(|XMLHttpRequest|sendBeacon|localStorage"
        )
        self.assertLess(len(source.encode("utf-8")), 65536)

    @unittest.skipUnless(
        shutil.which("node"), "Node.js needed to run the embedded score functions"
    )
    def test_exact_ranking_and_loader(self):
        script = re.search(
            r'<script id="engine">(.*?)</script>',
            VIEW.read_text(encoding="utf-8"),
            re.DOTALL,
        )
        self.assertIsNotNone(script)
        # The reference counts every positive vs every negative, then directly
        # measures precision at each positive score with ties included.
        checks = r"""
const assert = require("node:assert/strict");
function packed(v){
  return new Uint32Array(Float32Array.from(v).buffer).map(probability);
}
const labels=Uint8Array.of(1,1,2,2,2);
for(let i=0;i<3**5;i++){
  const v=Array.from(labels,(_,j)=>(Math.floor(i/3**j)%3)/2);
  const q=compareWords(labels,packed(v),packed(v)).common;
  let wins=0, ap=0;
  for(const x of v.slice(0,2)){
    for(const y of v.slice(2))wins+= x>y ? 1 : x===y ? .5 : 0;
    ap += v.slice(0,2).filter(y=>y>=x).length/v.filter(y=>y>=x).length;
  }
  assert.equal(q.a.auc,wins/6);
  assert(Math.abs(q.a.ap-ap/2)<1e-14);
  assert.equal(q.delta_auc,0);
  assert.equal(q.delta_ap,0);
}
const sparse=compareWords(Uint8Array.of(1,2,0,1,2,1),packed([1,0,NaN,0,NaN]),packed([0,1,0,NaN,NaN]));
assert.deepEqual(sparse.coverage.excluded,{positive:2,negative:1,n:3});
assert.equal(sparse.coverage.missing_both.n,1);
assert.equal(sparse.common.delta_auc,-1);
assert.equal(sparse.common.delta_ap,-.5);
assert.equal(compareWords([1,2],packed([0,NaN]),packed([0,1])).common.delta_auc,null);
assert.equal(compareWords([1,2],packed([-0,+0]),packed([0,1])).common.a.auc,.5);
assert.equal(compareWords([1,2],packed([.50000006,.5]),packed([0,1])).common.a.auc,1);
assert.throws(()=>packed([Infinity]));
assert.throws(()=>packed([-.01]));
assert.throws(()=>packed([1.1]));
for(const version of [1,2]){
  for(const endian of ["<",">"]){
    const bytes=new Uint8Array(128+8);
    bytes.set([147,78,85,77,80,89,version,0]);
    const view=new DataView(bytes.buffer), base=version===1?10:12;
    view.setUint16(8,128-base,true);
    const header="{'descr': '"+endian+"f4', 'fortran_order': False, 'shape': (1, 2), }";
    bytes.set(Buffer.from(header.padEnd(127-base)+"\n"),base);
    view.setFloat32(128,.5,endian==="<");
    view.setFloat32(132,NaN,endian==="<");
    const result=wordsFor(bytes.buffer,[1,2],2,1,2);
    assert.deepEqual(result,packed([.5,NaN]));
    assert.throws(()=>npyView(bytes.buffer,2,1));
    assert.throws(()=>npyView(bytes.buffer.slice(0,-1),1,2));
    assert.throws(()=>npyView(new Uint8Array([...bytes,0]).buffer,1,2));
    bytes[6]=3;
    assert.throws(()=>npyView(bytes.buffer,1,2));
  }
}
"""
        subprocess.run(
            [shutil.which("node"), "-"],
            input=script.group(1) + checks,
            text=True,
            encoding="utf-8",
            timeout=20,
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
