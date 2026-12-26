// SPDX-License-Identifier: MIT
/*
MIT License

Copyright (c) 2026 the contributors to this registration project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Shared viewport for registered maps. Integer probes address original pixels,
// even when the raster is downscaled or the panels have different CSS sizes.
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('source').textContent);
const num = n => n.toLocaleString('en-US');
const sign = (n, d = 0) => n === null ? '—' : (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n).toFixed(d);
const clamp = (a, lo, hi) => Math.max(lo, Math.min(hi, a));

function node(tag, text, parent, className = '') {
  const item = document.createElement(tag);
  item.textContent = text;
  item.className = className;
  parent.append(item);
  return item;
}

function rgb(r,g,b) {
  return new Uint32Array(new Uint8ClampedArray([r,g,b,255]).buffer)[0];
}

function ramp(stops, count) {
  return Uint32Array.from({length:count}, (_,i) => {
    const x = i * (stops.length - 1) / (count - 1);
    const j = Math.min(Math.floor(x), stops.length - 2);
    return rgb(...stops[j].map((v,k) => Math.round(v + (stops[j+1][k] - v) * (x - j))));
  });
}

const scale = ramp([[10,18,32],[32,84,115],[41,146,142],[170,211,129],[255,239,163]],256);
const diff = ramp([[255,153,95],[14,25,36],[83,230,208]],65);

function panel(title, accent = '') {
  const f = node('figure', '', $('grid'));
  const label = node('figcaption',title,f,accent);
  const small = node('small','',label);
  const photo = node('div','',f,'photo');
  const cv = node('canvas','',photo);
  const ring = node('i','',photo,'ring');
  cv.tabIndex = 0;
  cv.setAttribute('aria-label',title);
  return {small,cv,ring,photo};
}

function readout(items) {
  const target = $('point');
  target.replaceChildren();
  for (const [label,value] of items) node('b',value,node('span',label+' ',target));
}

class NativeLink {
  constructor(figures, onPixel) {
    this.figures = figures;
    this.onPixel = onPixel;
    this.zoom = 1;
    this.hasPoint = false;
    this.hold(false);
    this.observer = new ResizeObserver(() => this.layout());
    for (const f of figures) {
      this.observer.observe(f.photo);
      this.bind(f);
    }
    $('magIn').onclick = () => this.magnify(2);
    $('magOut').onclick = () => this.magnify(.5);
    $('fit').onclick = () => this.magnify(0);
    $('hold').onclick = () => this.hold(!this.locked);
  }
  hold(locked) {
    this.locked = locked;
    $('hold').textContent = locked ? 'Point held' : 'Hold point';
    $('hold').setAttribute('aria-pressed', String(locked));
  }
  size(w,h,reset=true) {
    const changed = this.w !== w || this.h !== h;
    this.w = w; this.h = h;
    if (changed || reset) {
      this.zoom = 1;
      this.cx = w/2; this.cy = h/2;
      this.hasPoint = false;
      this.hold(false);
    }
    for (const {photo} of this.figures) {
      photo.style.aspectRatio = String(clamp(w/h, .5, 1.85));
    }
    this.layout();
  }
  layout() {
    if (!this.w) return;
    $('mag').textContent = this.zoom+'×';
    $('magIn').disabled = this.zoom >= 64;
    $('magOut').disabled = this.zoom <= 1;
    for (const f of this.figures) {
      const {cv,photo} = f;
      const {width:pw,height:ph} = photo.getBoundingClientRect();
      if (!pw || !ph) continue;
      const s = this.zoom * Math.min(pw / this.w, ph / this.h);
      const w = this.w*s, h = this.h*s;
      const dx = w <= pw ? (pw-w)/2 : clamp(pw/2-this.cx*s, pw-w, 0);
      const dy = h <= ph ? (ph-h)/2 : clamp(ph/2-this.cy*s, ph-h, 0);
      f.frame = {s,dx,dy,pw,ph};
      cv.style.width = w+'px'; cv.style.height = h+'px';
      cv.style.left = dx+'px'; cv.style.top = dy+'px';
      cv.style.imageRendering = s >= 1 ? 'pixelated' : 'auto';
      cv.style.touchAction = this.zoom > 1 ? 'none' : 'pan-y';
      cv.style.cursor = this.zoom > 1 ? 'grab' : 'crosshair';
    }
    this.rings();
  }
  rings() {
    for (const {ring,frame} of this.figures) {
      if (!frame || !this.hasPoint) { ring.hidden = true; continue; }
      const {s,dx,dy,pw,ph} = frame;
      const x = dx + (this.x+.5)*s, y = dy + (this.y+.5)*s;
      ring.hidden = x < 0 || y < 0 || x > pw || y > ph;
      ring.style.left = x+'px'; ring.style.top = y+'px';
    }
  }
  clear() { this.hasPoint = false; this.rings(); }
  set(x,y,reveal=false) {
    this.x = clamp(Math.floor(x),0,this.w-1);
    this.y = clamp(Math.floor(y),0,this.h-1);
    this.hasPoint = true;
    if (reveal && this.zoom > 1) {
      this.cx = this.x+.5; this.cy = this.y+.5;
      this.layout();
    } else this.rings();
    this.onPixel(this.x,this.y);
  }
  magnify(factor) {
    this.zoom = clamp(this.zoom*factor, 1, 64);
    if (this.hasPoint) { this.cx = this.x+.5; this.cy = this.y+.5; }
    this.layout();
  }
  locate(f,event) {
    const box = f.photo.getBoundingClientRect();
    const {dx,dy,s} = f.frame;
    return [(event.clientX-box.left-dx)/s,(event.clientY-box.top-dy)/s];
  }
  bind(f) {
    const {cv} = f;
    let drag;
    cv.onpointerdown = e => {
      if (!e.isPrimary || e.button !== 0) return;
      cv.setPointerCapture(e.pointerId);
      drag = {x:e.clientX,y:e.clientY,id:e.pointerId,frame:f.frame,moved:false};
    };
    cv.onpointermove = e => {
      if (drag && e.pointerId === drag.id) {
        const u=e.clientX-drag.x, v=e.clientY-drag.y;
        if (this.zoom > 1 && (drag.moved || Math.hypot(u,v)>4)) {
          drag.moved = true;
          const {s,dx,dy,pw,ph}=drag.frame;
          this.cx = clamp((pw/2-dx-u)/s,0,this.w);
          this.cy = clamp((ph/2-dy-v)/s,0,this.h);
          this.layout();
        }
      } else if (!this.locked && e.pointerType==='mouse') {
        this.set(...this.locate(f,e));
      }
    };
    cv.onpointerup = e => {
      if (!drag || e.pointerId!==drag.id) return;
      if (!drag.moved) { this.hold(true); this.set(...this.locate(f,e)); }
      drag = null;
    };
    cv.onpointercancel = cv.onlostpointercapture = () => { drag=null; };
    cv.onkeydown = e => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const step=e.shiftKey?16:1;
      const dir={ArrowRight:[step,0], ArrowLeft:[-step,0], ArrowUp:[0,-step], ArrowDown:[0,step]}[e.key];
      if (dir) {
        this.hold(true);
        this.set((this.x??0)+dir[0],(this.y??0)+dir[1],true);
      } else if (['+','=','-','0'].includes(e.key)) {
        this.magnify(e.key==='0'?0:e.key==='-'?.5:2);
      } else if (e.key==='Escape') this.hold(false);
      else return;
      e.preventDefault();
    };
  }
}
