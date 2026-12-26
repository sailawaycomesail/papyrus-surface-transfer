(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const set = (id, text) => { $(id).textContent = text; };
  const press = (node, value) => node.setAttribute('aria-pressed', String(value));
  const model = JSON.parse($('model').textContent);
  const fields = Object.keys(model.fields);
  const payload = $('payload').textContent;
  const W = 128, pixels = W*W, volume = 21*pixels;
  const clamp = (x, high) => Math.max(0, Math.min(x, high));
  const at = (x, n) => ((x+.5)*100/n) + '%';
  const signed = (x, n) => (x < 0 ? '−' : x > 0 ? '+' : '') + Math.abs(x).toFixed(n);
  const missing = [50,69,111], mark = [255,227,115];
  const names = ['Fine','Mid','Coarse'];
  let active, view = 'ct', j = 10, row = 64, col = 64, timer = null, step = 1;

  function decode(field) {
    const info = model.fields[field];
    const bytes = atob(payload.slice(...info.base64_slice));
    const raw = new Uint8Array(bytes.length);
    for (let k=0; k<raw.length; k++) raw[k] = bytes.charCodeAt(k);
    let offset = 0;
    function take(n) {
      const a = raw.subarray(offset, offset + n);
      if (a.length !== n) throw Error('Incomplete field data.');
      offset += n;
      return a;
    }
    function unpack(n) {
      const t = take(n / 8), a = new Uint8Array(n);
      for (let k=0; k<n; k++) a[k] = (t[k>>3] >> (k&7)) & 1;
      return a;
    }
    function floats(n) {
      const b = take(4*n), values = new DataView(b.buffer, b.byteOffset, b.byteLength);
      const a = new Float32Array(n);
      for (let k=0; k<n; k++) a[k] = values.getFloat32(4*k, true);
      return a;
    }
    const ct = take(3*volume), valid = unpack(3*pixels);
    const baseline = floats(3*pixels), paired = floats(3*pixels);
    const support = unpack(pixels), labels = unpack(pixels);
    if (offset !== raw.length) throw Error('Unexpected field data.');
    const outline = new Uint8Array(pixels);
    for (let i=0; i<pixels; i++) {
      if (labels[i] && !support[i]) throw Error('Mark outside supervision.');
      if (!labels[i]) continue;
      if (i<W || i>=pixels-W || i%W===0 || i%W===W-1 ||
          !labels[i-1] || !labels[i+1] || !labels[i-W] || !labels[i+W]) outline[i]=1;
    }
    return {info, ct, valid, baseline, paired, support, labels, outline};
  }

  function palette(stops, value) {
    const pos = clamp(value,1)*(stops.length-1);
    const lo = Math.min(stops.length-2, Math.floor(pos)), f = pos-lo;
    return stops[lo].map((v,i)=>Math.round(v + f*(stops[lo+1][i]-v)));
  }
  const scoreColors = [[10,18,32],[32,84,115],[41,146,142],[170,211,129],[255,239,163]];
  const shiftColors = [[255,137,82],[28,39,53],[89,228,210]];
  const table = colors => Array.from({length:1025},(_,i)=>palette(colors,i/1024));
  const scale = table(scoreColors), diff = table(shiftColors);
  const gradient = colors => 'linear-gradient(90deg,'+colors.map(c=>'rgb('+c.join(',')+')').join(',')+')';
  const gray = Array.from({length:256},(_,i)=>[i,i,i]);

  function labelMode() {
    const signedView = view === 'change', ctView = view === 'ct', stretch = $('enhance').checked;
    set('channel', ctView ? 'CT byte' : signedView ? 'Paired − 0°' : view === 'paired' ? 'Paired score' : '0° score');
    set('low', ctView ? (stretch ? '15' : '0') : signedView ? '−0.20' : '0');
    set('high', ctView ? (stretch ? '200' : '255') : signedView ? '+0.20' : '1');
    $('ramp').style.background = gradient(ctView ? [gray[0],gray[255]] : signedView ? shiftColors : scoreColors);
    set('explain', ctView ?
      'The images show one CT plane. All scores below are responses to the stack. Paired averages the original and the aligned half-turn predictions.' :
      signedView ? 'Teal shows where pairing raises a score and orange where it lowers one. The color scale clips at ±0.20. Depth changes the CT strip cursor and byte value only.' :
      'Higher responses are brighter. These scores use the full input stack. The depth control moves the cursor in each CT strip and updates its byte value.');
    $('markKey').hidden = !$('marks').checked;
    for (const button of $('mode').children) press(button, button.dataset.mode === view);
  }

  function painter(canvas, width, height) {
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(width, height);
    return pixel => {
      for (let y=0,i=0; y<height; y++) {
        for (let x=0; x<width; x++,i+=4) {
          const c = pixel(y,x);
          img.data[i]=c[0]; img.data[i+1]=c[1]; img.data[i+2]=c[2]; img.data[i+3]=255;
        }
      }
      ctx.putImageData(img,0,0);
    };
  }

  function point(node, strip) {
    const pick = e => {
      const rect = node.getBoundingClientRect();
      const x = Math.floor(W*(e.clientX-rect.left)/rect.width);
      const y = Math.floor((strip?21:W)*(e.clientY-rect.top)/rect.height);
      go(strip?y:j, strip?row:y, x);
    };
    node.onpointerdown = e => {
      if (!e.isPrimary || e.button !== 0) return;
      e.preventDefault();
      node.setPointerCapture(e.pointerId);
      pick(e);
    };
    node.onpointermove = e => { if (node.hasPointerCapture(e.pointerId)) pick(e); };
  }

  const views = names.map((label, k) => {
    const node = document.createElement('article');
    node.dataset.scan = model.scans[k];
    node.innerHTML = `
      <figure>
        <figcaption><h2>${label}</h2><span class="unit">${model.voxel_um[k].toFixed(3)} µm</span></figcaption>
        <div class="window"><canvas width="128" height="128"></canvas><span class="point"></span></div>
        <div class="under"><span>CT row <span class="rowText"></span></span><span class="brief">0 ↓ 20</span></div>
        <div class="section"><canvas width="128" height="21"></canvas><span class="column"></span><span class="rule"></span></div>
        <div class="sample">
          <div class="loupe"><canvas width="19" height="19"></canvas><span class="aim"></span></div>
          <dl class="values">
            <div><dt>CT</dt><dd class="byte"></dd></div>
            <div><dt>0°</dt><dd class="baseline"></dd></div>
            <div><dt>Paired</dt><dd class="paired"></dd></div>
            <div><dt>Change</dt><dd class="change"></dd></div>
          </dl>
        </div>
      </figure>`;
    $('cards').append(node);
    const get = selector => node.querySelector(selector);
    const main = painter(get('.window canvas'),W,W);
    const section = painter(get('.section canvas'),W,21);
    const zoom = painter(get('.loupe canvas'),19,19);
    point(get('.window'),false);
    point(get('.section'),true);
    return () => {
      const {ct,valid,paired,baseline,outline,support} = active;
      const showLabels = $('marks').checked, stretch = $('enhance').checked;
      const i0 = k*pixels, first = k*volume;
      function shade(z, p) {
        const v = ct[first + z*pixels + p];
        return gray[stretch ? clamp(Math.round((v-15)*255/185),255) : v];
      }
      function pixel(y,x) {
        if (x<0 || y<0 || x>=W || y>=W) return gray[0];
        const p = y*W + x, i = i0 + p;
        if (!valid[i]) return missing;
        if (showLabels && outline[p]) return mark;
        if (showLabels && !support[p] && ((x+y)&7) < 2) return [106,119,138];
        if (view === 'ct') return shade(j,p);
        const a = baseline[i], b = paired[i];
        if (view === 'change') return diff[clamp(Math.round(512+(b-a)*2560),1024)];
        return scale[Math.round((view === 'paired' ? b : a)*1024)];
      }
      main(pixel);
      zoom((y,x)=>pixel(row+y-9,col+x-9));
      section((z,x)=>valid[i0+row*W+x] ? shade(z,row*W+x) : missing);
      const p = row*W+col, i = i0+p, a = baseline[i], b = paired[i];
      get('.window canvas').setAttribute('aria-label',label+' · '+$('channel').textContent);
      get('.section canvas').setAttribute('aria-label',label+' CT section at local row '+row);
      get('.loupe canvas').setAttribute('aria-label',label+' detail at local row '+row+', column '+col);
      get('.point').style.top = at(row,W);
      get('.point').style.left = get('.column').style.left = at(col,W);
      get('.rule').style.top = at(j,21);
      get('.rowText').textContent = row;
      get('.byte').textContent = valid[i] ? ct[first + j*pixels+p] : '—';
      get('.baseline').textContent = valid[i] ? a.toFixed(4) : '—';
      get('.paired').textContent = valid[i] ? b.toFixed(4) : '—';
      get('.change').textContent = valid[i] ? signed(b-a,4) : '—';
    };
  });

  function paint() {
    if (!active) return;
    labelMode();
    $('cards').classList.toggle('quiet', !$('cursor').checked);
    for (const draw of views) draw();
    const p=row*W+col, [r,c]=active.info.origin;
    set('location','Global '+(r+row)+', '+(c+col)+' · local '+row+', '+col);
    set('truth',!$('marks').checked ? '' : !active.support[p] ? 'No supervised label' : active.labels[p] ? 'Published mark' : 'Supervised · no mark');
    const depth = signed(model.depth_um[j],2)+' µm';
    $('depth').value=j;
    $('depth').setAttribute('aria-valuetext','Plane '+j+', '+depth);
    $('next').disabled = j===20;
    $('prev').disabled = j===0;
    set('plane','Plane '+j+' · '+depth);
    set('layers','Fine input layers '+model.fine_layers_inclusive[j].join('–')+' of indices 0–117. Depth advances 8.86 µm per plane. Plane 10 is the nominal surface.');
  }

  function play(on) {
    clearInterval(timer);
    timer = on ? setInterval(()=>{
      if (j===0 || j===20) step=j===0?1:-1;
      j+=step; paint();
    },280) : null;
    press($('play'),on);
    set('play',on?'Pause':'Play');
  }
  function go(z,r,c) {
    play(false);
    j=clamp(z,20);row=clamp(r,127);col=clamp(c,127);
    paint();
  }
  function select(name) {
    play(false);
    active=decode(name);
    const notes = {E:'Largest AP gain on the coarse scan · selected after scoring', F:'Largest AP loss on the coarse scan · selected after scoring'};
    set('selection',notes[name] || 'A–D · One field per region selected before scoring');
    for(const b of $('site').children) press(b,b.textContent===name);
    $('marks').disabled=!active.info.has_annotations;
    if ($('marks').disabled) $('marks').checked=false;
    set('address','Origin '+active.info.origin.join(', ')+' · 128 × 128');
    paint();
    document.body.dataset.active=name;
    $('message').hidden=true;
  }
  for (const field of fields) {
    const button=document.createElement('button');
    button.textContent=field;
    button.onclick=()=>select(field);
    $('site').append(button);
  }
  for (const b of $('mode').children) b.onclick=()=>{view=b.dataset.mode;paint();};
  for (const b of $('nudge').querySelectorAll('button[data-dr],button[data-dc]')) b.onclick=()=>go(j,row+Number(b.dataset.dr||0),col+Number(b.dataset.dc||0));
  for (const id of ['marks','cursor','enhance']) $(id).onchange=paint;
  $('center').onclick=()=>go(j,64,64);
  $('prev').onclick=()=>go(j-1,row,col);
  $('next').onclick=()=>go(j+1,row,col);
  $('zero').onclick=()=>go(10,row,col);
  $('depth').oninput=e=>go(+e.target.value,row,col);
  $('play').onclick=()=>play(!timer);
  $('size').onclick=()=>{
    const large=$('cards').classList.toggle('large');
    press($('size'),large);set('size',large?'Compare':'Enlarge');
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden) play(false);});
  document.addEventListener('keydown',e=>{
    if (e.ctrlKey || e.altKey || e.metaKey) return;
    const key=e.key.toLowerCase(), step=e.shiftKey?8:1;
    if (key.startsWith('arrow') && e.target.type==='range') return;
    if (key==='arrowleft') go(j,row,col-step);
    else if (key==='arrowright') go(j,row,col+step);
    else if (key==='arrowup') go(j,row-step,col);
    else if (key==='arrowdown') go(j,row+step,col);
    else if (key==='[') go(j-1,row,col);
    else if (key===']') go(j+1,row,col);
    else if (key==='0') go(10,row,col);
    else if (key==='m') $('marks').click();
    else if (/^[1-6]$/.test(key) && fields[+key-1]) select(fields[+key-1]);
    else if (/^[cfpd]$/.test(key)) $('mode').children['cfpd'.indexOf(key)].click();
    else return;
    e.preventDefault();
  });
  try { select(fields[0]); }
  catch (error) { set('message','Could not load the complete field. '+error.message); }
})();
