(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const model = JSON.parse(byId('model').textContent);
  const payload = byId('payload').textContent;
  const side = 128, pixels = side * side, voxels = 21 * pixels;
  const descriptions = {
    reference: ['Fine reference', 'Pooled layers', '2.403 µm'],
    unflipped: ['Unflipped', 'Opposite direction', '82 layers'],
    centered: ['Centered', 'Zero at plane 10', '21 layers'],
    flipped: ['Flipped', 'Matched phase', '82 layers'],
    target: ['Study target', 'Exact depth · float64', '9.366 µm'],
  };
  const cache = new Map();
  let data, field, serial = 0, site = 'A', phase = false;
  let row = 64, column = 64, j = +byId('depth').value;
  let playing = null, direction = 1;
  const clamp = (x, high) => Math.max(0, Math.min(x, high));
  const set = (id, text) => {byId(id).textContent = text;};
  const pressed = (el, on) => el.setAttribute('aria-pressed', String(on));
  const signed = (d, digits) => (d < 0 ? '−' : d === 0 ? '' : '+') + Math.abs(d).toFixed(digits);
  const vector = (a, digits) => a.map(v => v.toFixed(digits)).join(', ');
  const percent = (x, size) => ((x + .5) * 100 / size) + '%';

  function packet(key) {
    if (!cache.has(key)) cache.set(key, decode(key));
    return cache.get(key);
  }

  async function decode(key) {
    const [i, end] = model.fields[key].base64_slice;
    const binary = atob(payload.slice(i, end));
    const bytes = new Uint8Array(binary.length);
    for (let k = 0; k < bytes.length; k++) bytes[k] = binary.charCodeAt(k);
    const stream = new Response(bytes).body.pipeThrough(new DecompressionStream('deflate'));
    const raw = await new Response(stream).arrayBuffer();
    if (raw.byteLength !== 5 * voxels + 36 * pixels) throw Error('Unexpected packet length');
    const decoded = {bytes: new Uint8Array(raw)};
    for (const [index, name] of model.order.slice(0, 5).entries()) {
      decoded[name] = new Uint8Array(raw, index * voxels, voxels);
    }
    if (model.fields[key].base) {
      const base = (await packet(model.fields[key].base)).bytes;
      for (let k = 0; k < base.length; k++) decoded.bytes[k] += base[k];
    } else for (const key of ['target', 'centered']) {
      const residual = decoded[key], base = decoded.flipped;
      for (let k = 0; k < voxels; k++) residual[k] += base[k];
    }
    const view = new DataView(raw, 5 * voxels);
    decoded.xyz = at => [0, 1, 2].map(d => view.getFloat64(8 * (3 * at + d), true));
    decoded.normal = at => [0, 1, 2].map(d => view.getFloat32(24 * pixels + 4 * (3 * at + d), true));
    return decoded;
  }

  function play(on) {
    clearInterval(playing);
    playing = null;
    if (on) {
      playing = setInterval(() => {
        if (j === 0 || j === 20) direction = j === 0 ? 1 : -1;
        go(j + direction, row, column, true);
      }, 280);
    }
    pressed(byId('play'), on);
    set('play', on ? 'Pause' : 'Play');
  }

  async function openField() {
    play(false);
    const key = site + '-' + byId('mode').value, token = ++serial;
    document.body.setAttribute('aria-busy', 'true');
    document.body.removeAttribute('data-active');
    for (const b of byId('site').children) pressed(b, b.textContent === site);
    try {
      const decoded = await packet(key);
      if (token !== serial) return;
      data = decoded;
      field = model.fields[key];
      set('address', field.segment + ' · origin ' + field.origin_rc.join(', ') + ' · 128 × 128');
      byId('failure').hidden = true;
      byId('cards').hidden = false;
      render();
      document.body.dataset.active = key;
    } catch (error) {
      if (token !== serial) return;
      data = null;
      byId('failure').hidden = false;
      byId('cards').hidden = true;
      set('failure', 'Could not decode this field. Open the complete file in a current browser with DecompressionStream support. ' + error.message);
    } finally {
      if (token === serial) document.body.setAttribute('aria-busy', 'false');
    }
  }

  function go(plane, r, c, keepPlaying = false) {
    if (!keepPlaying) play(false);
    j = clamp(plane, 20);
    row = clamp(r, 127);
    column = clamp(c, 127);
    render();
  }

  function bind(node, strip) {
    const pick = event => {
      const box = node.getBoundingClientRect();
      const x = Math.floor(side * (event.clientX - box.left) / box.width);
      const y = Math.floor((strip ? 21 : side) * (event.clientY - box.top) / box.height);
      go(strip ? y : j, strip ? row : y, x);
    };
    node.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0) return;
      event.preventDefault();
      node.setPointerCapture(event.pointerId);
      pick(event);
    });
    node.addEventListener('pointermove', event => {
      if (node.hasPointerCapture(event.pointerId)) pick(event);
    });
  }

  function painter(node, w, h) {
    const ctx = node.getContext('2d');
    const img = ctx.createImageData(w, h);
    return get => {
      const bytes = img.data;
      for (let y = 0, i = 0; y < h; y++) {
        for (let x = 0; x < w; x++, i += 4) {
          const shade = get(y, x);
          bytes[i] = bytes[i + 1] = bytes[i + 2] = shade;
          bytes[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    };
  }

  const cards = Array.from({length: 4}, (_, slot) => {
    const node = document.createElement('article');
    node.dataset.slot = slot;
    node.innerHTML = `
      <div class="title"><h2></h2><span class="badge"></span></div>
      <div class="note"></div>
      <div class="field"><canvas width="128" height="128"></canvas><div class="point"></div></div>
      <div class="under"><span class="layer"></span><span class="depth"></span></div>
      <div class="strip"><canvas width="128" height="21"></canvas><div class="column"></div><div class="line"></div></div>
      <div class="sample">
        <div class="loupe"><canvas width="19" height="19"></canvas><div class="aim"></div></div>
        <div class="values">
          <div class="row"><span>CT</span><b class="byte"></b></div>
          <div class="row"><span>r</span><b class="corr"></b></div>
          <div class="row"><span>MAE</span><b class="mae"></b></div>
        </div>
      </div>`;
    byId('cards').append(node);
    const get = selector => node.querySelector(selector);
    bind(get('.field'), false);
    bind(get('.strip'), true);
    const plane = painter(get('.field canvas'), side, side);
    const strip = painter(get('.strip canvas'), side, 21);
    const loupe = painter(get('.loupe canvas'), 19, 19);
    return (key, p) => {
      const delta = byId('delta').checked && (slot === 1 || slot === 2);
      const [title, note, badge] = descriptions[key];
      node.dataset.key = key;
      get('h2').textContent = title;
      get('.note').textContent = delta ? '|Δ target| × 12' : note;
      get('.badge').textContent = badge;
      get('.field canvas').setAttribute('aria-label', title + (delta ? ' difference, plane ' : ', plane ') + j);
      get('.strip canvas').setAttribute('aria-label', title + ' section at row ' + row);
      get('.loupe canvas').setAttribute('aria-label', title + ' detail at ' + row + ', ' + column);
      const depth = key === 'centered' ? p.centered_um : key === 'unflipped' ? -p.study_um : p.study_um;
      get('.depth').textContent = signed(depth, 2) + ' µm';
      get('.layer').textContent = key === 'reference' ? p.fine_inclusive.join('–') :
        key === 'target' ? 'j ' + j : 'k ' + (key === 'centered' ? j : p.native);
      get('.point').style.left = get('.column').style.left = percent(column, side);
      get('.point').style.top = percent(row, side);
      get('.line').style.top = percent(j, 21);
      const ct = data[key], start = j * pixels, raw = byId('raw').checked;
      const gray = delta ? i => Math.min(255, 12 * Math.abs(ct[i] - data.target[i])) :
        raw ? i => ct[i] : i => Math.round((ct[i] - 15) * 255 / 185);
      plane((y, x) => gray(start + y * side + x));
      strip((y, x) => gray(y * pixels + row * side + x));
      loupe((y, x) => {
        const r = row + y - 9, c = column + x - 9;
        return r < 0 || r >= side || c < 0 || c >= side ? 0 : gray(start + r * side + c);
      });
      get('.byte').textContent = ct[start + row * side + column];
      const summary = field.summary[key];
      const mae = summary.mae_target;
      get('.corr').textContent = summary.r_reference === null ? '—' : summary.r_reference.toFixed(4);
      get('.mae').textContent = !mae ? '0' : mae < .001 ? '<0.001' : mae.toFixed(3);
    };
  });

  function render() {
    if (!data) return;
    const p = model.planes[j];
    pressed(byId('phase'), phase);
    pressed(byId('direction'), !phase);
    byId('question').innerHTML = phase ?
      '<strong>Same direction, different start.</strong> The centered stack samples 1.2015 µm earlier. Try Native differences to see the shift.' :
      '<strong>Compare the native views.</strong> Only the flipped normal follows the fine scan’s depth order here.';
    byId('depth').value = j;
    byId('depth').setAttribute('aria-valuetext', 'Plane ' + j + ', ' + signed(p.study_um, 4) + ' micrometres');
    byId('back').disabled = j === 0;
    byId('next').disabled = j === 20;
    set('plane', 'Plane ' + j);
    set('offset', signed(p.study_um, 4) + ' µm');
    byId('cards').classList.toggle('no-marker', !byId('marker').checked);
    const keys = ['reference', phase ? 'centered' : 'unflipped', 'flipped', 'target'];
    cards.forEach((draw, index) => draw(keys[index], p));
    const at = row * side + column, xyz = data.xyz(at), n = data.normal(at);
    const global = [field.origin_rc[0] + row, field.origin_rc[1] + column];
    set('rc', global.join(', ') + ' · local ' + row + ', ' + column);
    set('xyz', vector(xyz, 4));
    set('normal', vector(n, 6));
    set('position', vector(xyz.map((v, k) => v + n[k] * p.study_um / model.donor_voxel_um), 4));
    set('recipe', 'At plane ' + j + ', fine layers ' + p.fine_inclusive.join('–') +
      ' average to the reference. Native layer ' + p.native + ' of indices 0–81 gives the matched phase. ' +
      (phase ? 'Centered layer ' + j + ' is at ' + signed(p.centered_um, 4) + ' µm.' :
        'With the original normal, that layer is at ' + signed(-p.study_um, 4) + ' µm.'));
    set('contrast', (byId('raw').checked ? 'CT window 0–255.' : 'CT window 15–200.') +
      (byId('delta').checked ? ' Villa panels show absolute byte differences from the target × 12, clipped to white.' : ''));
    const quality = field.summary.flipped;
    set('mismatch', 'Flipped vs target · ' + quality.changed_target + ' of 344,064 bytes differ · largest change ' + quality.max_target);
    byId('find').disabled = !quality.changed_target;
  }

  function mismatch() {
    const start = j * pixels + row * side + column;
    for (let step = 1; step <= voxels; step++) {
      const i = (start + step) % voxels;
      if (data.flipped[i] !== data.target[i]) {
        byId('marker').checked = true;
        go(Math.floor(i / pixels), Math.floor(i / side) % side, i % side);
        break;
      }
    }
  }

  byId('back').onclick = () => go(j - 1, row, column);
  byId('next').onclick = () => go(j + 1, row, column);
  byId('middle').onclick = () => go(10, row, column);
  byId('play').onclick = () => play(!playing);
  byId('depth').oninput = event => go(+event.target.value, row, column);
  byId('phase').onclick = () => {phase = true; render();};
  byId('direction').onclick = () => {phase = false; render();};
  byId('mode').onchange = openField;
  byId('find').onclick = () => {if (data) mismatch();};
  for (const key of ['marker', 'raw', 'delta']) byId(key).onchange = render;
  for (const b of byId('site').children) b.onclick = () => {site = b.textContent; openField();};
  for (const b of byId('nudge').children) b.onclick = () => go(j, row + Number(b.dataset.dr || 0), column + Number(b.dataset.dc || 0));
  byId('cards').addEventListener('wheel', event => {
    if (!event.shiftKey) return;
    event.preventDefault();
    go(j + Math.sign(event.deltaY || event.deltaX), row, column);
  }, {passive: false});
  document.addEventListener('visibilitychange', () => {if (document.hidden) play(false);});
  document.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.ctrlKey || event.target.tagName === 'SELECT') return;
    const k = event.key.toLowerCase(), step = event.shiftKey ? 8 : 1;
    if (k.startsWith('arrow') && event.target.type === 'range') return;
    if (k === '[') go(j - 1, row, column);
    else if (k === ']') go(j + 1, row, column);
    else if (k === '0') go(10, row, column);
    else if (k === 'arrowup') go(j, row - step, column);
    else if (k === 'arrowdown') go(j, row + step, column);
    else if (k === 'arrowleft') go(j, row, column - step);
    else if (k === 'arrowright') go(j, row, column + step);
    else if (k === 'd' || k === 'p') byId(k === 'p' ? 'phase' : 'direction').click();
    else if (k === 'b' || k === 'l') {
      byId('mode').value = k === 'b' ? 'bicubic' : 'linear';
      openField();
    } else if (/^[123]$/.test(k)) byId('site').children[+k - 1].click();
    else return;
    event.preventDefault();
  });
  openField();
})();
