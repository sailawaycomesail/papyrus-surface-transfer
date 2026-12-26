/* Fixed PHerc0841 depth recipe. The numerical code and TIFF reader run locally. */
(() => {
  'use strict';
  const W = 128, P = W * W, N = 21, LIMIT = 8 * 1024 * 1024;
  const requireValue = (condition, text) => { if (!condition) throw Error(text); };

  // Classic TIFF only. No codecs, embedded previews, resampling or orientation fixes.
  const known = new Set([254,256,257,258,259,262,266,269,270,271,272,273,274,277,278,
    279,282,283,284,285,296,297,305,306,315,316,317,339,33432]);
  const ascii = new Set([269,270,271,272,285,305,306,315,316,33432]);
  const longOK = new Set([254,256,257,273,278,279]);
  function readTiff(buffer, count) {
    requireValue([1,21,82].includes(count), 'Unexpected page count.');
    requireValue(buffer.byteLength >= 8 && buffer.byteLength <= LIMIT, 'Use a classic TIFF of at most 8 MiB.');
    const bytes = new Uint8Array(buffer), view = new DataView(buffer);
    const little = bytes[0] === 73;
    requireValue((little || bytes[0] === 77) && bytes[1] === bytes[0], 'Invalid TIFF byte order.');
    const u16 = p => view.getUint16(p, little), u32 = p => view.getUint32(p, little);
    requireValue(u16(2) === 42, 'Use a classic TIFF. BigTIFF is unsupported.');
    const ranges = [], visited = new Set();
    function claim(p, length, kind) {
      requireValue(length > 0 && p + length <= bytes.length, 'Truncated TIFF or invalid offset.');
      ranges.push([p, p + length, kind]);
    }
    claim(0, 8, 'header');
    let next = u32(4);
    const dst = new Uint8Array(P * count);
    for (let page = 0; page < count; page++) {
      const offset = next;
      requireValue(offset !== 0, 'Expected exactly ' + count + ' TIFF pages.');
      requireValue(offset % 2 === 0 && offset >= 8 && offset + 2 <= bytes.length && !visited.has(offset),
        'Invalid or repeated TIFF page pointer.');
      visited.add(offset);
      const entries = u16(offset);
      requireValue(entries > 0 && entries <= 64, 'Unsupported TIFF directory size.');
      claim(offset, 6 + 12 * entries, 'directory');
      next = u32(offset + 2 + 12 * entries);
      const tags = new Map();
      for (let i = 0; i < entries; i++) {
        const pos = offset + 2 + 12 * i;
        const tag = u16(pos), type = u16(pos + 2), n = u32(pos + 4);
        requireValue(known.has(tag), 'Unsupported TIFF tag ' + tag + '. Use a plain grayscale stack.');
        requireValue(!tags.has(tag), 'Duplicate TIFF tag ' + tag + '.');
        tags.set(tag, []);
        const str = ascii.has(tag), rational = tag === 282 || tag === 283;
        if (str) requireValue(type === 2 && n >= 1 && n <= 65536, 'Invalid TIFF text tag.');
        else if (rational) requireValue(type === 5 && n === 1, 'Invalid TIFF resolution.');
        else {
          requireValue((type === 3 && tag !== 254) || (longOK.has(tag) && type === 4), 'Invalid TIFF tag type.');
          const strips = tag === 273 || tag === 279;
          requireValue(strips ? n >= 1 && n <= W : n === (tag === 297 ? 2 : 1), 'Invalid TIFF value count.');
        }
        const width = str ? 1 : rational ? 8 : type === 3 ? 2 : 4;
        const stored = width * n > 4;
        const loc = stored ? u32(pos + 8) : pos + 8;
        if (stored) {
          // Writers may reuse identical strip byte counts or metadata across pages.
          const kind = str ? 'text' : rational ? 'resolution' : tag === 279 ? 'counts' : 'values';
          claim(loc, width * n, kind);
        }
        if (str) {
          requireValue(bytes[loc + n - 1] === 0, 'Unterminated TIFF text.');
          continue; // User-supplied metadata is neither displayed nor executed.
        }
        if (rational) {
          requireValue(u32(loc + 4) !== 0, 'Invalid TIFF resolution denominator.');
          continue;
        }
        const a = tags.get(tag);
        for (let k = 0; k < n; k++) a.push(width === 2 ? u16(loc + k * 2) : u32(loc + k * 4));
      }
      const value = (tag, fallback) => tags.has(tag) ? tags.get(tag)[0] : fallback;
      requireValue(value(256) === W && value(257) === W, 'Every page must be 128 × 128.');
      requireValue(value(258) === 8 && value(262) === 1 && value(277, 1) === 1 && value(339, 1) === 1,
        'Use unsigned 8-bit grayscale with black at zero.');
      requireValue(value(259, 1) === 1 && value(317, 1) === 1, 'Use uncompressed TIFF without prediction.');
      requireValue(value(266, 1) === 1 && value(274, 1) === 1 && value(284, 1) === 1 && [0,2].includes(value(254, 0)),
        'Use standard top-left pages without transforms or subimages.');
      requireValue([1,2,3].includes(value(296, 1)), 'Unknown resolution unit.');
      if (tags.has(297)) {
        const [index, total] = tags.get(297);
        requireValue(index === page && (total === count || total === 0), 'Inconsistent TIFF page numbers.');
      }
      const rows = value(278, 0xffffffff), offsets = tags.get(273), sizes = tags.get(279);
      requireValue(rows > 0 && offsets && sizes && offsets.length === Math.ceil(W / rows) && sizes.length === offsets.length,
        'Inconsistent TIFF strips.');
      for (let k = 0; k < offsets.length; k++) {
        const start = k * rows, length = W * Math.min(rows, W - start);
        requireValue(sizes[k] === length, 'Unexpected TIFF strip length.');
        claim(offsets[k], length, 'strip');
        dst.set(bytes.subarray(offsets[k], offsets[k] + length), page * P + start * W);
      }
    }
    requireValue(next === 0, 'Expected exactly ' + count + ' TIFF pages.');
    ranges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    for (let i = 1; i < ranges.length; i++) {
      const [a, b, type] = ranges[i - 1], [c, d, kind] = ranges[i];
      requireValue(c >= b || (a === c && b === d && ['text','resolution','counts'].includes(type) && kind === type),
        'Overlapping TIFF strips or directory data.');
    }
    return dst;
  }

  function writeTiff(a) {
    const pages = a.length / P;
    requireValue(a instanceof Uint8Array && [1,21,82].includes(pages), 'Unexpected output shape.');
    const records = 13, directory = 6 + 12 * records, stride = directory + 16;
    const begin = 8 + pages * stride, buffer = new ArrayBuffer(begin + a.length), v = new DataView(buffer);
    const short = (i, x) => v.setUint16(i, x, true), long = (i, x) => v.setUint32(i, x, true);
    short(0, 0x4949); short(2, 42); long(4, 8);
    for (let page = 0; page < pages; page++) {
      const pos = 8 + stride * page, dpi = pos + directory;
      short(pos, records);
      const tags = [[256,4,W],[257,4,W],[258,3,8],[259,3,1],[262,3,1],[273,4,begin + P * page],
        [274,3,1],[277,3,1],[278,4,W],[279,4,P],[282,5,dpi],[283,5,dpi + 8],[296,3,1]];
      tags.forEach(([tag, type, val], i) => {
        const p = pos + 2 + i * 12;
        short(p, tag); short(p + 2, type); long(p + 4, 1); long(p + 8, val);
      });
      long(dpi - 4, page === pages - 1 ? 0 : pos + stride);
      for (let i = 0; i < 4; i++) long(dpi + i * 4, 1);
    }
    new Uint8Array(buffer, begin).set(a);
    return buffer;
  }

  function support(input) {
    if (!input) return new Uint8Array(P).fill(1);
    requireValue(input.length === P && input.every(x => x === 0 || x === 1 || x === 255),
      'The mask must contain only 0, 1 or 255.');
    return input.map(x => x ? 1 : 0);
  }

  function choose(ref, forward, reverse, mask) {
    requireValue(mask.length === P && [ref, forward, reverse].every(a => a.length === P*N),
      'The reference, mask and selected pages must share one canvas.');
    let rays = 0, pairs = 0;
    const profile = [0,0,0,0,0], spatial = [0,0,0,0,0];
    // Order: RR, FF, BB, RF and RB. Accumulate exact integers below 2^53.
    const add = (terms, x, y, z) => {
      terms[0] += x*x; terms[1] += y*y; terms[2] += z*z;
      terms[3] += x*y; terms[4] += x*z;
    };
    function pair(i, other) {
      if (!mask[other]) return;
      pairs++;
      for (let j = 0; j < N; j++, i += P, other += P) {
        add(spatial, ref[i] - ref[other], forward[i] - forward[other], reverse[i] - reverse[other]);
      }
    }
    for (let i = 0; i < P; i++) {
      if (!mask[i]) continue;
      rays++;
      let x = 0, y = 0, z = 0;
      const sums = [0,0,0,0,0];
      for (let j = 0, k = i; j < N; j++, k += P) {
        const r = ref[k], f = forward[k], b = reverse[k];
        x += r; y += f; z += b;
        add(sums, r, f, b);
      }
      // N times each depth-centered dot product. The common factor cancels.
      const products = [x*x, y*y, z*z, x*y, x*z];
      for (let t = 0; t < 5; t++) profile[t] += N * sums[t] - products[t];
      if (i >= 4*W) pair(i, i - 4*W);
      if (i % W >= 4) pair(i, i - 4);
    }
    const cos = (terms, which) => {
      const norm = Math.sqrt(terms[0] * terms[which]);
      return norm ? terms[which + 2] / norm : null;
    };
    const scores = {};
    for (const [name, i] of [['forward', 1], ['reverse', 2]]) {
      scores[name] = {profile: cos(profile, i), spatial: cos(spatial, i)};
    }
    const result = {direction: null, support: rays, pairs, scores};
    const f = scores.forward, b = scores.reverse;
    const best = f.profile > b.profile ? 'forward' : 'reverse';
    if (rays < 64 || pairs < 64) result.reason = 'insufficient support';
    else if ([f.profile, f.spatial, b.profile, b.spatial].includes(null)) result.reason = 'no contrast';
    else if (Math.abs(f.profile - b.profile) < .20) result.reason = 'ambiguous direction';
    else if (scores[best].profile < .50) result.reason = 'weak depth match';
    else if (scores[best].spatial < .20) result.reason = 'weak lateral match';
    else { result.direction = best; result.reason = 'accepted'; }
    return result;
  }

  function select(source, ref, plan, mask) {
    requireValue(source.length === 82*P && ref.length === N*P, 'Incorrect stack size.');
    const slices = indices => {
      const out = new Uint8Array(N*P);
      indices.forEach((k, j) => out.set(source.subarray(k*P, (k+1)*P), j*P));
      return out;
    };
    const forward = slices(plan.forward), reverse = slices(plan.reverse);
    const decision = choose(ref, forward, reverse, mask), aligned = decision.direction ?
      (decision.direction === 'forward' ? forward : reverse).slice() : null;
    if (aligned) for (let i = 0; i < aligned.length; i++) if (!mask[i % P]) aligned[i] = 0;
    return {decision, aligned, forward, reverse};
  }

  if (typeof document === 'undefined') {
    module.exports = {readTiff, writeTiff, choose, support, select};
    return;
  }

  const $ = id => document.getElementById(id);
  const set = (id, value) => { $(id).textContent = value; };
  const model = JSON.parse($('model').textContent), plan = model.plan;
  const files = ['source', 'reference', 'mask'];
  let job = 0, current = null, j = 4;

  function reset(message, clean = false) {
    ++job;
    current = null;
    if (clean) for (const key of files) $(key).value = '';
    $('results').hidden = true;
    $('downloads').hidden = true;
    for (const id of ['refImage', 'before', 'after']) $(id).getContext('2d').clearRect(0, 0, W, W);
    set('record', '');
    set('message', message);
    $('message').hidden = false;
    document.body.removeAttribute('data-decision');
    $('match').disabled = !($('source').files.length && $('reference').files.length);
  }

  function show(id, a, valid) {
    const ctx = $(id).getContext('2d');
    const img = ctx.createImageData(W, W);
    for (let i = 0; i < P; i++) {
      const k = 4*i, gray = a[j*P+i];
      img.data[k] = valid[i] ? gray : 41;
      img.data[k+1] = valid[i] ? gray : 64;
      img.data[k+2] = valid[i] ? gray : 90;
      img.data[k+3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }

  function preview(n) {
    if (!current) return;
    j = Math.max(0, Math.min(20, n));
    const {reference, mask, forward, reverse, aligned, decision} = current;
    const f = decision.direction === 'forward';
    $('depth').value = j;
    $('back').disabled = !j;
    $('next').disabled = j === 20;
    const u = plan.target_um[j];
    set('plane', 'j ' + j + ' · ' + (u > 0 ? '+' : '−') + Math.abs(u).toFixed(4) + ' µm');
    set('refIndex', 'j ' + j);
    set('beforeName', f ? 'Reverse' : 'Forward');
    set('beforeIndex', 'k ' + (f ? plan.reverse : plan.forward)[j]);
    set('afterName', aligned ? 'Matched' : 'Reverse');
    set('afterIndex', 'k ' + (f ? plan.forward : plan.reverse)[j]);
    $('before').setAttribute('aria-label', f ? 'Reverse candidate' : 'Forward candidate');
    $('after').setAttribute('aria-label', aligned ? 'Matched plane' : 'Reverse candidate');
    show('refImage', reference, mask);
    show('before', f ? reverse : forward, mask);
    show('after', aligned || reverse, mask);
  }

  const explain = {
    'insufficient support': 'Too few valid rays or four-pixel pairs. Check the common mask.',
    'no contrast': 'A depth or spatial comparison is undefined. Check for blank or constant input.',
    'ambiguous direction': 'The profiles are too close to select a direction.',
    'weak depth match': 'Neither order fits the reference profile well enough.',
    'weak lateral match': 'The stronger profile does not preserve enough lateral detail.',
  };
  async function digest(a) {
    if (!globalThis.crypto?.subtle) return null;
    const h = await crypto.subtle.digest('SHA-256', a);
    return Array.from(new Uint8Array(h), b => b.toString(16).padStart(2, '0')).join('');
  }

  async function evaluate(source, reference, inputMask, sample, token) {
    const mask = support(inputMask), result = select(source, reference, plan, mask);
    const {decision, aligned} = result;
    const d = decision.direction;
    const report = {
      plan, decision, source_indices: d ? plan[d] : null,
      source_shape: [82,W,W], reference_shape: [N,W,W], source_dtype: '|u1', reference_dtype: '|u1',
      support: inputMask ? 'Supplied mask' : 'Full input assumed supported',
      context: sample ? {sample:model.sample, segment:model.segment, origin_rc:model.origin_rc, source:'included field A'} : null,
      source_sha256: await digest(source), reference_sha256: await digest(reference),
      valid_sha256: await digest(mask), aligned_sha256: aligned ? await digest(aligned) : null,
    };
    if (token !== job) return;
    if (sample) {
      requireValue(d === 'reverse', 'The built-in field failed the reference check.');
      for (const k of ['source_sha256','reference_sha256','aligned_sha256']) {
        requireValue(!report[k] || report[k] === model[k], 'Included example hash mismatch.');
      }
    }
    current = {...result, reference, mask, report};
    set('state', sample ? 'EXAMPLE · PHerc0841 · FIELD A' : 'YOUR LOCAL TIFFs');
    set('answer', d ? (d === 'reverse' ? 'Reverse order' : 'Forward order') : 'Abstain');
    $('answer').classList.toggle('warn', !d);
    set('reason', d ? (d === 'reverse' ? 'Extract 80, 76, …, 0. Reversing just the forward subset would shift every plane.' :
      'The forward order already fits. Extract 1, 5, …, 81 from the source.') :
      explain[decision.reason] + ' No stack exported.');
    for (const name of ['forward', 'reverse']) {
      $(name).classList.toggle('selected', name === d);
      ['profile', 'spatial'].forEach((key, n) => {
        const x = decision.scores[name][key];
        $(name).cells[n+1].textContent = x === null ? '—' : x.toFixed(5);
      });
    }
    set('counts', decision.support + ' supported rays · ' + decision.pairs + ' four-pixel pairs');
    set('indices', d ? 'Source pages · ' + plan[d].join(', ') : 'No source pages selected.');
    set('legend', 'Raw grayscale · zero-based indices. ' + (d ? 'The center panel shows the rejected order.' :
      'Both candidate orders are shown for diagnosis.') + (inputMask ? ' Blue marks excluded rays.' : ''));
    set('record', JSON.stringify(report, null, 2));
    $('downloads').hidden = !d;
    $('message').hidden = true;
    $('results').hidden = false;
    document.body.dataset.decision = d || 'abstain';
    preview(4);
  }

  function failure(e, token) {
    if (token === job) reset('Unable to match. ' + e.message);
  }

  async function example() {
    reset('Checking the included field…', true);
    const token = job;
    try {
      const raw = atob($('payload').textContent), bytes = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
      await evaluate(bytes.subarray(0,82*P), bytes.subarray(82*P), null, true, token);
    } catch (error) { failure(error, token); }
  }

  async function load() {
    const chosen = files.map(key => $(key).files[0]);
    if (!chosen[0] || !chosen[1]) return;
    reset('Reading your local files…');
    $('match').disabled = true;
    const token = job;
    try {
      const arrays = await Promise.all(chosen.map(async (file, i) => {
        if (!file) return null;
        try {
          requireValue(file.size <= LIMIT, 'The file exceeds 8 MiB.');
          return readTiff(await file.arrayBuffer(), [82,21,1][i]);
        } catch (error) {
          throw Error(['Dense source','Reference','Support mask'][i] + ' — ' + error.message);
        }
      }));
      if (token === job) await evaluate(...arrays, false, token);
    } catch (error) { failure(error, token); }
    finally { if (token === job) $('match').disabled = false; }
  }

  function save(kind) {
    if (!current?.aligned) return;
    const json = kind === 'match';
    const values = kind === 'valid' ? current.mask.map(v => v * 255) : current.aligned;
    const payload = json ? JSON.stringify(current.report, null, 2) + '\n' : writeTiff(values);
    const blob = new Blob([payload], {type: json ? 'application/json' : 'image/tiff'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = kind + (json ? '.json' : '.tif');
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 15000);
  }

  const hint = 'Select a dense source and an aligned reference. Then choose Match my files.';
  for (const id of files) $(id).onchange = () => reset(hint);
  $('example').onclick = example;
  $('match').onclick = load;
  $('clear').onclick = () => reset(hint, true);
  $('depth').oninput = event => preview(+event.target.value);
  $('zoom').onclick = () => {
    const large = $('triptych').classList.toggle('large');
    $('zoom').setAttribute('aria-pressed', String(large));
    set('zoom', large ? 'Size −' : 'Size +');
  };
  $('back').onclick = () => preview(j - 1);
  $('next').onclick = () => preview(j + 1);
  $('middle').onclick = () => preview(10);
  $('save').onclick = () => save('aligned');
  $('saveMask').onclick = () => save('valid');
  $('saveRecord').onclick = () => save('match');
  document.addEventListener('keydown', event => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.key === '[' || event.key === ']') {
      preview(j + (event.key === ']' ? 1 : -1));
      event.preventDefault();
    }
  });
  example();
})();
