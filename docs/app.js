/* The demo page: full test, photo, video. Everything runs on the visitor's device. */
'use strict';
const $ = i => document.getElementById(i), say = t => $('status').textContent = t, c = $('c'), g = c.getContext('2d');
const COL = { red: '#ff5a5a', amber: '#ffbe28', green: '#4ade80', unknown: '#8494ad', sky: '#7cc4ff', plain: '#dfe7f3' };
const WHAT = { red_light: 'Jumped the red light', wrong_way: 'Wrong way', overspeed: 'Speeding', illegal_parking: 'Illegal parking', triple_riding: 'More than 2 riders', no_helmet: 'No helmet' };
const NAME = { car: 'Car or auto', motorcycle: 'Motorcycle', bus: 'Bus', truck: 'Truck', person: 'Rider' };
const fine = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`, clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; return e; };
const some = (n, one, many) => n ? `${n} ${n === 1 ? one : many}` : '';
const unit = () => Math.max(2, c.width / Math.min(420, .62 * (c.clientWidth || 420)));      // line and label size: readable on phones too
function chip(text, x, y, col, u = unit()) {
  g.font = `700 ${u * 6.5}px Inter,"Segoe UI",sans-serif`; g.textBaseline = 'top'; const w = g.measureText(text).width + u * 4;
  x = Math.max(0, Math.min(x, c.width - w)); y = Math.max(0, Math.min(y, c.height - u * 9)); g.fillStyle = col; g.fillRect(x, y, w, u * 9); g.fillStyle = '#06121f'; g.fillText(text, x + u * 2, y + u * 1.4); return w;
}
const line = (a, b) => { g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke(); };
const frameBox = ([x1, y1, x2, y2], col, w) => { g.strokeStyle = col; g.lineWidth = w; g.strokeRect(x1, y1, x2 - x1, y2 - y1); };
let busy = false, turn = 0;                                      // turn: a newer choice cancels whatever was running
function show(panel) { for (const p of ['test', 'photo', 'setup', 'work', 'done']) $('p-' + p).hidden = p !== panel; $('player').hidden = !['setup', 'work', 'done'].includes(panel); }
function lock(on) { busy = on; $('bar').classList.toggle('busy', on); for (const i of ['full', 's-video', 's-photo', 'play', 'seek']) $(i).disabled = on; $('file').disabled = on; }

/* ---------------- the full test ---------------- */
const ORDER = ['red_light', 'wrong_way', 'overspeed', 'illegal_parking', 'triple_riding', 'no_helmet'];
let sheet, shown;                                              // shown: the test on screen
function list(test) {
  $('t-list').replaceChildren(...ORDER.map(k => {
    const of = test ? test.truth.filter(a => a.bad === k).length : 0, hits = test ? test.cases.filter(q => q.right && q.type === k) : [], e = el('li', WHAT[k]);
    const where = hits.map(q => fine(q.at) + (q.kmh ? `, ${Math.round(q.kmh)} km/h in a ${q.limit} zone` : '')).join(' and ');
    if (hits.length) { e.className = 'hit'; e.append(el('small', 'Caught at ' + where)); } else if (test && test.over && of) { e.className = 'miss'; e.append(el('small', 'Missed')); }
    return e;
  }));
}
const flags = (type, x, y, i) => { const u = unit(), t = WHAT[type]; g.font = `700 ${u * 6.5}px Inter,"Segoe UI",sans-serif`; chip(t, x - g.measureText(t).width / 2 - u * 2, y - u * 9 * (i + 1), COL.red, u); };
async function fullTest(seed) {
  const me = ++turn; stopVideo(); show('test'); $('again').hidden = true; c.width = RWT.W; c.height = RWT.H;
  if (!sheet) { const im = new Image(); im.src = 'assets/sprites.png'; await im.decode(); sheet = im; }
  if (me !== turn) return;
  const test = window.test = shown = new RWT.FullTest(seed); let begin = performance.now(), last = begin; list(test); $('t-head').textContent = 'Watching';
  $('t-note').textContent = `Seven violations are hidden in ${RWT.END} seconds of drawn traffic, among drivers who do nothing wrong.`; say('The full test is running.');
  const tick = now => {
    if (me !== turn) return; if (now - last > 400) begin += now - last - 40; last = now;                    // a hidden tab pauses the test
    const t = Math.min(RWT.END, (now - begin) / 1000); let fresh = false; while (test.n / RWT.FPS <= t && !test.over) fresh = test.step().length > 0 || fresh;
    if (fresh) list(test); RWT.draw(g, test, Math.min(t, test.t), sheet, flags);
    if (!test.over) return requestAnimationFrame(tick);
    const s = test.score, traps = [...new Set(test.agents.filter(a => a.trap && !test.cases.some(q => q.agent === a)).map(a => a.trap.toLowerCase()))]; list(test);
    $('t-head').textContent = `${s.caught} of ${s.of} caught, ${s.wrong || 'no'} false alarm${s.wrong === 1 ? '' : 's'}`; $('t-note').textContent = `Rightly left alone: ${traps.join('; ')}.`; $('again').hidden = false; say('Done. Now try a photo or video.');
  };
  requestAnimationFrame(tick);
}

/* ---------------- a photo ---------------- */
const verdict = p => p === null ? 'small' : p >= .8 ? 'bare' : p <= .2 ? 'helmet' : 'unsure';               // limits from scripts/helmet_photo_benchmark.py
const SAY = { bare: ['no', 'No helmet'], helmet: ['ok', 'Helmet on'], unsure: ['unsure', 'Helmet: not sure'], small: ['unsure', 'Head too small to check'] };
const pixels = (src, w, h) => { const k = pixels.k || (pixels.k = document.createElement('canvas')); k.width = w; k.height = h; const q = k.getContext('2d', { willReadFrequently: true }); q.drawImage(src, 0, 0, w, h); return q.getImageData(0, 0, w, h); };
async function photo(blob) {
  const me = ++turn; stopVideo(); lock(true); show('photo'); $('cards').replaceChildren(); $('found').replaceChildren();
  try {
    let img; try { img = await createImageBitmap(blob); } catch { throw Error('that file is not a photo this browser can open'); }
    if (Math.max(img.width, img.height) > 1600) { const f = 1600 / Math.max(img.width, img.height); img = await createImageBitmap(img, { resizeWidth: Math.round(img.width * f), resizeHeight: Math.round(img.height * f), resizeQuality: 'high' }); }
    c.width = img.width; c.height = img.height; g.drawImage(img, 0, 0); say('Opening the photo');
    await RWD.need(['vehicles', 'helmet', 'plate', 'text'], say); say('Looking'); await new Promise(r => setTimeout(r, 30));
    const t0 = performance.now(), ds = await RWD.detect(img, img.width, img.height), px = pixels(img, img.width, img.height), n = {};
    const bikes = [...RW.riders(ds)].filter(([b]) => b.cls === 'motorcycle'), owned = new Set(bikes.flatMap(([, r]) => r));
    for (const r of owned) { r.bare = await RWD.bare(px, r.box); r.head = RWD.headBox(r.box); }
    const near = ds.filter(d => RW.VEHICLES.has(d.cls) && d.box[3] - d.box[1] >= 40).sort((a, b) => b.box[3] - b.box[1] - a.box[3] + a.box[1]).slice(0, 8); say('Reading number plates');
    for (const d of near) { const p = await RWD.plate(px, d.box); if (!p) continue; const v = new RW.PlateVote(); v.add(p); d.plate = { box: p.box, text: v.verdict(1) }; }
    if (me !== turn) return;
    window.last = { ds, bikes }; picture(img, ds, bikes, owned);
    const cards = bikes.map(([b, rs], i) => card(`Motorcycle ${i + 1}`, [...(rs.length ? [] : [['unsure', 'No rider seen']]),
      ...[...rs].sort((p, q) => p.box[0] - q.box[0]).map((r, k) => { const [k2, s] = SAY[verdict(r.bare)]; return [k2, rs.length > 1 ? `Rider ${k + 1}: ${s[0].toLowerCase() + s.slice(1)}` : s]; }),
      ...(rs.length ? [[rs.length > 2 ? 'no' : 'ok', rs.length > 2 ? `${rs.length} riders: the limit is 2` : `${rs.length} rider${rs.length > 1 ? 's' : ''} (limit 2)`]] : []), ...plateRow(b)]));
    for (const d of ds) if (d.plate && d.cls !== 'motorcycle') cards.push(card(NAME[d.cls], plateRow(d)));
    $('cards').replaceChildren(...cards); if (!cards.length) $('cards').append(el('p', 'No motorcycles or readable plates in this photo, so there is nothing to check.', 'dim'));
    ds.forEach(d => n[d.cls] = (n[d.cls] || 0) + 1);
    $('found').replaceChildren(...Object.entries(n).map(([k, v]) => { const e = el('li'); e.append(el('span', k === 'car' ? 'car or auto' : k), el('span', String(v))); return e; })); if (!ds.length) $('found').append(el('li', 'No vehicles or people'));
    say(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s, on your device.`);
  } catch (e) { say(`Sorry, ${e.message}.`); }
  lock(false);
}
const plateRow = d => d.plate ? [d.plate.text ? ['ok', `Plate reads ${d.plate.text}`] : ['unsure', 'Plate seen, but not readable']] : [];
function card(title, rows) { const e = el('div', '', 'card'), u = el('ul'); for (const [k, s] of rows) { const i = el('li', '', k); i.append(el('span', s)); u.append(i); if (k === 'no') e.classList.add('bad'); } e.append(el('h3', title), u); return e; }
function picture(img, ds, bikes, owned) {
  g.drawImage(img, 0, 0); const u = unit(), num = new Map(bikes.map(([b, r], i) => [b, [i + 1, r.length]]));
  for (const d of ds) {
    if (owned.has(d)) continue;                                  // riders are shown by their head
    const m = num.get(d), col = m && m[1] > 2 ? COL.red : m ? COL.sky : d.cls === 'person' ? '#ffd23f' : '#b9c4d6', [x1, , , y2] = d.box; frameBox(d.box, col, u); if (m) chip(`${m[0]}: ${m[1]} rider${m[1] === 1 ? '' : 's'}`, x1, y2, col, u);
  }
  for (const r of owned) { const v = verdict(r.bare), col = { bare: COL.red, helmet: COL.green }[v] || '#ffd23f', [x1, y1, , y2] = r.head; frameBox(r.head, col, u); chip({ bare: 'No helmet', helmet: 'Helmet' }[v] || 'Not sure', x1, y1 > u * 9 ? y1 - u * 9 : y2, col, u); }
  for (const d of ds) if (d.plate) { const [x1, y1, , y2] = d.plate.box, col = d.plate.text ? COL.green : '#ffd23f'; frameBox(d.plate.box, col, u); chip(d.plate.text || 'Not readable', x1, y2 + u * 10 < c.height ? y2 + u : y1 - u * 10, col, u); }
}

/* ---------------- a video ---------------- */
const FPS = 8, LIMIT = 60, v = document.createElement('video'); v.muted = true; v.playsInline = true; v.preload = 'auto';
const steps = Object.fromEntries([...document.querySelectorAll('.step')].map(e => [e.dataset.k, e]));
let pts = null, marks = [], on = {}, open = null, result = null, stopped = false, url = null, ready = false;
const SHAPE = () => ({ signal: [[.15, .6], [.85, .6], [.5, .8], [.8, .08], [.88, .28]], wrong: [[.15, .2], [.85, .2], [.95, .95], [.05, .95], [.5, .8], [.5, .4]], speed: [[.3, .85], [.7, .85], [.62, .45], [.38, .45]], parking: [[.65, .4], [.95, .4], [.95, .9], [.65, .9]] });
const auto = () => document.querySelector('[name=how]:checked').value === 'see';
function stopVideo() { v.pause(); ready = false; pts = null; result = null; grips(); }
const event = (name, ms = 8000) => new Promise((ok, no) => {
  const k = setTimeout(() => end(no, Error('this browser could not read the video')), ms), yes = () => end(ok), bad = () => end(no, Error('this browser cannot play that video. An MP4 (H.264) file works best'));
  const end = (f, x) => { clearTimeout(k); v.removeEventListener(name, yes); v.removeEventListener('error', bad); f(x); }; v.addEventListener(name, yes); v.addEventListener('error', bad);
});
async function seek(t) { const e = event('seeked'); v.currentTime = Math.min(Math.max(0, t), Math.max(0, v.duration - .02)); await e; }
async function video(src, preset) {
  const me = ++turn; stopVideo(); lock(true); say('Opening the video');
  try {
    const e = event('loadeddata', 20000); v.src = src; v.load(); await e;
    if (!isFinite(v.duration)) { const d = event('durationchange'); v.currentTime = 1e7; await d; }            // some recordings do not store their length
    if (!isFinite(v.duration) || !v.videoWidth) throw Error('that file has no readable video');
    if (me !== turn) return;
    c.width = v.videoWidth; c.height = v.videoHeight; $('seek').max = v.duration; pts = { ...SHAPE(), ...(preset ? preset.pts : {}) }; marks = preset ? [...preset.marks] : [];
    on = { signal: true, wrong: false, speed: false, parking: false, riders: !preset, plates: false }; open = 'signal'; document.querySelector('[name=how][value=set]').checked = true;
    await seek(0); ready = true; lock(false); mode('setup'); say(preset ? 'The line and light are already set. Press "Check this video".' : 'Choose what to check, and mark it on the picture.');
  } catch (x) { stopVideo(); lock(false); show('test'); say(`Sorry, ${x.message}.`); }
}
const windowed = () => { const s = v.duration > LIMIT ? Math.min(v.currentTime, v.duration - 1) : 0; return [s, Math.min(v.duration, s + LIMIT)]; };

/* the light */
const setState = t => { let r = { state: 'unknown', since: 0 }; for (const m of marks) if (m.t <= t + 1e-6) r = { state: m.s, since: m.t }; return r; };
function readLight() {
  const [, , , l, m] = pts.signal, x = Math.min(l[0], m[0]) * c.width, y = Math.min(l[1], m[1]) * c.height, w = Math.max(2, Math.abs(l[0] - m[0]) * c.width), h = Math.max(2, Math.abs(l[1] - m[1]) * c.height);
  const f = Math.min(1, 160 / Math.max(w, h)), k = readLight.k || (readLight.k = document.createElement('canvas')); k.width = Math.max(1, Math.round(w * f)); k.height = Math.max(1, Math.round(h * f));
  const q = k.getContext('2d', { willReadFrequently: true }); q.drawImage(v, x, y, w, h, 0, 0, k.width, k.height); return RW.lightColour(q.getImageData(0, 0, k.width, k.height).data);
}
function light(s, t) { marks = marks.filter(m => Math.abs(m.t - t) > .05); marks.push({ t: t < .1 ? 0 : t, s }); marks.sort((a, b) => a.t - b.t); marks = marks.filter((m, i) => !i || m.s !== marks[i - 1].s); draw(); }

/* the handles on the picture */
const at = p => [p[0] * c.width, p[1] * c.height];
const GRIPS = { signal: [['Stop line, first end'], ['Stop line, second end'], ['The side traffic comes from', COL.sky, 'Traffic comes from here'], ['Traffic light, top left corner', '#ffd23f', '', 1], ['Traffic light, bottom right corner', '#ffd23f', '', 1]],
  wrong: [...[1, 2, 3, 4].map(i => [`Lane corner ${i}`]), ['Start of the arrow', COL.sky], ['Tip of the arrow', COL.sky, 'Right way']], speed: [1, 2, 3, 4].map(i => [`Road corner ${i}`]), parking: [1, 2, 3, 4].map(i => [`No-parking corner ${i}`]) };
function grips() {
  document.querySelectorAll('.grip').forEach(e => e.remove()); if (!pts || !open || !on[open] || !GRIPS[open] || $('p-setup').hidden) return;
  GRIPS[open].forEach(([name, col, tag, square], i) => {
    if (open === 'signal' && i > 2 && !auto()) return;
    const e = el('button', '', 'grip' + (square ? ' square' : '')); e.type = 'button'; e.dataset.i = i; e.setAttribute('aria-label', `${name}. Drag, or use the arrow keys`); if (col) e.style.setProperty('--c', col); if (tag) e.append(el('span', tag));
    const put = (x, y) => { pts[open][i] = [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))]; draw(); };
    e.onpointerdown = p => { e.setPointerCapture(p.pointerId); p.preventDefault(); e.focus(); };
    e.onpointermove = p => { if (e.hasPointerCapture(p.pointerId)) { const r = c.getBoundingClientRect(); put((p.clientX - r.left) / r.width, (p.clientY - r.top) / r.height); } };
    e.onkeydown = p => { const d = { ArrowLeft: [-.01, 0], ArrowRight: [.01, 0], ArrowUp: [0, -.01], ArrowDown: [0, .01] }[p.key]; if (d) { p.preventDefault(); const q = pts[open][i]; put(q[0] + d[0], q[1] + d[1]); } };
    $('stage').append(e);
  });
}
function arrow(a, b, u) { const k = Math.atan2(b[1] - a[1], b[0] - a[0]); g.strokeStyle = g.fillStyle = COL.sky; g.lineWidth = u * 1.5; line(a, b); g.beginPath(); g.moveTo(...b); for (const q of [2.6, -2.6]) g.lineTo(b[0] + u * 7 * Math.cos(k + q), b[1] + u * 7 * Math.sin(k + q)); g.fill(); }
function shapes(u, now, editing) {
  const area = (p, col, dim) => { g.beginPath(); p.forEach((q, i) => i ? g.lineTo(...q) : g.moveTo(...q)); g.closePath(); g.globalAlpha = dim ? .5 : 1; g.strokeStyle = col; g.lineWidth = u; g.stroke(); g.globalAlpha = editing && !dim ? .14 : .07; g.fillStyle = col; g.fill(); g.globalAlpha = 1; };
  for (const [k, col] of [['wrong', COL.sky], ['speed', '#c4b5fd'], ['parking', '#f5c442']]) if (on[k]) {
    const p = pts[k].map(at), dim = !editing || open !== k; area(p.slice(0, 4), col, dim); if (k === 'wrong') { if (!dim) { g.strokeStyle = COL.sky; g.lineWidth = u * 1.5; line(p[4], p[5]); } arrow(p[4], dim ? p[5] : p[4].map((q, i) => q + (p[5][i] - q) * .62), u); }
    if (k === 'speed' && !dim) { const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; for (const [i, id] of [[0, 'v-w'], [1, 'v-l']]) { const [x, y] = mid(p[i], p[i + 1]); chip(`${i + 1}: ${$(id).value || '?'} m`, x - u * 8, y - u * 4.5, col, u); } }
  }
  if (!on.signal) return;
  const [A, B, F, l, m] = pts.signal.map(at); g.lineCap = 'round'; g.strokeStyle = '#06121f'; g.lineWidth = u * 3; line(A, B); g.strokeStyle = now === 'unknown' ? '#fff' : COL[now]; g.lineWidth = u * 1.6; line(A, B);
  if (editing && open === 'signal') {                             // the arrow shows which way traffic goes
    const d = [B[0] - A[0], B[1] - A[1]], L = Math.hypot(...d) || 1, n = [-d[1] / L, d[0] / L], k = (F[0] - A[0]) * n[0] + (F[1] - A[1]) * n[1]; arrow(F, [F[0] - n[0] * k * .82, F[1] - n[1] * k * .82], u);
    if (auto()) { frameBox([l[0], l[1], m[0], m[1]], '#ffd23f', u); $('reads').textContent = now === 'unknown' ? 'not lit' : now; }
  }
}
function sampleAt(t) { if (!result || !result.samples.length) return null; const i = Math.round((t - result.start) * FPS); return i < 0 || i >= result.samples.length ? null : result.samples[i]; }
function draw() {
  if (!pts) return; const t = v.currentTime, u = unit(), s = sampleAt(t); g.drawImage(v, 0, 0, c.width, c.height);
  const now = !on.signal ? 'unknown' : s ? s.signal : auto() ? (ready ? readLight() : 'unknown') : setState(t).state; shapes(u, now, !$('p-setup').hidden);
  if (s) {
    if (on.signal) chip(now === 'unknown' ? 'Light: not known' : `Light: ${now}`, u * 3, u * 3, COL[now], u);
    for (const b of s.tracks) {
      const bad = result.cases.filter(q => q.root === b.root && t >= (q.type === 'illegal_parking' ? q.at : q.t) - .06), ok = result.legal.find(q => q.root === b.root && t >= q.t - .06), [x1, y1] = b.box; if (b.cls === 'person' && !bad.length) continue;
      frameBox(b.box, bad.length ? COL.red : ok ? COL.green : COL.plain, bad.length ? u * 1.6 : u); const up = i => y1 - u * 9 * (i + 1);
      bad.forEach((q, i) => chip(WHAT[q.type] + (q.kmh ? `: ${Math.round(q.kmh)} km/h` : ''), x1, up(i), COL.red, u)); if (!bad.length && (ok || b.kmh)) chip([ok ? ok.signal === 'unknown' ? 'Crossed' : `Crossed on ${ok.signal}` : '', b.kmh ? `${Math.round(b.kmh)} km/h` : ''].filter(Boolean).join(', '), x1, up(0), ok ? COL.green : COL.plain, u);
    }
  }
  for (const e of document.querySelectorAll('.grip')) { const p = pts[open][e.dataset.i]; e.style.left = 100 * p[0] + '%'; e.style.top = 100 * p[1] + '%'; e.classList.toggle('flip', p[0] > .55); }
  $('seek').value = t; $('clock').textContent = `${clock(t)} / ${clock(v.duration || 0)}`; strip();
  if (!busy) { $('span').hidden = !(v.duration > LIMIT); if (v.duration > LIMIT) { const [a, b] = windowed(); $('span').textContent = `Long clip: it checks one minute, from the slider's position (${clock(a)} to ${clock(b)}).`; } }
}
function strip() {
  const D = v.duration || 1, off = '#26344f', parts = !on.signal ? [] : result ? result.samples.map((s, i) => [result.start + i / FPS, s.signal]) : auto() ? [] : marks.map(m => [m.t, m.s]), stops = []; let prev = 'unknown'; const col = s => s === 'unknown' ? off : COL[s];
  for (const [t, s] of parts) if (s !== prev) { const p = (100 * t / D).toFixed(2) + '%'; stops.push(`${col(prev)} ${p}`, `${col(s)} ${p}`); prev = s; }
  $('strip').style.background = stops.length ? `linear-gradient(90deg,${stops[0].split(' ')[0]} 0%,${stops.join(',')},${col(prev)} 100%)` : '';
  $('marks').textContent = marks.length ? marks.map(m => `${m.s[0].toUpperCase() + m.s.slice(1)} from ${fine(m.t)}`).join(', ') : 'Nothing set yet.'; $('clear').hidden = !marks.length;
}
function panel() { for (const [k, e] of Object.entries(steps)) { e.classList.toggle('on', !!on[k]); e.classList.toggle('open', !!on[k] && open === k); e.querySelector('input').checked = !!on[k]; } $('set').hidden = auto(); $('see').hidden = !auto(); grips(); draw(); }
function mode(m) { show(m); $('play').textContent = 'Play'; m === 'setup' ? panel() : (grips(), draw()); }

/* the check */
async function check() {
  if (!Object.values(on).some(Boolean)) return say('First tick at least one check.');
  const how = auto(); if (on.signal && !how && !marks.some(m => m.s === 'red')) { open = 'signal'; panel(); return say('First set when the light is red: move the slider, then press Red.'); }
  const num = i => { const e = $(i); if (!e.checkValidity() || !e.value) { e.focus(); throw Error(`please check the number for "${e.parentElement.firstChild.textContent}"`); } return +e.value; };
  const me = ++turn, [start, end] = windowed(), W = c.width, H = c.height, k = 1280 / Math.max(W, H), px = p => [p[0] * W * k, p[1] * H * k];
  try {
    const cars = new RW.ByteTrack(), people = new RW.ByteTrack(), store = new RW.Store(), sig = new RW.Signal(3), once = new RW.Cases(), votes = new Map(), quad = q => pts[q].slice(0, 4).map(px);
    const red = on.signal && new RW.RedLight({ p1: px(pts.signal[0]), p2: px(pts.signal[1]), from: px(pts.signal[2]) });
    const wrong = on.wrong && new RW.WrongWay([{ polygon: quad('wrong'), direction: [0, 1].map(i => px(pts.wrong[5])[i] - px(pts.wrong[4])[i]) }]), park = on.parking && new RW.Parking([{ polygon: quad('parking'), limit: num('v-stop') }]);
    const w = on.speed && num('v-w'), l = on.speed && num('v-l'), speed = on.speed && new RW.Overspeed({ image: quad('speed'), world: [[0, 0], [w, 0], [w, l], [0, l]], limit: num('v-max') }), triple = on.riders && new RW.TripleRiding(), helmet = on.riders && new RW.NoHelmet();
    if (speed && !speed.H) throw Error('the four road corners must form a rectangle seen from the side');
    v.pause(); lock(true); mode('work'); say('Starting'); stopped = false; $('eta').textContent = ''; $('bar2').firstChild.style.width = 0;
    await RWD.need(['vehicles', ...(on.riders ? ['helmet'] : []), ...(on.plates ? ['plate', 'text'] : [])], say, true);
    const n = Math.max(1, Math.floor((end - start) * FPS)), samples = [], cases = [], t0 = performance.now(); result = { start, samples, cases, legal: red ? red.legal : [], votes, k, speeds: speed ? speed.speeds : new Map() }; say('Reading the video');
    for (let i = 0; i < n && !stopped; i++) {
      const t = start + i / FPS; await seek(t); const all = await RWD.detect(v, W, H, .1), one = [];
      for (const d of all) if (d.cls === 'person' || d.cls === 'bicycle' ? on.riders : RW.VEHICLES.has(d.cls) && !one.some(o => RW.VEHICLES.has(o.cls) && RW.iou(o.box, d.box) > .7)) one.push(d);   // a van seen as car and truck is one vehicle
      const big = one.map(d => ({ ...d, box: d.box.map(q => q * k) })), pick = (bt, z, f) => bt.update(big.filter(f)).map(d => ({ ...d, id: 2 * d.id + z })), seen = [...pick(cars, 0, d => d.cls !== 'person'), ...pick(people, 1, d => d.cls === 'person')], live = store.update(seen, t);
      if (on.signal && how) sig.update(readLight(), t); const s = how ? sig : setState(t), fresh = [], real = b => b.map(q => q / k);
      if (red) fresh.push(...red.update(live, s, t).map(q => ({ ...q, type: 'red_light', root: store.tracks.get(q.id).root })));
      if (wrong) fresh.push(...once.add(wrong.update(live, t))); if (park) fresh.push(...once.add(park.update(live, t))); if (speed) fresh.push(...once.add(speed.update(live, t)));
      let shot; const image = () => shot || (shot = pixels(v, W, H));
      if (on.riders) { fresh.push(...once.add(triple.update(seen, live, t))); const who = helmet.ask(seen, live), bare = []; for (const r of who) bare.push(await RWD.bare(image(), real(r.src.box))); fresh.push(...once.add(helmet.update(who, bare, live, t))); }
      if (on.plates && i % 2 === 0) {                              // the two nearest vehicles, every other frame
        for (const tr of live.filter(q => RW.VEHICLES.has(q.cls) && (q.box[3] - q.box[1]) / k >= 40).sort((a, b) => b.box[3] - b.box[1] - a.box[3] + a.box[1]).slice(0, 2)) { const p = await RWD.plate(image(), real(tr.shape)); if (!votes.has(tr.root)) votes.set(tr.root, new RW.PlateVote()); if (p) votes.get(tr.root).add(p); }
      }
      for (const q of fresh) q.box = (store.tracks.get(q.id) || { shape: q.box }).shape; cases.push(...fresh); samples.push({ signal: on.signal ? s.state : 'unknown', tracks: live.map(r => ({ root: r.root, cls: r.cls, box: real(r.shape), kmh: speed && speed.speeds.get(r.id) ? speed.speeds.get(r.id).kmh : 0 })) });
      draw(); $('bar2').firstChild.style.width = 100 * (i + 1) / n + '%'; const left = (performance.now() - t0) / (i + 1) * (n - i - 1) / 1000;
      $('eta').textContent = i < 3 ? 'Measuring the speed' : left > 90 ? `About ${Math.round(left / 60)} minutes left` : `About ${Math.max(1, Math.round(left / 5) * 5)} seconds left`; await new Promise(r => setTimeout(r, 0));
    }
    await report(); window.lastVideo = result;
  } catch (x) { result = null; if (me === turn && pts) mode('setup'); say(`Sorry, ${x.message}.`); }
  lock(false);
}
const detail = q => ({ red_light: () => `${q.red.toFixed(1)} s after the light turned red`, wrong_way: () => 'Driving against the arrow', overspeed: () => `${Math.round(q.kmh)} km/h (${Math.round(q.lo)} to ${Math.round(q.hi)}), limit ${q.limit}`, illegal_parking: () => `Stood there for more than ${q.limit} s`, triple_riding: () => `${q.riders} riders seen`, no_helmet: () => 'Judged over several frames' })[q.type]();
async function report() {
  const r = result, seen = new Set(r.cases.filter(q => q.type === 'red_light').map(q => q.root)), plates = new Map([...r.votes].map(([k, q]) => [k, q.verdict()])); r.plates = plates; r.legal = r.legal.filter(q => !seen.has(q.root) && seen.add(q.root)); r.cases.sort((a, b) => a.t - b.t);
  $('head').textContent = r.cases.length ? some(r.cases.length, 'violation found', 'violations found') : 'No violations found'; $('cases').replaceChildren();
  for (const q of r.cases) {
    await seek(q.type === 'illegal_parking' ? q.at : q.t); const [x1, y1, x2, y2] = q.box.map(z => z / r.k), s = Math.max(x2 - x1, y2 - y1) * 1.25, th = el('canvas'); th.width = th.height = 168; th.getContext('2d').drawImage(v, (x1 + x2 - s) / 2, (y1 + y2 - s) / 2, s, s, 0, 0, 168, 168);
    const b = el('button', '', 'case'), d = el('span'); b.type = 'button'; d.append(el('b', WHAT[q.type]), el('br'), `${NAME[q.cls]} at ${fine(q.t)}. ${detail(q)}.${plates.get(q.root) ? ` Plate: ${plates.get(q.root)}.` : ''}`); b.append(th, d);
    b.onclick = async () => { v.pause(); await seek(Math.max(r.start, q.t - 1.5)); play(); }; $('cases').append(b);
  }
  const n = s => r.legal.filter(q => q.signal === s).length, read = [...plates.values()].filter(Boolean), moving = new Map([...r.speeds.values()].map(s => [s.root, s]));
  const rows = [some(n('green'), 'vehicle crossed on green', 'vehicles crossed on green'), some(n('amber'), 'vehicle crossed on amber', 'vehicles crossed on amber'), some(n('red'), 'vehicle crossed just as it turned red: not flagged', 'vehicles crossed just as it turned red: not flagged'), some(n('unknown'), 'vehicle crossed while the light was not known', 'vehicles crossed while the light was not known'),
    moving.size ? `Speed when last seen: ${[...moving.values()].map(s => `${Math.round(s.kmh)} ± ${Math.max(1, Math.round((s.hi - s.lo) / 2))}`).join(', ')} km/h` : '', on.plates ? read.length ? `Plates read: ${read.join(', ')}` : 'No plate was clear enough to read' : ''].filter(Boolean);
  $('tally').replaceChildren(...rows.map(t => el('li', t))); const dark = r.samples.filter(s => s.signal === 'unknown').length / Math.max(1, r.samples.length);
  $('warn').textContent = [stopped ? 'Stopped early, so later vehicles were not checked.' : '', on.signal && dark > .2 ? `The light was not known for ${Math.round(100 * dark)}% of the clip.` : '', on.signal && !r.cases.some(q => q.type === 'red_light') && !r.legal.length ? 'No vehicle crossed the stop line from the marked side.' : ''].filter(Boolean).join(' ');
  await seek(r.cases.length ? Math.max(r.start, r.cases[0].t + .4) : r.start); mode('done'); say(stopped ? 'Stopped.' : 'Done, on your device.');
}
async function play() {
  if (!v.paused) { v.pause(); return; }
  if (v.duration - v.currentTime < .1) await seek(result ? result.start : 0);
  try { await v.play(); } catch { return; }
  $('play').textContent = 'Pause'; const tick = () => { draw(); if (!v.paused && !v.ended) requestAnimationFrame(tick); else $('play').textContent = 'Play'; }; tick();
}

/* ---------------- buttons ---------------- */
const seed = () => Math.floor(Math.random() * 1e6);
$('full').onclick = $('again').onclick = () => fullTest(seed()); $('go').onclick = check; $('stop').onclick = () => stopped = true;
$('edit').onclick = () => { v.pause(); result = null; mode('setup'); say('Change what you need, then check again.'); };
v.addEventListener('seeked', () => { if (!busy) draw(); }); $('play').onclick = play; $('seek').oninput = e => { v.pause(); v.currentTime = +e.target.value; };
$('clear').onclick = () => { marks = []; draw(); }; document.querySelectorAll('[data-s]').forEach(b => b.onclick = () => light(b.dataset.s, v.currentTime)); document.querySelectorAll('[name=how]').forEach(r => r.onchange = panel); for (const i of ['v-w', 'v-l']) $(i).oninput = draw;
for (const [k, e] of Object.entries(steps)) { e.querySelector('input').onchange = q => { on[k] = q.target.checked; if (on[k]) open = k; else if (open === k) open = Object.keys(GRIPS).find(z => on[z]) || null; panel(); }; const b = e.querySelector(':scope>.plain'); if (b) b.onclick = () => { open = k; panel(); }; }
function take(f) { if (!f || busy) return; if (f.type.startsWith('image/')) return photo(f); if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(f); video(url); }
$('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; take(f); };
$('s-video').onclick = () => video('assets/signal_sample.mp4', { pts: { signal: [[.06, .74], [.6, .74], [.33, .93], [.8, .08], [.88, .28]] }, marks: [{ t: 0, s: 'green' }, { t: 5.5, s: 'red' }] });
$('s-photo').onclick = async () => { try { photo(await (await fetch('assets/plate_sample.jpg')).blob()); } catch { say('Sorry, the sample could not be downloaded.'); } };
const st = $('stage'); for (const n of ['dragenter', 'dragover']) st.addEventListener(n, e => { e.preventDefault(); st.classList.add('over'); }); for (const n of ['dragleave', 'drop']) st.addEventListener(n, e => { e.preventDefault(); st.classList.remove('over'); }); st.addEventListener('drop', e => take(e.dataTransfer.files[0]));
addEventListener('resize', () => { if (busy) return; draw(); if (shown && !$('p-test').hidden) RWT.draw(g, shown, shown.t, sheet, flags); });
list(null); { const im = new Image(); im.onload = () => { sheet = im; if (!turn) { const t = shown = new RWT.FullTest(7); while (t.n < 25 * 17.4) t.step(); RWT.draw(g, t, t.t, sheet, flags); } }; im.src = 'assets/sprites.png'; }
