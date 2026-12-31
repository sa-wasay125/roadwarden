/* RoadWarden's tracker and red-light rule, for the browser.
   A port of roadwarden/{bytetrack,tracks,sprt,signal}.py and rules/red_light.py.
   tests/test_web_engine.py feeds both versions the same traffic and compares every decision. */
(function (root) {
'use strict';
const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
const iou = (a, b) => {
  const i = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return i / Math.max(area(a) + area(b) - i, 1e-9);
};

/* ---- one constant-velocity Kalman filter per axis: state [p, v], covariance [a, b; b, d] ---- */
class Axis {
  constructor(p, P, V) { this.p = p; this.v = 0; this.a = P; this.b = 0; this.d = V; }
  predict(dt, qa, qb, qd) {
    this.p += dt * this.v;
    this.a += 2 * dt * this.b + dt * dt * this.d + qa; this.b += dt * this.d + qb; this.d += qd;
  }
  correct(z, r) {
    const s = this.a + r, k = this.a / s, l = this.b / s, e = z - this.p;
    this.p += k * e; this.v += l * e;
    this.d -= l * this.b; this.b *= 1 - k; this.a *= 1 - k;
  }
}

/* ---- best one-to-one pairs (Hungarian method on a square matrix) ---- */
function assign(cost) {
  const n = cost.length, u = new Float64Array(n + 1), v = new Float64Array(n + 1), p = new Int32Array(n + 1), way = new Int32Array(n + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i; let j0 = 0;
    const min = new Float64Array(n + 1).fill(Infinity), used = new Uint8Array(n + 1);
    do {
      used[j0] = 1; const i0 = p[j0]; let d = Infinity, j1 = 0;
      for (let j = 1; j <= n; j++) if (!used[j]) {
        const c = cost[i0 - 1][j - 1] - u[i0] - v[j];
        if (c < min[j]) { min[j] = c; way[j] = j0; }
        if (min[j] < d) { d = min[j]; j1 = j; }
      }
      for (let j = 0; j <= n; j++) if (used[j]) { u[p[j]] += d; v[j] -= d; } else min[j] -= d;
      j0 = j1;
    } while (p[j0]);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const row = new Int32Array(n); for (let j = 1; j <= n; j++) row[p[j] - 1] = j - 1;
  return row;
}
function match(cost, n, m, limit) {
  const pairs = [], ui = new Set(Array(n).keys()), uj = new Set(Array(m).keys());
  if (n && m) {
    const N = n + m, big = [];
    for (let i = 0; i < N; i++) { const r = new Float64Array(N); for (let j = 0; j < N; j++) r[j] = i < n ? (j < m ? (cost[i][j] <= limit ? cost[i][j] : 1e6) : limit / 2) : j < m ? limit / 2 : 0; big.push(r); }
    assign(big).forEach((j, i) => { if (i < n && j < m) { pairs.push([i, j]); ui.delete(i); uj.delete(j); } });
  }
  return [pairs, [...ui], [...uj]];
}

/* ---- ByteTrack: follow boxes from frame to frame ---- */
const TENTATIVE = 0, ACTIVE = 1, LOST = 2, POS = 1 / 20, VEL = 1 / 160, sq = x => x * x;
class BoxTrack {
  constructor(id, d, frame, state) {
    const [x1, y1, x2, y2] = d.box, h = Math.max(y2 - y1, 1e-6);
    Object.assign(this, { id, state, start: frame, seen: frame, conf: d.conf, cls: d.cls });
    this.f = [[x1 + (x2 - x1) / 2, 1], [y1 + (y2 - y1) / 2, 1], [(x2 - x1) / h, 0], [h, 1]]
      .map(([p, s]) => new Axis(p, s ? sq(2 * POS * h) : 1e-4, s ? sq(10 * VEL * h) : 1e-10));
  }
  predict() {
    if (this.state !== ACTIVE) this.f[3].v = 0;
    const h = this.f[3].p;
    this.f.forEach((f, i) => i === 2 ? f.predict(1, 1e-4, 0, 1e-10) : f.predict(1, sq(POS * h), 0, sq(VEL * h)));
  }
  update(d, frame) {
    const [x1, y1, x2, y2] = d.box, h0 = this.f[3].p, h = Math.max(y2 - y1, 1e-6);
    [x1 + (x2 - x1) / 2, y1 + (y2 - y1) / 2, (x2 - x1) / h, h].forEach((z, i) => this.f[i].correct(z, i === 2 ? 1e-2 : sq(POS * h0)));
    this.conf = d.conf; this.cls = d.cls; this.seen = frame; this.state = ACTIVE;
  }
  get box() { const [x, y, a, h] = this.f.map(f => f.p); return [x - a * h / 2, y - h / 2, x + a * h / 2, y + h / 2]; }
}
class ByteTrack {
  constructor({ high = 0.30, low = 0.10, fresh = 0.40, buffer = 60, limit = 0.80 } = {}) {
    Object.assign(this, { high, low, fresh, buffer, limit, tracks: [], frame: 0, next: 0 });
  }
  update(dets) {
    this.frame++; this.tracks.forEach(t => t.predict());
    const join = (ts, ds, limit, fuse) => {
      const b = ts.map(t => t.box), cost = b.map(q => ds.map(d => 1 - iou(q, d.box) * (fuse ? d.conf : 1)));
      const [pairs, ui, uj] = match(cost, ts.length, ds.length, limit);
      for (const [i, j] of pairs) ts[i].update(ds[j], this.frame);
      return [ui.map(i => ts[i]), uj.map(j => ds[j])];
    };
    let sure = dets.filter(d => d.conf >= this.high), rest, unproven;
    const weak = dets.filter(d => d.conf > this.low && d.conf < this.high);
    [rest, sure] = join(this.tracks.filter(t => t.state !== TENTATIVE), sure, this.limit, true);
    [rest] = join(rest.filter(t => t.state === ACTIVE), weak, 0.5, false);
    rest.forEach(t => t.state = LOST);
    [unproven, sure] = join(this.tracks.filter(t => t.state === TENTATIVE), sure, 0.7, true);
    const dead = new Set(unproven);
    this.tracks = this.tracks.filter(t => !dead.has(t) && !(t.state === LOST && this.frame - t.seen > this.buffer));
    for (const d of sure) if (d.conf >= this.fresh) this.tracks.push(new BoxTrack(++this.next, d, this.frame, this.frame === 1 ? ACTIVE : TENTATIVE));
    const dup = new Set(), lost = this.tracks.filter(t => t.state === LOST);
    for (const a of this.tracks) if (a.state === ACTIVE) for (const b of lost) if (iou(a.box, b.box) > 0.85) dup.add(a.seen - a.start > b.seen - b.start ? b : a);
    this.tracks = this.tracks.filter(t => !dup.has(t));
    return this.tracks.filter(t => t.state === ACTIVE && t.seen === this.frame).map(t => ({ id: t.id, cls: t.cls, box: t.box, conf: t.conf }));
  }
}

/* ---- each vehicle's smoothed ground point (bottom middle of its box), speed and history ---- */
class Ground {
  constructor(x, y, vx = 0, vy = 0) { this.x = new Axis(x, 9, 400); this.y = new Axis(y, 9, 400); this.x.v = vx; this.y.v = vy; }
  step(x, y, dt) {
    dt = Math.max(dt, 1e-3); const q = 2000;
    for (const [f, z] of [[this.x, x], [this.y, y]]) { f.predict(dt, q * dt ** 4 / 4, q * dt ** 3 / 2, q * dt * dt); f.correct(z, 9); }
  }
}
const kind = c => c === 'person' ? c : c === 'motorcycle' || c === 'bicycle' ? 'two-wheeler' : 'vehicle';
class Store {
  constructor() { this.tracks = new Map(); }
  update(dets, t) {
    const live = [], ids = new Set(dets.map(d => d.id));
    for (const d of dets) {
      const gx = (d.box[0] + d.box[2]) / 2, gy = d.box[3]; let tr = this.tracks.get(d.id); const isNew = !tr;
      if (isNew) this.tracks.set(d.id, tr = { id: d.id, root: d.id, kf: new Ground(gx, gy), votes: {}, last: t });
      else {
        const gap = t - tr.last;
        if (gap > 0.25) tr.kf = new Ground(gx, gy, (gx - tr.kf.x.p) / gap, (gy - tr.kf.y.p) / gap); else tr.kf.step(gx, gy, gap);
        tr.last = t;
      }
      tr.votes[d.cls] = (tr.votes[d.cls] || 0) + d.conf; tr.box = d.box; tr.conf = d.conf;
      tr.cls = Object.keys(tr.votes).reduce((a, b) => tr.votes[b] > tr.votes[a] ? b : a);
      if (isNew) this.relink(tr, d.cls, ids, t);
      live.push(tr);
    }
    for (const [k, v] of this.tracks) if (t - v.last > 2) this.tracks.delete(k);
    return live;
  }
  relink(tr, cls, ids, t) {          // a new ID on the spot where one just vanished is the same vehicle
    const h = tr.box[3] - tr.box[1]; let best = null, bd = 0.5 * h;
    for (const o of this.tracks.values()) {
      const gap = t - o.last; if (ids.has(o.id) || !(gap > 0 && gap <= 2) || kind(o.cls) !== kind(cls)) continue;
      const r = h / Math.max(o.box[3] - o.box[1], 1e-6); if (r < 0.7 || r > 1.43) continue;
      for (const k of [0, 1]) {
        const d = Math.hypot(o.kf.x.p + k * gap * o.kf.x.v - tr.kf.x.p, o.kf.y.p + k * gap * o.kf.y.v - tr.kf.y.p);
        if (d < bd) { best = o; bd = d; }
      }
    }
    if (best) tr.root = best.root;
  }
}

/* ---- sequential test: add up evidence until it is strong enough ---- */
class SPRT {
  constructor(alpha = 0.01, beta = 0.05) { this.up = Math.log((1 - beta) / alpha); this.low = Math.log(beta / (1 - alpha)); this.llr = 0; this.n = 0; this.done = false; }
  update(yes, w) {
    if (this.done) return;
    this.llr = Math.max(this.low, this.llr + Math.max(0, Math.min(1, w)) * (yes ? 1 : -1) * Math.log(0.85 / 0.15)); this.n++;
    this.done = this.llr >= this.up;
  }
  get confidence() { return 1 / (1 + Math.exp(-this.llr)); }
}

/* ---- the light: majority of the last few readings ---- */
class Signal {
  constructor(n = 1) { this.n = n; this.buf = []; this.state = 'unknown'; this.since = 0; }
  update(raw, t) {
    this.buf.push(raw); if (this.buf.length > this.n) this.buf.shift();
    const c = {}; this.buf.forEach(s => c[s] = (c[s] || 0) + 1);
    const top = Object.keys(c).reduce((a, b) => c[b] > c[a] ? b : a), next = c[top] > this.buf.length >> 1 ? top : this.state;
    if (next !== this.state) { this.state = next; this.since = t; }
    return this.state;
  }
}
/* Colour of a traffic light from RGBA pixels, with OpenCV's HSV scale as in signal.py */
function lightColour(px) {
  let r = 0, a = 0, g = 0; const n = px.length / 4;
  for (let i = 0; i < px.length; i += 4) {
    const R = px[i], G = px[i + 1], B = px[i + 2], v = Math.max(R, G, B), d = v - Math.min(R, G, B);
    if (v <= 140 || 255 * d / v <= 90) continue;
    let h = v === R ? (G - B) / d : v === G ? 2 + (B - R) / d : 4 + (R - G) / d; h = Math.round(((h + 6) % 6) * 30) % 180;
    if (h <= 10 || h >= 165) r++; else if (h <= 35) a++; else if (h >= 45 && h <= 95) g++;
  }
  const m = Math.max(r, a, g); return m / n < 0.02 ? 'unknown' : m === r ? 'red' : m === a ? 'amber' : 'green';
}

/* ---- the rule: approach, cross on red, keep going ---- */
const VEHICLES = new Set(['car', 'motorcycle', 'bus', 'truck']);
class RedLight {
  /* line {p1, p2, from} in pixels of a picture 1280 wide or tall; `from` is any point where traffic comes from */
  constructor(line, { margin = 6, grace = 0.5, depth = 0.3, still = 0.25, patience = 3 } = {}) {
    Object.assign(this, { line, margin, grace, depth, still, patience, state: new Map(), fired: new Set(), flagged: new Map(), legal: [] });
    this.sign = this.side(line.from) >= 0 ? 1 : -1;
  }
  side([x, y]) { const { p1, p2 } = this.line, dx = p2[0] - p1[0], dy = p2[1] - p1[1]; return ((x - p1[0]) * dy - (y - p1[1]) * dx) / (Math.hypot(dx, dy) || 1); }
  beside([x, y]) { const { p1, p2 } = this.line, dx = p2[0] - p1[0], dy = p2[1] - p1[1], L = Math.hypot(dx, dy) || 1, k = ((x - p1[0]) * dx + (y - p1[1]) * dy) / L, s = 4 * this.margin; return k >= -s && k <= L + s; }
  update(tracks, signal, t) {
    const out = [], m = this.margin;
    for (const tr of tracks) {
      if (!VEHICLES.has(tr.cls) || this.fired.has(tr.id)) continue;
      let st = this.state.get(tr.id); if (!st) this.state.set(tr.id, st = { side: null, test: null });
      st.last = t;
      const p = [tr.kf.x.p, tr.kf.y.p], a = this.sign * this.side(p), now = a > m ? 'approach' : a < -m ? 'past' : st.side;
      if (st.side === 'approach' && now === 'past' && this.beside(p)) {
        const red = t - signal.since;
        if (signal.state === 'red' && red >= this.grace) { st.test = new SPRT(); st.cross = { t, red, box: tr.box }; }
        else this.legal.push({ t, id: tr.id, root: tr.root, cls: tr.cls, signal: signal.state });
      }
      st.side = now;
      const s = st.test; if (!s) continue;
      const h = tr.box[3] - tr.box[1], deep = a < -Math.max(m, this.depth * h);
      if (deep) s.update(true, tr.conf); else if (a > m) s.update(false, tr.conf);
      const moving = Math.hypot(tr.kf.x.v, tr.kf.y.v) >= this.still * h;
      if (!s.done && (!deep && !moving || t - st.cross.t > this.patience)) { st.test = null; continue; }
      if (s.done) {
        this.fired.add(tr.id);
        if (!this.flagged.has(tr.root)) this.flagged.set(tr.root, tr.id);
        if (this.flagged.get(tr.root) === tr.id) out.push({ id: tr.id, cls: tr.cls, t: st.cross.t, red: st.cross.red, box: st.cross.box, at: t, confidence: s.confidence });
      } else if (s.llr <= s.low) st.test = null;
    }
    for (const [k, s] of this.state) if (t - s.last > 5) this.state.delete(k);
    return out;
  }
}
const api = { iou, assign, ByteTrack, Store, SPRT, Signal, RedLight, lightColour, VEHICLES };
if (typeof module !== 'undefined') module.exports = api; else root.RW = api;
})(this);
