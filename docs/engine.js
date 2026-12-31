/* RoadWarden's tracker, six rules and plate vote, for the browser.
   A port of roadwarden/{bytetrack,tracks,sprt,signal,association,speed,plates}.py and rules/*.py.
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
    Object.assign(this, { id, state, start: frame, seen: frame, conf: d.conf, cls: d.cls, src: d });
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
    this.conf = d.conf; this.cls = d.cls; this.src = d; this.seen = frame; this.state = ACTIVE;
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
    return this.tracks.filter(t => t.state === ACTIVE && t.seen === this.frame).map(t => ({ id: t.id, cls: t.cls, box: t.box, conf: t.conf, src: t.src }));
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
      if (isNew) this.tracks.set(d.id, tr = { id: d.id, root: d.id, kf: new Ground(gx, gy), votes: {}, first: t, last: t, hist: [] });
      else {
        const gap = t - tr.last;
        if (gap > 0.25) tr.kf = new Ground(gx, gy, (gx - tr.kf.x.p) / gap, (gy - tr.kf.y.p) / gap); else tr.kf.step(gx, gy, gap);
        tr.last = t;
      }
      tr.votes[d.cls] = (tr.votes[d.cls] || 0) + d.conf; tr.box = d.box; tr.conf = d.conf; tr.shape = d.src ? d.src.box : d.box;   // shape: as detected, for cutting out and drawing
      tr.hist.push({ t, box: d.box }); if (tr.hist.length > 120) tr.hist.shift();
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
  constructor(alpha = 0.01, beta = 0.05, hit = 0.85, fa = 0.15) {
    this.yes = Math.log(hit / fa); this.no = Math.log((1 - hit) / (1 - fa)); this.up = Math.log((1 - beta) / alpha); this.low = Math.log(beta / (1 - alpha)); this.llr = 0; this.n = 0; this.done = false;
  }
  update(yes, w) {
    if (this.done) return;
    this.llr = Math.max(this.low, this.llr + Math.max(0, Math.min(1, w)) * (yes ? this.yes : this.no)); this.n++;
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

/* ---- small helpers ---- */
const speedOf = tr => Math.hypot(tr.kf.x.v, tr.kf.y.v), pos = tr => [tr.kf.x.p, tr.kf.y.p], tall = b => b[3] - b[1];
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const median = a => { const b = [...a].sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
const cosine = (u, v) => { const n = Math.hypot(...u) * Math.hypot(...v); return n ? (u[0] * v[0] + u[1] * v[1]) / n : 0; };
function inside([x, y], poly) {
  let r = false;
  poly.forEach(([x1, y1], i) => { const [x2, y2] = poly[(i + 1) % poly.length]; if ((y1 > y) !== (y2 > y) && x <= x1 + (y - y1) * (x2 - x1) / (y2 - y1)) r = !r; });
  return r;
}
class Rule {
  constructor(ttl = 5) { this.state = new Map(); this.fired = new Set(); this.ttl = ttl; }
  of(id, t, make) { let s = this.state.get(id); if (!s) this.state.set(id, s = make()); s.last = t; return s; }
  tidy(t) { for (const [k, s] of this.state) if (t - s.last > this.ttl) this.state.delete(k); }
}
const found = (type, tr, t, at, confidence, box, details) => ({ type, id: tr.id, root: tr.root, cls: tr.cls, t, at, confidence, box, ...details });

/* ---- wrong way: smoothed motion against the lane's direction, confirmed by the median of many short steps ---- */
function motion(tr) {
  const pts = tr.hist.filter(h => tr.last - h.t <= 0.8).map(h => [h.t, (h.box[0] + h.box[2]) / 2, h.box[3]]), vx = [], vy = []; let j = 0;
  for (const [t, x, y] of pts) {
    while (t - pts[j][0] > 0.4 || (j + 1 < pts.length && t - pts[j + 1][0] >= 0.2 - 1e-6)) j++;
    const dt = t - pts[j][0]; if (dt >= 0.2 - 1e-6) { vx.push((x - pts[j][1]) / dt); vy.push((y - pts[j][2]) / dt); }
  }
  return vx.length < 4 ? null : [median(vx), median(vy)];
}
class WrongWay extends Rule {
  constructor(lanes) { super(); this.lanes = lanes; }          // [{polygon, direction: [x, y]}]
  update(tracks, t) {
    const out = [];
    for (const tr of tracks) {
      if (!VEHICLES.has(tr.cls) || this.fired.has(tr.id)) continue;
      const s = this.of(tr.id, t, () => ({ test: new SPRT(0.01, 0.05, 0.9, 0.1) })); if (tr.last - tr.first < 0.4) continue;
      const lane = this.lanes.find(l => inside(pos(tr), l.polygon)), h = Math.max(tall(tr.box), 1); if (!lane || speedOf(tr) < 0.6 * h) continue;
      const c = cosine([tr.kf.x.v, tr.kf.y.v], lane.direction);
      if (c < -0.5) { const m = motion(tr); if (!m || cosine(m, lane.direction) >= -0.5 || Math.hypot(...m) < 0.3 * h) continue; }
      s.test.update(c < -0.5, tr.conf);
      if (s.test.done) { this.fired.add(tr.id); out.push(found('wrong_way', tr, t, t, s.test.confidence, tr.box)); }
    }
    this.tidy(t); return out;
  }
}

/* ---- illegal parking: standing in the area longer than allowed, even if the track ID changes ---- */
class Parking extends Rule {
  constructor(zones) { super(15); this.zones = zones; this.lost = []; }     // [{polygon, limit}]
  static box(tr) { const h = tr.hist.slice(-10); return [0, 1, 2, 3].map(i => mean(h.map(q => q.box[i]))); }
  static same(a, b) {
    const ha = tall(a), hb = tall(b), r = ha / Math.max(hb, 1e-6);
    return r >= 0.75 && r <= 1.33 && Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[3] - b[3]) <= 0.3 * Math.max(ha, hb);
  }
  inherit(tr, t, ids) {
    let best = null; const now = Parking.box(tr);
    const gone = [...this.state].filter(([id, s]) => !ids.has(id) && !this.fired.has(id) && s.start !== null).map(([, s]) => s);
    for (const l of [...this.lost, ...gone]) if (t - l.last <= 15 && Parking.same(l.box, now) && (!best || l.start < best.start)) best = l;
    if (!best) return null;
    const got = { start: best.start, zone: best.zone }, i = this.lost.indexOf(best);
    if (i >= 0) this.lost.splice(i, 1); else best.start = null;
    return got;
  }
  update(tracks, t) {
    const out = [], seen = new Set(), ids = new Set(tracks.map(tr => tr.id));
    for (const tr of tracks) {
      if (!VEHICLES.has(tr.cls) || this.fired.has(tr.id)) continue;
      seen.add(tr.id);
      const zone = this.zones.find(z => inside(pos(tr), z.polygon)), still = speedOf(tr) < 0.08 * Math.max(tall(tr.box), 1);
      let s = this.state.get(tr.id); if (!s) this.state.set(tr.id, s = { start: null, zone: null, ok: null, confs: [] });
      if (zone && still && tr.last - tr.first <= 1 && !s.inherited) {
        const g = this.inherit(tr, t, ids); if (g && (s.start === null || g.start < s.start)) Object.assign(s, g, { inherited: true, ok: t });
      }
      s.last = t; s.box = Parking.box(tr);
      if (zone && still) { if (s.start === null || s.zone !== zone) { s.start = t; s.zone = zone; } s.ok = t; s.confs.push(tr.conf); }
      else if (s.ok !== null && t - s.ok > 2) { s.start = s.zone = s.ok = null; s.confs = []; }
      if (s.start !== null && t - s.start >= s.zone.limit) {
        this.fired.add(tr.id);
        const age = tr.last - tr.first, fps = age > 0 ? tr.hist.length / Math.max(age, 1e-6) : 25, cover = s.inherited ? 1 : Math.min(1, s.confs.length / Math.max(fps * (t - s.start), 1));
        out.push(found('illegal_parking', tr, s.start, t, s.confs.length ? mean(s.confs.slice(-250)) * (0.5 + 0.5 * cover) : 0.5, tr.box, { limit: s.zone.limit }));
      }
    }
    for (const [id, s] of this.state) if (!seen.has(id) && s.start !== null && !this.fired.has(id) && t - s.last > 2) { this.lost.push({ start: s.start, zone: s.zone, box: s.box, last: s.last }); s.start = null; }
    this.lost = this.lost.filter(l => t - l.last <= 15); this.tidy(t); return out;
  }
}

/* ---- speed: road plane from four marked points, a straight-line fit, and an honest error ---- */
function homography(src, dst) {                                 // exact for four points
  const m = [];
  src.forEach(([x, y], i) => { const [u, v] = dst[i]; m.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]); });
  for (let c = 0; c < 8; c++) {
    let p = c; for (let r = c; r < 8; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
    if (Math.abs(m[p][c]) < 1e-12) return null;
    [m[c], m[p]] = [m[p], m[c]];
    for (let r = 0; r < 8; r++) if (r !== c) { const k = m[r][c] / m[c][c]; for (let j = c; j < 9; j++) m[r][j] -= k * m[c][j]; }
  }
  return [...m.map((q, i) => q[8] / q[i]), 1];
}
const warp = (H, [x, y]) => { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]; };
const apart = (H, a, b) => { const p = warp(H, a), q = warp(H, b); return Math.hypot(p[0] - q[0], p[1] - q[1]); };
function random(seed) { return () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const normal = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
function erf(x) { const t = 1 / (1 + 0.3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; }
class Overspeed extends Rule {
  /* {image: 4 points, world: the same 4 in metres, limit, tolerance}; noise: 64 x 4 click errors in pixels */
  constructor(road, noise) {
    super(); Object.assign(this, { tolerance: 5 }, road); this.H = homography(this.image, this.world); this.speeds = new Map();
    const r = random(1); noise = noise || Array.from({ length: 64 }, () => this.image.map(() => [2 * normal(r), 2 * normal(r)]));
    this.tries = noise.map(n => homography(this.image.map((p, i) => [p[0] + n[i][0], p[1] + n[i][1]]), this.world)).filter(Boolean);
  }
  estimate(pts) {
    const n = pts.length; if (n < 6) return null;
    const w = pts.map(p => warp(this.H, [p[1], p[2]])), t0 = mean(pts.map(p => p[0])), tc = pts.map(p => p[0] - t0), sxx = tc.reduce((a, x) => a + x * x, 0); if (!(sxx > 0)) return null;
    const v = [], q = [];
    for (const k of [0, 1]) {
      const m = mean(w.map(p => p[k])), b = tc.reduce((a, x, i) => a + x * (w[i][k] - m), 0) / sxx, e = w.reduce((a, p, i) => a + (p[k] - m - b * tc[i]) ** 2, 0) / Math.max(n - 2, 1);
      v.push(b); q.push(e / sxx);
    }
    const ms = Math.hypot(...v), stat = ms > 1e-9 ? Math.sqrt(v[0] ** 2 * q[0] + v[1] ** 2 * q[1]) / ms : Math.sqrt(q[0] + q[1]), kmh = 3.6 * ms;
    const k = Math.max(1, Math.floor(n / 5)), mid = a => [mean(a.map(p => p[1])), mean(a.map(p => p[2]))], a = mid(pts.slice(0, k)), b = mid(pts.slice(-k)), d = apart(this.H, a, b);
    const ds = this.tries.map(H => apart(H, a, b)), m = mean(ds), rel = d > 1e-6 ? Math.max(0.01, Math.sqrt(mean(ds.map(x => (x - m) ** 2))) / d) : 0.01, se = Math.hypot(3.6 * stat, rel * kmh);
    return { kmh, se, lo: Math.max(0, kmh - 1.959964 * se), hi: kmh + 1.959964 * se };
  }
  update(tracks, t) {
    const out = [], top = this.limit + this.tolerance;
    for (const tr of tracks) {
      if (!VEHICLES.has(tr.cls)) continue;
      const s = this.of(tr.id, t, () => ({ pts: [] })), b = tr.box; if (!inside(pos(tr), this.image)) continue;
      s.pts.push([t, (b[0] + b[2]) / 2, b[3]]); while (t - s.pts[0][0] > 3) s.pts.shift();
      if (t - s.pts[0][0] < 0.8) continue;
      const e = this.estimate(s.pts); if (!e) continue;
      this.speeds.set(tr.id, { ...e, cls: tr.cls, root: tr.root });
      if (!this.fired.has(tr.id) && e.lo > top) { this.fired.add(tr.id); out.push(found('overspeed', tr, t, t, 0.5 * (1 + erf((e.kmh - top) / e.se / Math.SQRT2)), b, { kmh: e.kmh, lo: e.lo, hi: e.hi, limit: this.limit })); }
    }
    this.tidy(t); return out;
  }
}

/* ---- riders: every person belongs to at most one two-wheeler, and passers-by are left out ---- */
const overlap = (a, b) => { const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])); return area(a) > 0 ? w / area(a) : 0; };
function onBike(p, b) {
  const [px1, py1, px2, py2] = p, [x1, y1, x2, y2] = b, w = x2 - x1, h = y2 - y1, cx = (px1 + px2) / 2;
  if (py2 > y2 + 0.15 * h || py2 < y1 - 0.2 * h || cx < x1 - 0.05 * w || cx > x2 + 0.05 * w || py2 - py1 > 2.6 * h) return 0;
  return overlap(p, [x1 - 0.1 * w, y1 - 1.2 * h, x2 + 0.1 * w, y2]);
}
function riders(dets) {                                         // Map: two-wheeler -> its riders
  const out = new Map(dets.filter(d => d.cls === 'motorcycle' || d.cls === 'bicycle').map(d => [d, []]));
  for (const p of dets) if (p.cls === 'person') { let best = null, s = 0.45; for (const b of out.keys()) { const v = onBike(p.box, b.box); if (v > s) { best = b; s = v; } } if (best) out.get(best).push(p); }
  for (const [b, rs] of out) if (rs.length > 1) {
    const top = Math.max(...rs.map(r => tall(r.box))), big = rs.filter(r => tall(r.box) >= 0.5 * top);
    out.set(b, rs.filter(r => tall(r.box) >= 0.5 * top || tall(r.box) >= 0.25 * top && big.some(o => overlap(r.box, o.box) >= 0.1)));
  }
  return out;
}
class TripleRiding extends Rule {
  update(dets, tracks, t) {
    const out = [], byId = new Map(tracks.map(tr => [tr.id, tr]));
    for (const [b, rs] of riders(dets)) {
      const tr = byId.get(b.id); if (b.cls !== 'motorcycle' || this.fired.has(b.id) || !tr || tr.cls !== 'motorcycle') continue;
      const s = this.of(b.id, t, () => ({ test: new SPRT(0.01, 0.05, 0.8, 0.1) })); if (tall(b.box) < 40) continue;
      s.test.update(rs.length > 2, Math.min(b.conf, ...rs.map(r => r.conf)));
      if (s.test.done) { this.fired.add(b.id); out.push(found('triple_riding', tr, t, t, s.test.confidence, b.box, { riders: rs.length })); }
    }
    this.tidy(t); return out;
  }
}
class NoHelmet extends Rule {
  /* who to look at now: riders of motorcycles who are not flagged yet */
  ask(dets, tracks) {
    const byId = new Map(tracks.map(tr => [tr.id, tr])), out = [];
    for (const [b, rs] of riders(dets)) if (byId.get(b.id)?.cls === 'motorcycle') for (const r of rs) if (!this.fired.has(r.id)) out.push(r);
    return out;
  }
  /* bare[i]: chance that who[i] has no helmet, or null when the head is too small to judge */
  update(who, bare, tracks, t) {
    const out = [], byId = new Map(tracks.map(tr => [tr.id, tr]));
    who.forEach((r, i) => {
      const s = this.of(r.id, t, () => ({ test: new SPRT(0.001, 0.05, 0.75, 0.25) })), p = bare[i]; if (p === null || p === undefined) return;
      s.test.update(p >= 0.5, Math.abs(2 * p - 1) * Math.sqrt(r.conf));
      if (s.test.done) { this.fired.add(r.id); out.push({ ...found('no_helmet', byId.get(r.id), t, t, s.test.confidence, r.box), cls: 'person' }); }
    });
    this.tidy(t); return out;
  }
}
/* one offence, one case: a vehicle that got a new track ID is not flagged again */
class Cases {
  constructor() { this.first = new Map(); }
  add(list) { return list.filter(v => { const k = v.type + v.root; if (!this.first.has(k)) this.first.set(k, v.id); return this.first.get(k) === v.id; }); }
}

/* ---- number plates: repair to the Indian format, vote over frames, or stay silent ---- */
const STATES = new Set('AN AP AR AS BR CH CG DD DL DN GA GJ HR HP JK JH KA KL LA LD MP MH MN ML MZ NL OD OR PY PB RJ SK TN TS TG TR UP UK UA WB'.split(' '));
const DIGIT = { O: '0', Q: '0', D: '0', U: '0', I: '1', L: '1', T: '1', J: '1', Z: '2', S: '5', B: '8', G: '6', A: '4', Y: '7' }, LETTER = { 0: 'O', 1: 'I', 2: 'Z', 5: 'S', 8: 'B', 6: 'G', 4: 'A', 7: 'T' };
const LAYOUTS = [1, 2].flatMap(d => [0, 1, 2, 3].map(k => 'LL' + 'D'.repeat(d) + 'L'.repeat(k) + 'DDDD')).concat('DDBHDDDDL', 'DDBHDDDDLL');
const PRIOR = t => t === 'LLDDLLDDDD' ? 1 : t === 'LLDDLDDDD' || t === 'LLDDLLLDDDD' ? 0.9 : 0.75;
function fit(text, layout) {
  if (text.length !== layout.length) return null;
  let out = '', edits = 0, guesses = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i], want = layout[i]; let f;
    if (want === 'B' || want === 'H') f = c === want || want + c === 'B8' || want + c === 'H4' ? want : null;
    else if (want === 'L') { f = /[A-Z]/.test(c) ? c : LETTER[c]; if (i >= 2 && (f === 'I' || f === 'O')) f = null; }
    else f = /\d/.test(c) ? c : DIGIT[c];
    if (!f) return null;
    edits += f !== c; guesses += f !== c && !(i >= 2 && want === 'D' && (c === 'O' || c === 'I')); out += f;   // no letter O or I there: surely 0 and 1
  }
  if (layout[0] === 'L' && (!STATES.has(out.slice(0, 2)) || +out.slice(2, layout[3] === 'D' ? 4 : 3) === 0)) return null;
  return [out, edits, guesses];
}
class PlateVote {
  constructor(decay = 0.5) { this.decay = decay; this.reads = []; }
  add(r) { this.reads.push(r || { text: '', conf: 0 }); }
  verdict(least = 2) {
    const seen = this.reads.filter(r => r.text), total = seen.reduce((a, r) => a + r.conf, 0) || 1e-9; let best = null;
    for (const l of LAYOUTS) {
      const fits = []; for (const r of seen) { const f = fit(r.text, l); if (f && f[1] <= 2) fits.push([f[0], r.conf * this.decay ** f[2] * PRIOR(l)]); }
      const score = fits.reduce((a, f) => a + f[1], 0); if (fits.length && (!best || score > best.score)) best = { score, l, fits };
    }
    if (!best || best.fits.length < least) return null;
    let plate = '', agree = 1;
    for (let i = 0; i < best.l.length; i++) {
      const v = new Map(); for (const [p, w] of best.fits) v.set(p[i], (v.get(p[i]) || 0) + w);
      let c = null, w = -1, sum = 0; for (const [k, x] of v) { sum += x; if (x > w) { c = k; w = x; } }
      plate += c; agree = Math.min(agree, w / sum);
    }
    return fit(plate, best.l) && best.score / PRIOR(best.l) / total >= 0.7 && agree >= 0.75 ? plate : null;
  }
}
const api = { iou, overlap, inside, assign, ByteTrack, Store, SPRT, Signal, RedLight, WrongWay, Parking, Overspeed, TripleRiding, NoHelmet, Cases, PlateVote, riders, homography, warp, random, normal, lightColour, VEHICLES };
if (typeof module !== 'undefined') module.exports = api; else root.RW = api;
})(this);
