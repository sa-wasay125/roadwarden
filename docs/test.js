/* The full test: drawn traffic with seven offences and several look-alikes that must NOT be flagged.
   Boxes get detector-like errors (jitter, misses, wrong classes); the tracker and rules then run exactly as on video. */
(function (root) {
'use strict';
const RW = typeof module !== 'undefined' ? require('./engine.js') : root.RW;
const W = 1280, H = 720, LINE = 470, FPS = 25, END = 37, ROAD = [420, 1080], BAY = [1110, 1262], M = 14;   // M: pixels per metre
const LIGHTS = [[0, 'green'], [10, 'amber'], [12, 'red'], [26, 'green']], LIMIT = 50, PARK = 12;
const lightAt = t => LIGHTS.filter(l => l[0] <= t).pop();
const SIZE = { car: [88, 185], bus: [110, 320], motorcycle: [61, 150] };
// where each drawing sits in assets/sprites.png: [x, width, height, length of the vehicle in it]
const SHEET = [140, 140, 140, 140, 140, 140, 160, 155, 105, 105, 105, 105, 105, 105, 140].map((w, i, a) => [a.slice(0, i).reduce((x, y) => x + y, 0), w, i === 6 ? 390 : i === 7 ? 350 : i > 7 && i < 14 ? 200 : 250, i === 6 ? 350 : i === 7 ? 310 : i > 7 && i < 14 ? 160 : 210]);
const path = pts => t => { for (let i = 1; i < pts.length; i++) if (t >= pts[i - 1][0] && t <= pts[i][0]) { const [a, x0, y0] = pts[i - 1], [b, x1, y1] = pts[i], k = b > a ? (t - a) / (b - a) : 0; return [x0 + k * (x1 - x0), y0 + k * (y1 - y0)]; } return null; };

function plan(seed) {
  const r = RW.random(seed), j = (a, b) => a + (b - a) * r(), A = [530, 750, 970]; for (let i = 2; i; i--) { const k = Math.floor(r() * (i + 1)); [A[i], A[k]] = [A[k], A[i]]; }
  const L = i => A[i] + j(-12, 12), paint = [0, 1, 2, 3, 4, 5].sort(() => r() - .5), out = [];
  const down = (x, v, t) => path([[t - (LINE + 10) / v, x, -10], [t + (H + 340 - LINE) / v, x, H + 340]]);
  const stop = (x, v, t, go) => { const y = LINE - j(3, 9), b = 1.8, y0 = y - v * b / 2, p = [[t - b - (y0 + 10) / v, x, -10]]; for (let i = 0; i <= 6; i++) { const u = b * i / 6; p.push([t - b + u, x, y0 + v * u - v * u * u / (2 * b)]); } p.push([go, x, y], [go + 1.5, x, y + v * .7], [go + 1.5 + (H + 340 - y) / v, x, H + 340 + v * .7]); return path(p); };
  const add = (cls, art, at, o = {}) => out.push({ id: out.length + 1, cls, art, at, riders: 0, bare: [], bad: null, conf: j(.72, .9), ...o });
  add('bus', 6, down(L(0), j(140, 160), j(2.3, 2.7)));
  add('car', paint[0], down(L(2), j(310, 340), j(2.8, 3.4)), { bad: 'overspeed' });
  add('motorcycle', 12, down(L(1), j(130, 150), j(4.8, 5.4)), { riders: 3, bad: 'triple_riding' });
  add('motorcycle', 10, down(L(0), j(130, 150), j(8.2, 8.8)), { riders: 2, trap: 'Two riders, both with helmets' });
  add('motorcycle', 9, down(L(2), j(125, 145), j(8.0, 8.8)), { riders: 1, bare: [0], bad: 'no_helmet' });
  { const x = j(1175, 1195), y = j(560, 590), t = j(3, 3.6); add('car', paint[1], path([[t - 3, x, 0], [t, x, y], [t + 6, x, y], [t + 9, x, H + 200]]), { trap: 'A short stop in the no-parking area' }); }
  { const x = j(1175, 1195), y = j(330, 370), t = j(12, 12.6); add('car', paint[2], path([[t - 2.6, x, 0], [t, x, y], [END + 9, x, y]]), { bad: 'illegal_parking' }); }
  add('car', paint[3], stop(L(0), j(140, 160), j(14.6, 15.6), 26.8), { trap: 'A car that stops at the red light' });
  add('car', paint[4], down(L(2), j(140, 165), j(16.2, 17.2)), { bad: 'red_light' });
  { const x = L(1), v = j(140, 165), t = j(18.6, 19.4); add('motorcycle', 13, path([[t, x, H + 150], [t + (H + 160) / v, x, -10]]), { riders: 1, up: true, bad: 'wrong_way' }); }
  add('motorcycle', 11, down(L(1), j(130, 150), j(29.6, 30.4)), { riders: 2, bare: [1], bad: 'no_helmet' });
  add('car', paint[5], down(L(2), j(140, 160), j(31.4, 32.4)), { trap: 'Cars crossing on green' });
  return { agents: out, r };
}
const box = (a, g) => { const [w, h] = SIZE[a.cls]; return [g[0] - w / 2, g[1] - h, g[0] + w / 2, g[1]]; };
function rider(a, g, k) { const c = 150 * (142 + 58 * k) / 320, y = a.up ? g[1] - 150 + c : g[1] - c; return [g[0] - 24, y - 13, g[0] + 24, y + 13]; }

class FullTest {
  constructor(seed) {
    Object.assign(this, plan(seed)); this.seed = seed; this.t = 0; this.n = 0; this.cases = []; this.live = [];
    this.truth = this.agents.filter(a => a.bad);
    const road = [[ROAD[0], 0], [ROAD[1], 0], [ROAD[1], H], [ROAD[0], H]];
    this.cars = new RW.ByteTrack(); this.people = new RW.ByteTrack(); this.store = new RW.Store(); this.sig = new RW.Signal(); this.seen = new RW.Cases(); this.agentOf = new Map(); this.view = new Map();
    this.red = new RW.RedLight({ p1: [ROAD[0], LINE], p2: [ROAD[1], LINE], from: [750, 100] }); this.wrong = new RW.WrongWay([{ polygon: road, direction: [0, 1] }]);
    this.park = new RW.Parking([{ polygon: [[BAY[0], 0], [BAY[1], 0], [BAY[1], H], [BAY[0], H]], limit: PARK }]);
    this.speed = new RW.Overspeed({ image: [[420, 700], [1080, 700], [1080, 40], [420, 40]], world: [[0, 0], [660 / M, 0], [660 / M, 660 / M], [0, 660 / M]], limit: LIMIT });
    this.triple = new RW.TripleRiding(); this.helmet = new RW.NoHelmet();
  }
  observe(t) {                                                  // what a detector would report
    const r = this.r, out = [], s = (b, k) => { const n = k * (r() < .03 ? 3 : 1); return b.map(v => v + n * RW.normal(r)); };
    const put = (cls, b, conf, o) => { if (b[3] > 8 && b[1] < H - 8 && r() > .05) out.push({ cls, box: s([b[0], Math.max(0, b[1]), b[2], Math.min(H, b[3])], cls === 'person' ? 1.2 : 2.5), conf: Math.min(.97, Math.max(.3, conf + .07 * RW.normal(r))), ...o }); };
    for (const a of this.agents) {
      const g = a.at(t); if (!g) continue;
      put(a.cls !== 'motorcycle' && r() < .04 ? 'truck' : a.cls, box(a, g), a.conf, { agent: a });
      for (let k = 0; k < a.riders; k++) put('person', rider(a, g, k), a.conf - .05, { agent: a, bare: a.bare.includes(k) });
    }
    return out;
  }
  step() {                                                      // one frame: detect, track, judge
    const t = this.t = this.n++ / FPS, dets = this.observe(t), pick = (bt, k, f) => bt.update(dets.filter(f)).map(d => ({ ...d, id: 2 * d.id + k }));
    const seen = [...pick(this.cars, 0, d => d.cls !== 'person'), ...pick(this.people, 1, d => d.cls === 'person')], live = this.live = this.store.update(seen, t);
    for (const d of seen) this.agentOf.set(d.id, d.src.agent);
    this.sig.update(lightAt(t)[1], t);
    const who = this.helmet.ask(seen, live), bare = who.map(p => 1 / (1 + Math.exp(-(p.src.bare ? 1 : -1) * 1.8 - 1.1 * RW.normal(this.r))));
    const found = [...this.red.update(live, this.sig, t).map(v => ({ ...v, type: 'red_light' })),
      ...this.seen.add([...this.wrong.update(live, t), ...this.speed.update(live, t), ...this.park.update(live, t), ...this.triple.update(seen, live, t), ...this.helmet.update(who, bare, live, t)])];
    for (const v of found) { const a = this.agentOf.get(v.id); v.agent = a; v.right = a.bad === v.type && !this.cases.some(c => c.agent === a && c.type === v.type); this.cases.push(v); }
    return found;
  }
  get over() { return this.t >= END; }
  get score() { return { caught: this.cases.filter(c => c.right).length, of: this.truth.length, wrong: this.cases.filter(c => !c.right).length, missed: this.truth.filter(a => !this.cases.some(c => c.right && c.agent === a)) }; }
}

/* ---- drawing ---- */
function backdrop(g) {
  g.fillStyle = '#5c8060'; g.fillRect(0, 0, W, H); g.fillStyle = '#393d42'; g.fillRect(ROAD[0] - 14, 0, ROAD[1] - ROAD[0] + 28, H); g.fillRect(BAY[0], 0, BAY[1] - BAY[0], H);
  g.fillStyle = '#b6b4b0'; g.fillRect(ROAD[0] - 20, 0, 7, H); g.fillRect(ROAD[1] + 14, 0, 7, H); g.fillRect(BAY[1], 0, 7, H);
  g.fillStyle = '#d4d2cd'; for (const x of [640, 860]) for (let y = 0; y < H; y += 80) if (y < LINE - 60 || y > LINE + 90) g.fillRect(x - 3, y, 6, 40);
  for (let x = 428; x < 1070; x += 44) g.fillRect(x, LINE + 24, 24, 70);
  g.save(); g.beginPath(); g.rect(BAY[0], 0, BAY[1] - BAY[0], H); g.clip(); g.strokeStyle = 'rgba(245,196,66,.5)'; g.lineWidth = 6; for (let y = -160; y < H; y += 70) { g.beginPath(); g.moveTo(BAY[0], y + 160); g.lineTo(BAY[1], y); g.stroke(); } g.restore();
  g.strokeStyle = '#f5c442'; g.strokeRect(BAY[0] + 4, -10, BAY[1] - BAY[0] - 8, H + 20);
}
let ground;
function draw(g, test, t, sheet, tag) {                         // tag(text, x, y, colour) draws a label
  if (!ground) { ground = document.createElement('canvas'); ground.width = W; ground.height = H; backdrop(ground.getContext('2d')); }
  g.drawImage(ground, 0, 0); const [since, now] = lightAt(t), C = { red: '#ff5a5a', amber: '#ffbe28', green: '#4ade80' };
  g.fillStyle = C[now]; g.fillRect(ROAD[0] - 6, LINE - 4, ROAD[1] - ROAD[0] + 12, 8);
  g.fillStyle = '#1c1e22'; g.beginPath(); g.roundRect(250, 330, 104, 280, 22); g.fill();
  ['red', 'amber', 'green'].forEach((c, i) => { g.fillStyle = c === now ? C[c] : '#3c3f45'; g.beginPath(); g.arc(302, 384 + 86 * i, 34, 0, 7); g.fill(); });
  const rows = [];
  for (const a of test.agents) {
    const p = a.at(t); if (!p) continue;
    const [sx, sw, sh, len] = SHEET[a.art], [, h] = SIZE[a.cls], k = h / len; g.drawImage(sheet, sx, 0, sw, sh, p[0] - sw * k / 2, p[1] - h - 20 * k, sw * k, sh * k);
    rows.push([a, p]);
  }
  for (const [a, p] of rows) {
    const cs = test.cases.filter(c => c.agent === a && c.at <= t); if (!cs.length) continue;
    const b = box(a, p); g.strokeStyle = C.red; g.lineWidth = 6; g.strokeRect(b[0] - 9, b[1] - 9, b[2] - b[0] + 18, b[3] - b[1] + 18);
    cs.forEach((c, i) => tag(c.type, (b[0] + b[2]) / 2, b[1] - 9, i));
  }
}
const api = { FullTest, draw, W, H, FPS, END, LIMIT, PARK, lightAt, LIGHTS };
if (typeof module !== 'undefined') module.exports = api; else root.RWT = api;
})(this);
