// Runs docs/engine.js on traffic from stdin and prints what it flagged. Used by test_web_engine.py.
const RW = require('../docs/engine.js');
const jobs = {
  // tracker, red light, wrong way, triple riding and parking on busy-junction traffic
  junction({ frames, schedule, line, lanes, zones }) {
    const cars = new RW.ByteTrack(), people = new RW.ByteTrack(), store = new RW.Store(), sig = new RW.Signal(), cases = new RW.Cases(), out = [], ids = [];
    const red = new RW.RedLight(line), wrong = new RW.WrongWay(lanes), park = new RW.Parking(zones), triple = new RW.TripleRiding();
    for (const { t, dets } of frames) {
      const all = dets.map(([cls, box, conf]) => ({ cls, box, conf })), pick = (bt, k, f) => bt.update(all.filter(f)).map(d => ({ ...d, id: 2 * d.id + k }));
      const seen = [...pick(cars, 0, d => d.cls !== 'person'), ...pick(people, 1, d => d.cls === 'person')], live = store.update(seen, t);
      sig.update((schedule.find(([a, b]) => a <= t && t < b) || [0, 0, 'unknown'])[2], t);
      ids.push(seen.map(d => d.id).sort((a, b) => a - b));
      const found = [...red.update(live, sig, t).map(v => ({ ...v, type: 'red_light' })), ...cases.add([...wrong.update(live, t), ...triple.update(seen, live, t), ...park.update(live, t)])];
      for (const v of found) out.push([v.type, v.id, v.cls, +v.t.toFixed(3), +t.toFixed(3), v.confidence]);
    }
    return { out, ids };
  },
  // known identities: helmets (with given classifier answers) and speed
  helmet({ frames }) {
    const store = new RW.Store(), rule = new RW.NoHelmet(), out = [];
    for (const { t, dets, bare } of frames) {
      const live = store.update(dets, t), who = rule.ask(dets, live);
      for (const v of rule.update(who, who.map(r => bare[r.id] ?? null), live, t)) out.push([v.id, +t.toFixed(3), v.confidence]);
    }
    return out;
  },
  speed({ frames, road, noise }) {
    const store = new RW.Store(), rule = new RW.Overspeed(road, noise), out = [];
    for (const { t, dets } of frames) for (const v of rule.update(store.update(dets, t), t)) out.push([v.id, +t.toFixed(3), v.kmh, v.lo, v.hi, v.confidence]);
    return { out, speeds: [...rule.speeds].map(([id, s]) => [id, s.kmh, s.lo, s.hi]) };
  },
  plates({ vehicles }) { return vehicles.map(rs => { const v = new RW.PlateVote(); for (const [text, conf] of rs) v.add({ text, conf }); return v.verdict(); }); },
};
const { job, data } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(data.map(jobs[job])));
