// Runs docs/engine.js on traffic from stdin and prints what it flagged. Used by test_web_engine.py.
const { ByteTrack, Store, Signal, RedLight } = require('../docs/engine.js');
const { frames, schedule, line } = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const bt = new ByteTrack(), store = new Store(), sig = new Signal(), rule = new RedLight(line), out = [];
let ids = [];
for (const { t, dets } of frames) {
  const seen = bt.update(dets.map(([cls, box, conf]) => ({ cls, box, conf })));
  const live = store.update(seen, t);
  sig.update((schedule.find(([a, b]) => a <= t && t < b) || [0, 0, 'unknown'])[2], t);
  ids.push(seen.map(d => d.id).sort((a, b) => a - b));
  for (const v of rule.update(live, sig, t)) out.push([v.id, v.cls, +v.t.toFixed(3), +v.at.toFixed(3), v.confidence]);
}
console.log(JSON.stringify({ out, ids }));
