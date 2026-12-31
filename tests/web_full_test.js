// Plays docs/test.js with many random seeds and prints the totals: node tests/web_full_test.js [runs] [first seed]
const { FullTest } = require('../docs/test.js'), [runs, first] = [+process.argv[2] || 40, +process.argv[3] || 1];
const sum = { runs, perfect: 0, caught: 0, of: 0, wrong: 0 };
for (let s = first; s < first + runs; s++) {
  const t = new FullTest(s); while (!t.over) t.step();
  const q = t.score; sum.caught += q.caught; sum.of += q.of; sum.wrong += q.wrong; sum.perfect += q.caught === q.of && !q.wrong;
}
console.log(JSON.stringify(sum));
