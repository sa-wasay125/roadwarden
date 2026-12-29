// End-to-end check of the labelling tool in a real browser.
// Usage: node scripts/e2e_label_tool.js <video> <outdir>
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
(async () => {
  const [video, out] = process.argv.slice(2);
  const page_url = 'file://' + path.resolve(__dirname, '../roadwarden/tools/label_tool.html');
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1400, height: 860 }, acceptDownloads: true });
  const p = await ctx.newPage();
  const errors = [];
  p.on('pageerror', e => errors.push(e.message));
  await p.goto(page_url);
  await p.setInputFiles('#vidfile', video);
  await p.waitForFunction(() => document.getElementById('video').duration > 0);
  const box = async () => p.locator('#overlay').boundingBox();
  // event 1: red light at ~2 s, clicked on the moving box
  await p.evaluate(() => { const v = document.getElementById('video'); v.currentTime = 2; });
  await p.waitForTimeout(300);
  let r = await box();
  await p.mouse.click(r.x + r.width * 0.2, r.y + r.height * 0.6);
  // event 2: triple riding via key 3 at ~5 s (frame steps with arrows)
  await p.keyboard.press('3');
  await p.evaluate(() => { document.getElementById('video').currentTime = 5; });
  await p.waitForTimeout(200);
  await p.keyboard.press('ArrowRight'); await p.keyboard.press('ArrowRight');
  await p.waitForTimeout(200);
  await p.mouse.click(r.x + r.width * 0.45, r.y + r.height * 0.6);
  // plate grammar in the browser matches roadwarden.plates.plate_problem
  const verdicts = await p.evaluate(() => ['TS09EA1234', '22BH1234AB', 'XX12AB1234', 'MH12OB1234', 'MH00AB1234']
    .map((x) => plateProblem(x) === null));
  console.log('plate checks (valid?):', verdicts.join(' '));
  if (verdicts.join() !== 'true,true,false,false,false') throw new Error('plate grammar mismatch');
  // edit selected event: add a plate
  await p.fill('#e_plate', 'ts 09 ea 1234'); await p.press('#e_plate', 'Enter');
  // event 3: speed reference without GPS speed -> should show a problem
  await p.keyboard.press('7');
  await p.evaluate(() => { document.getElementById('video').currentTime = 8; });
  await p.waitForTimeout(200);
  await p.mouse.click(r.x + r.width * 0.7, r.y + r.height * 0.6);
  const probs = await p.textContent('#problems');
  console.log('problem shown before speed entered:', /GPS speed/.test(probs));
  if (!/GPS speed/.test(probs)) throw new Error('missing GPS speed not flagged');
  await p.fill('#e_speed', '30'); await p.press('#e_speed', 'Enter');
  await p.check('#complete');
  await p.selectOption('#c_tod', 'dusk');
  await p.fill('#fieldnotes', '0:05 bike 3 riders; 0:08 test car 30');
  console.log('bookmarks:', await p.locator('#chips button').count(), '| check:', await p.textContent('#problems'));
  await p.evaluate(() => { document.getElementById('video').currentTime = 5.07; });
  await p.waitForTimeout(300);
  await p.screenshot({ path: path.join(out, 'label_tool.png') });
  const [dl] = await Promise.all([p.waitForEvent('download'), p.keyboard.press('Control+s')]);
  const yamlPath = path.join(out, dl.suggestedFilename());
  await dl.saveAs(yamlPath);
  console.log('saved', dl.suggestedFilename());
  // reload: autosave should restore; then import the YAML into a fresh page too
  const p2 = await ctx.newPage();
  await p2.goto(page_url);
  await p2.setInputFiles('#vidfile', video);
  await p2.waitForFunction(() => document.getElementById('video').duration > 0);
  console.log('restored after reload:', await p2.locator('#events li').count(), 'events');
  await p2.evaluate(() => localStorage.clear());
  const p3 = await (await b.newContext()).newPage();
  await p3.goto(page_url);
  await p3.setInputFiles('#vidfile', video);
  await p3.waitForFunction(() => document.getElementById('video').duration > 0);
  await p3.setInputFiles('#yamlfile', yamlPath);
  await p3.waitForTimeout(300);
  console.log('imported:', await p3.locator('#events li').count(), 'events, complete =', await p3.isChecked('#complete'));
  console.log('errors:', errors.length ? errors : 'none');
  await b.close();
})().catch(e => { console.error('FAIL', e); process.exit(1); });
