/* Shared by both demo pages: fetch the models, run D-FINE, read its boxes. Same steps as roadwarden/onnx_models.py. */
const RWD = (() => {
  const DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/', WEIGHTS = 'https://raw.githubusercontent.com/sa-wasay125/roadwarden/main/weights/';
  const SIZE = { 'dfine_s.onnx': 21514527, 'helmet_cls.onnx': 6843412 }, N = 640;
  const NAMES = { 0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 9: 'traffic light' };
  const POWER = Math.log(.25) / Math.log(.6);               // a raw 0.60 reads as 0.25
  const area = b => Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const inter = (a, b) => area([Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3])]);
  const iou = (a, b) => { const i = inter(a, b); return i / (area(a) + area(b) - i || 1); };
  function setup() {
    if (!window.ort) throw Error('the model runtime could not be downloaded');
    ort.env.wasm.wasmPaths = DIST; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error';
  }
  async function download(files, say) {
    const all = files.reduce((a, f) => a + SIZE[f], 0), out = []; let got = 0;
    for (const f of files) {
      const r = await fetch(WEIGHTS + f); if (!r.ok) throw Error('the model could not be downloaded (' + r.status + ')');
      const rd = r.body.getReader(), parts = []; let n = 0, o = 0;
      for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; got += value.length; say(`Downloading the model: ${Math.min(100, Math.round(100 * got / all))}%`); }
      const buf = new Uint8Array(n); for (const p of parts) { buf.set(p, o); o += p.length; }
      out.push(buf);
    }
    return out;
  }
  const session = (buf, ep = 'wasm') => ort.InferenceSession.create(buf, { executionProviders: [ep] });
  let g;
  /* source: anything a canvas can draw. Returns [{cls, conf, box}] in the source's own pixels, best first. */
  async function detect(net, source, w, h, conf = .25) {
    if (!g) { const k = document.createElement('canvas'); k.width = k.height = N; g = k.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'medium'; }
    g.drawImage(source, 0, 0, N, N);
    const px = g.getImageData(0, 0, N, N).data, x = new Float32Array(3 * N * N);
    for (let i = 0; i < N * N; i++) for (let c = 0; c < 3; c++) x[c * N * N + i] = px[4 * i + c] / 255;
    const out = await net.run({ images: new ort.Tensor('float32', x, [1, 3, N, N]) }), L = out.logits.data, B = out.boxes.data, C = out.logits.dims[2], all = [];
    for (let q = 0; q < out.logits.dims[1]; q++) {
      let best = -1, v = -1e9; for (const c in NAMES) if (L[q * C + +c] > v) { v = L[q * C + +c]; best = c; }
      const p = (1 / (1 + Math.exp(-v))) ** POWER; if (p < conf) continue;
      const [cx, cy, bw, bh] = B.slice(q * 4, q * 4 + 4);
      all.push({ cls: NAMES[best], conf: p, box: [Math.max(0, (cx - bw / 2) * w), Math.max(0, (cy - bh / 2) * h), Math.min(w, (cx + bw / 2) * w), Math.min(h, (cy + bh / 2) * h)] });
    }
    const keep = []; for (const d of all.sort((a, b) => b.conf - a.conf)) if (!keep.some(o => o.cls === d.cls && iou(o.box, d.box) > .85)) keep.push(d);
    return keep;
  }
  return { DIST, setup, download, session, detect, area, inter, iou };
})();
