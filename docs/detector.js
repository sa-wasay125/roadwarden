/* The four models, in the browser: vehicles, helmets, plates, plate text. Same steps as roadwarden/{onnx_models,helmet,plates}.py. */
const RWD = (() => {
  const DIST = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/', WEIGHTS = 'https://raw.githubusercontent.com/sa-wasay125/roadwarden/main/weights/';
  const RUNTIME = { webgpu: 'sha384-vdDj+w5K0qlH8UgWJk1y/VQKvheIizpzLGonwCzeCc+ch0GiyjYbnJQvPvRKkbxn', wasm: 'sha384-tNxIwEqSlcdvKtUte98AsccPbDKM958LBXB/+3BLS42TTihXHKTWgdqPqXI/lot8' };
  const FILES = { vehicles: ['dfine_s.onnx', 21514527], helmet: ['helmet_cls.onnx', 6843412], plate: ['plate_det.onnx', 8064551], text: ['plate_ocr.onnx', 3344851] };
  const NAMES = { 0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck', 9: 'traffic light' }, ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_';
  const POWER = Math.log(.25) / Math.log(.6), LOST_DIGIT = /^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3}$/;   // a raw 0.60 reads as 0.25
  const nets = {}; let gpu, engine = 'wasm';

  const script = (name) => new Promise((ok, no) => { const e = document.createElement('script'); e.src = `${DIST}ort.${name}.min.js`; e.integrity = RUNTIME[name]; e.crossOrigin = 'anonymous'; e.onload = ok; e.onerror = () => no(Error('the model runtime could not be downloaded')); document.head.append(e); });
  async function runtime() {
    if (window.ort) return;
    try { gpu = navigator.gpu && await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); if (gpu && (gpu.isFallbackAdapter || gpu.info && gpu.info.isFallbackAdapter)) gpu = null; } catch { gpu = null; }
    await script(gpu ? 'webgpu' : 'wasm');
    ort.env.wasm.wasmPaths = DIST; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error';
  }
  const session = (buf, ep = 'wasm') => ort.InferenceSession.create(buf, { executionProviders: [ep] });
  /* need(['vehicles', 'helmet'], say): download and start what is missing. fast: also try the graphics chip for vehicles */
  async function need(names, say, fast) {
    await runtime(); const get = names.filter(n => !nets[n]), all = get.reduce((a, n) => a + FILES[n][1], 0); let got = 0;
    for (const n of get) {
      const r = await fetch(WEIGHTS + FILES[n][0]); if (!r.ok) throw Error(`the model could not be downloaded (${r.status})`);
      const rd = r.body.getReader(), parts = []; let size = 0, o = 0;
      for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); size += value.length; got += value.length; say(`Downloading the models: ${Math.min(100, Math.round(100 * got / all))}%`); }
      const buf = new Uint8Array(size); for (const p of parts) { buf.set(p, o); o += p.length; }
      if (n === 'vehicles') need.buf = buf.slice(); nets[n] = await session(buf);
    }
    if (fast && gpu && !need.tried) { need.tried = true; say('Trying your graphics chip'); await tryGpu(); }
  }
  async function tryGpu() {                                     // only if it gives the same answer as the processor, and faster
    try {
      const im = await createImageBitmap(await (await fetch('assets/demo_sample.jpg')).blob()), run = n => detect(im, im.width, im.height, .25, n), time = async n => { const t = performance.now(), r = await run(n); return [r, performance.now() - t]; };
      const chip = await session(need.buf, 'webgpu'); await run(nets.vehicles); await run(chip);      // the first run also compiles
      const [a, ta] = await time(nets.vehicles), [b, tb] = await time(chip);
      if (a.length && a.length === b.length && a.every((d, i) => d.cls === b[i].cls && Math.abs(d.conf - b[i].conf) < .03 && RW.iou(d.box, b[i].box) > .95) && tb < ta) { nets.vehicles = chip; engine = 'webgpu'; }
    } catch (x) { console.warn('graphics chip not used:', x.message); }
  }

  let g;
  /* source: anything a canvas can draw. Returns [{cls, conf, box}] in the source's own pixels, best first. */
  async function detect(source, w, h, conf = .25, net = nets.vehicles) {
    const N = 640; if (!g) { const k = document.createElement('canvas'); k.width = k.height = N; g = k.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'medium'; }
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
    const keep = []; for (const d of all.sort((a, b) => b.conf - a.conf)) if (!keep.some(o => o.cls === d.cls && RW.iou(o.box, d.box) > .85)) keep.push(d);
    return keep;
  }

  /* Cut out [x1, y1, x2, y2] and resize it to W x H, bilinear like OpenCV; edges are repeated. put(i, r, g, b) gets every pixel. */
  function sample({ data, width: w, height: h }, [x1, y1, x2, y2], W, H, put) {
    const at = (v, m) => Math.min(m - 1, Math.max(0, v)), fx = (x2 - x1) / W, fy = (y2 - y1) / H;
    for (let j = 0; j < H; j++) {
      const v = Math.min(y2 - y1 - 1, Math.max(0, (j + .5) * fy - .5)), v0 = Math.floor(v), b = v - v0, r0 = at(y1 + v0, h) * w, r1 = at(y1 + Math.min(v0 + 1, y2 - y1 - 1), h) * w;
      for (let i = 0; i < W; i++) {
        const u = Math.min(x2 - x1 - 1, Math.max(0, (i + .5) * fx - .5)), u0 = Math.floor(u), a = u - u0, c0 = at(x1 + u0, w), c1 = at(x1 + Math.min(u0 + 1, x2 - x1 - 1), w);
        const mix = c => (data[4 * (r0 + c0) + c] * (1 - a) + data[4 * (r0 + c1) + c] * a) * (1 - b) + (data[4 * (r1 + c0) + c] * (1 - a) + data[4 * (r1 + c1) + c] * a) * b;
        put(j * W + i, mix(0), mix(1), mix(2));
      }
    }
  }
  // The head: a square at the top of the person box
  function headBox([x1, y1, x2, y2]) { const s = Math.max(.3 * (y2 - y1), .55 * (x2 - x1)), cx = (x1 + x2) / 2, t = y1 - .08 * s; return [cx - s / 2, t, cx + s / 2, t + s]; }
  /* Chance that this person wears no helmet, or null when the head is under 16 pixels */
  async function bare(image, person) {
    const hb = headBox(person), M = 128, x = new Float32Array(3 * M * M); if (hb[2] - hb[0] < 16) return null;
    sample(image, hb.map(Math.round), M, M, (i, r, g, b) => { x[i] = r / 255; x[M * M + i] = g / 255; x[2 * M * M + i] = b / 255; });
    const n = nets.helmet, o = await n.run({ [n.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, M, M]) }); return o[n.outputNames[0]].data[1];
  }
  /* The plate on this vehicle: null when none is seen, else {box, text, conf}; text is '' when it can't be read */
  async function plate(image, [x1, y1, x2, y2]) {
    const { width: W, height: H } = image, mx = .05 * (x2 - x1), my = .05 * (y2 - y1), v = [Math.max(0, Math.trunc(x1 - mx)), Math.max(0, Math.trunc(y1 - my)), Math.min(W, Math.trunc(x2 + mx)), Math.min(H, Math.trunc(y2 + my))], w = v[2] - v[0], h = v[3] - v[1], N = 416;
    if (w < 8 || h < 8) return null;
    const x = new Float32Array(3 * N * N); sample(image, v, N, N, (i, r, g, b) => { x[i] = x[N * N + i] = x[2 * N * N + i] = (.299 * r + .587 * g + .114 * b) / 255; });   // trained on grey photos
    const o = await nets.plate.run({ images: new ort.Tensor('float32', x, [1, 3, N, N]) }), L = o.logits.data, C = o.logits.dims[2]; let q = 0, top = -1e9;
    for (let i = 0; i < o.logits.dims[1]; i++) if (L[i * C] > top) { top = L[i * C]; q = i; }
    if (1 / (1 + Math.exp(-top)) < .35) return null;
    const [cx, cy, bw, bh] = o.boxes.data.slice(q * 4, q * 4 + 4), p = [v[0] + Math.max(0, cx - bw / 2) * w, v[1] + Math.max(0, cy - bh / 2) * h, v[0] + Math.min(1, cx + bw / 2) * w, v[1] + Math.min(1, cy + bh / 2) * h], pw = p[2] - p[0], ph = p[3] - p[1];
    const c = [Math.max(0, Math.trunc(p[0] - .08 * pw)), Math.max(0, Math.trunc(p[1] - .12 * ph)), Math.min(W, Math.trunc(p[2] + .08 * pw)), Math.min(H, Math.trunc(p[3] + .12 * ph))]; if (c[2] - c[0] < 8 || c[3] - c[1] < 8) return { box: p, text: '', conf: 0 };
    const y = new Uint8Array(64 * 128 * 3); sample(image, c, 128, 64, (i, r, g, b) => { y[3 * i] = Math.round(r); y[3 * i + 1] = Math.round(g); y[3 * i + 2] = Math.round(b); });
    const out = (await nets.text.run({ input: new ort.Tensor('uint8', y, [1, 64, 128, 3]) })).plate, P = out.data, S = out.dims[2]; let raw = ''; const conf = [];
    for (let i = 0; i < out.dims[1]; i++) { let k = 0; for (let j = 1; j < S; j++) if (P[i * S + j] > P[i * S + k]) k = j; raw += ALPHABET[k]; conf.push(P[i * S + k]); }
    raw = raw.replace(/_+$/, ''); const text = raw.replaceAll('_', ''); if (!text || LOST_DIGIT.test(text)) return { box: p, text: '', conf: 0 };
    return { box: p, text, conf: Math.exp(conf.slice(0, raw.length).reduce((a, k) => a + Math.log(k), 0) / raw.length) };
  }
  return { need, detect, bare, plate, headBox, get engine() { return engine; } };
})();
