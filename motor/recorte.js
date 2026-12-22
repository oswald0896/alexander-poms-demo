// Recorta a un perro dentro del propio teléfono: la foto no se manda a ningún lado.
// 1) busca al perro  2) saca pelo por pelo la orilla  3) limpia el color del fondo que se pega al pelo
// Con un toque se quita algo que sobra (una mano, una taza) o se agrega algo que faltó.
importScripts('ort.js');
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1; // con varios hilos es más rápido; hace falta el archivo _headers
ort.env.wasm.wasmPaths = new URL('./', self.location.href).href;
// los modelos van en pedazos porque el servidor no acepta archivos de más de 25 MB. Licencias en LICENCIAS.md
const PIEZAS = { busca: [3, 46360717], pelo: [2, 27499369], toca: [1, 8882165], elige: [1, 4903810] };
const L = 1024, sesiones = {};

async function carga(cual) {
  if (sesiones[cual]) return sesiones[cual];
  const [partes, peso] = PIEZAS[cual], todo = new Uint8Array(peso); let i = 0;
  for (let p = 0; p < partes; p++) {
    const r = await fetch(`${cual}-${p}.bin`); if (!r.ok) throw Error('modelo ' + r.status);
    if (!r.body) { const b = new Uint8Array(await r.arrayBuffer()); todo.set(b, i); i += b.length; continue; }
    for (const l = r.body.getReader(); ;) { const { done, value } = await l.read(); if (done) break; todo.set(value, i); i += value.length; postMessage({ paso: 'carga', cual, va: i / peso }); }
  }
  return sesiones[cual] = await ort.InferenceSession.create(todo, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
}
// en un teléfono no caben todos a la vez: se suelta el que ya no se usa
async function suelta(cual) { const s = sesiones[cual]; delete sesiones[cual]; await s?.release?.(); }

const lienzo = (w, h) => new OffscreenCanvas(w, h);
const pixeles = (origen, x, y, w, h, W, H, TW = W, TH = H) => { const g = lienzo(TW, TH).getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.drawImage(origen, x, y, w, h, 0, 0, W, H); return g.getImageData(0, 0, TW, TH).data; };
// cambia de tamaño una máscara, suavemente
function estira(a, W, H, w, h, UW = W, UH = H) {
  const m = new Float32Array(w * h);
  for (let j = 0; j < h; j++) { const fy = Math.min(UH - 1.001, Math.max(0, (j + .5) * UH / h - .5)), y0 = fy | 0, v = fy - y0;
    for (let i = 0; i < w; i++) { const fx = Math.min(UW - 1.001, Math.max(0, (i + .5) * UW / w - .5)), x0 = fx | 0, u = fx - x0, k = y0 * W + x0;
      m[j * w + i] = (a[k] * (1 - u) + a[k + 1] * u) * (1 - v) + (a[k + W] * (1 - u) + a[k + W + 1] * u) * v; } }
  return m;
}
async function mira(origen, x, y, w, h) {
  const s = await carga('busca'), d = pixeles(origen, x, y, w, h, L, L), n = L * L, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) t[i + c * n] = d[i * 4 + c] / 255 - .5;
  const a = (await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', t, [1, 3, L, L]) }))[s.outputNames[0]].data.slice(0, n);
  let lo = 1, hi = 0; for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (hi > .3) for (let i = 0; i < n; i++) a[i] = (a[i] - lo) / (hi - lo);
  return estira(a, L, L, w, h);
}

// promedio en cuadro de radio r, con sumas corridas
function prom(a, w, h, r) {
  const t = new Float32Array(w * h), s = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { let q = 0, f = y * w; for (let x = 0; x < Math.min(r, w); x++) q += a[f + x];
    for (let x = 0; x < w; x++) { if (x + r < w) q += a[f + x + r]; if (x - r - 1 >= 0) q -= a[f + x - r - 1]; t[f + x] = q / (Math.min(w - 1, x + r) - Math.max(0, x - r) + 1); } }
  const q = new Float64Array(w); for (let y = 0; y < Math.min(r, h); y++) for (let x = 0; x < w; x++) q[x] += t[y * w + x];
  for (let y = 0; y < h; y++) { const n = Math.min(h - 1, y + r) - Math.max(0, y - r) + 1;
    for (let x = 0; x < w; x++) { if (y + r < h) q[x] += t[(y + r) * w + x]; if (y - r - 1 >= 0) q[x] -= t[(y - r - 1) * w + x]; s[y * w + x] = q[x] / n; } }
  return s;
}
const por = (a, b) => { const c = new Float32Array(a.length); for (let i = 0; i < c.length; i++) c[i] = a[i] * b[i]; return c; };
const escalon = (x, a, b) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };

// deja la mancha más grande (y, con parte > 0, las que midan al menos esa parte): fuera macetas, manos sueltas y otros estorbos
function solo(m, w, h, parte = 0) {
  const e = 4, W = Math.ceil(w / e), H = Math.ceil(h / e), l = new Int32Array(W * H), pila = []; const mide = [0]; let n = 0, mejor = 0, id = 0;
  const si = (x, y) => m[Math.min(h - 1, y * e) * w + Math.min(w - 1, x * e)] > .35;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { if (l[y * W + x] || !si(x, y)) continue; n++; let c = 0; l[y * W + x] = n; pila.push(x, y);
    while (pila.length) { const b = pila.pop(), a = pila.pop(); c++; for (const [p, q] of [[a + 1, b], [a - 1, b], [a, b + 1], [a, b - 1]]) if (p >= 0 && q >= 0 && p < W && q < H && !l[q * W + p] && si(p, q)) { l[q * W + p] = n; pila.push(p, q); } }
    mide.push(c); if (c > mejor) { mejor = c; id = n; } }
  const k = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) k[y * w + x] = l[(y / e | 0) * W + (x / e | 0)] === id || (parte && mide[l[(y / e | 0) * W + (x / e | 0)]] > mejor * parte) ? 1 : 0;
  const s = prom(k, w, h, 14); for (let i = 0; i < m.length; i++) m[i] *= Math.min(1, s[i] * 6);
}


const caja = (m, w, h) => { let x0 = w, y0 = h, x1 = 0, y1 = 0; for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x] > .3) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; } return [x0, y0, x1 + 1, y1 + 1]; };

// Pelo por pelo: lo seguro se queda como está y solo se decide la franja de la orilla
async function pelos(o, m) {
  const { bmp, w, h } = o, n = w * h; let area = 0; for (const v of m) if (v > .5) area++;
  const d = Math.sqrt(area), fuera = Math.max(4, Math.round(d * .026)), dentro = Math.max(4, Math.round(d * .022));
  const lleno = prom(m.map(v => v > .9 ? 1 : 0), w, h, dentro), vacio = prom(m.map(v => v > .12 ? 1 : 0), w, h, fuera), tri = new Float32Array(n);
  for (let i = 0; i < n; i++) tri[i] = lleno[i] > .995 ? 1 : vacio[i] < .004 ? 0 : .5;
  // a la orilla de la foto no hay nada que decidir
  let [x0, y0, x1, y1] = caja(vacio, w, h); const mg = fuera * 3; x0 = Math.max(0, x0 - mg); y0 = Math.max(0, y0 - mg); x1 = Math.min(w, x1 + mg); y1 = Math.min(h, y1 + mg);
  const W = x1 - x0, H = y1 - y0, e = Math.min(1, o.tope / Math.max(W, H)), a = Math.round(W * e), b = Math.round(H * e), A = Math.ceil(a / 32) * 32, B = Math.ceil(b / 32) * 32, N = A * B;
  const px = pixeles(bmp, x0, y0, W, H, a, b, A, B), t = new Float32Array(4 * N);
  for (let y = 0; y < B; y++) for (let x = 0; x < A; x++) { const i = y * A + x, si = x < a && y < b; for (let c = 0; c < 3; c++) t[i + c * N] = si ? px[i * 4 + c] / 127.5 - 1 : 0;
    t[i + 3 * N] = si ? tri[Math.min(h - 1, y0 + Math.floor((y + .5) / e)) * w + Math.min(w - 1, x0 + Math.floor((x + .5) / e))] : 0; }
  const s = await carga('pelo'), r = (await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', t, [1, 4, B, A]) }))[s.outputNames[0]].data, q = estira(r, A, B, W, H, a, b), al = new Float32Array(n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; al[i] = tri[i] === 1 ? 1 : tri[i] === 0 || x < x0 || y < y0 || x >= x1 || y >= y1 ? 0 : Math.min(1, Math.max(0, (q[(y - y0) * W + x - x0] - .07) / .87)); }
  solo(al, w, h, .015);
  return { a: al, r: Math.max(4, Math.round(d / 95)) };
}

// El pelo de la orilla trae color del fondo (pasto, cielo, ropa). Se le regresa el del pelo de junto; por dentro el perro queda intacto
function limpia(o, m, a, r) {
  const { w, h } = o, n = w * h, im = new ImageData(new Uint8ClampedArray(o.px), w, h), d = im.data, I = [0, 1, 2].map(c => { const v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = d[i * 4 + c] / 255; return v; });
  const cerca = prom(a, w, h, r * 2), lejos = prom(prom(a, w, h, r * 4), w, h, r * 4), sP = new Float32Array(n), sF = new Float32Array(n);
  for (let i = 0; i < n; i++) { sP[i] = cerca[i] > .985 ? 1 : 0; sF[i] = cerca[i] < .02 ? 1 : 0; }
  const R0 = r * 7, dos = v => prom(prom(v, w, h, R0), w, h, R0), pP = dos(sP), pF = dos(sF), P = I.map(c => dos(por(c, sP))), G = I.map(c => dos(por(c, sF))), inv = a.map(v => 1 - v);
  for (const R of [r * 4, r]) { const pa = prom(a, w, h, R), pb = prom(inv, w, h, R);
    for (let c = 0; c < 3; c++) { const F = prom(por(I[c], a), w, h, R), B = prom(por(I[c], inv), w, h, R);
      for (let i = 0; i < n; i++) { if (a[i] > .985 || a[i] < .004) continue; const f = F[i] / (pa[i] + 1e-5), b = B[i] / (pb[i] + 1e-5); I[c][i] = Math.min(1, Math.max(0, f + a[i] * (I[c][i] - a[i] * f - (1 - a[i]) * b))); } } }
  for (let i = 0; i < n; i++) {
    if ((sP[i] && lejos[i] > .975) || a[i] < .004 || pP[i] < .001 || pF[i] < .001) continue;
    const p = [0, 1, 2].map(c => P[c][i] / pP[i]), g = [0, 1, 2].map(c => G[c][i] / pF[i]), x = [I[0][i], I[1][i], I[2][i]], luz = v => .3 * v[0] + .59 * v[1] + .11 * v[2], lp = luz(p), lg = luz(g), lx = luz(x);
    // tinte del fondo: lo que se aparta del gris hacia el mismo lado que el fondo, más de lo que ya trae el perro
    const tg = g.map(v => v - lg), tp = p.map(v => v - lp), tx = x.map(v => v - lx), t2 = tg[0] ** 2 + tg[1] ** 2 + tg[2] ** 2, orilla = 1 - escalon(cerca[i], .86, .985), borde = 1 - escalon(lejos[i], .8, .975);
    if (t2 > .0009) { const k = Math.max(0, ((tx[0] - tp[0]) * tg[0] + (tx[1] - tp[1]) * tg[1] + (tx[2] - tp[2]) * tg[2]) / t2) * borde; for (let c = 0; c < 3; c++) x[c] -= tg[c] * k; }
    let num = 0, den = 0; for (let c = 0; c < 3; c++) { num += (x[c] - g[c]) * (p[c] - g[c]); den += (p[c] - g[c]) ** 2; }
    const k = Math.min(1, Math.max(0, 1 - num / (den + 1e-6))) * .8 * escalon(Math.sqrt(den), .15, .45) * orilla;
    for (let c = 0; c < 3; c++) I[c][i] = Math.min(1, Math.max(0, x[c] + (p[c] - x[c]) * k));
  }
  for (let i = 0; i < n; i++) { if (!sP[i] || lejos[i] < .975) for (let c = 0; c < 3; c++) d[i * 4 + c] = I[c][i] * 255; d[i * 4 + 3] = a[i] * 255; }
  return im;
}

// de lo que encontró, solo la pieza que está bajo el dedo
function pieza(q, w, h, x, y) {
  const e = 3, W = Math.ceil(w / e), H = Math.ceil(h / e), si = (a, b) => q[Math.min(h - 1, b * e) * w + Math.min(w - 1, a * e)] > 0, v = new Uint8Array(W * H), pila = [];
  const x0 = Math.min(W - 1, x / e | 0), y0 = Math.min(H - 1, y / e | 0); for (let d = 0; d < 6 && !pila.length; d++) for (let j = -d; j <= d; j++) for (let i = -d; i <= d; i++) { const a = x0 + i, b = y0 + j; if (!pila.length && a >= 0 && b >= 0 && a < W && b < H && si(a, b)) { pila.push(a, b); v[b * W + a] = 1; } }
  while (pila.length) { const b = pila.pop(), a = pila.pop(); for (const [p, r] of [[a + 1, b], [a - 1, b], [a, b + 1], [a, b - 1]]) if (p >= 0 && r >= 0 && p < W && r < H && !v[r * W + p] && si(p, r)) { v[r * W + p] = 1; pila.push(p, r); } }
  const f = new Float32Array(w * h); for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) f[j * w + i] = q[j * w + i] > 0 && v[(j / e | 0) * W + (i / e | 0)] ? 1 : 0; return f;
}

let obra = null; // la foto que se está trabajando
async function saca() { postMessage({ paso: 'pelo' }); const { a, r } = await pelos(obra, obra.m); return limpia(obra, obra.m, a, r); }

async function recorta({ bmp, tope }) {
  const w = bmp.width, h = bmp.height, n = w * h; obra = { bmp, w, h, tope, px: pixeles(bmp, 0, 0, w, h, w, h), antes: [] };
  postMessage({ paso: 'busca' });
  let m = await mira(bmp, 0, 0, w, h); solo(m, w, h);
  let [x0, y0, x1, y1] = caja(m, w, h); if (x1 <= x0 || (x1 - x0) * (y1 - y0) < n * .01) throw Error('sin perro');
  if ((x1 - x0) * (y1 - y0) < n * .45) { // sale chico: se ve otra vez de cerca
    postMessage({ paso: 'cerca' }); const mx = (x1 - x0) * .08 | 0, my = (y1 - y0) * .08 | 0; x0 = Math.max(0, x0 - mx); y0 = Math.max(0, y0 - my); x1 = Math.min(w, x1 + mx); y1 = Math.min(h, y1 + my);
    const W = x1 - x0, H = y1 - y0, c = await mira(bmp, x0, y0, W, H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const k = (y + y0) * w + x + x0; m[k] = m[k] * .3 + c[y * W + x] * .7; } solo(m, w, h); }
  await suelta('busca'); obra.m = m; return saca();
}

// Un toque: encuentra la cosa completa que está bajo el dedo y la quita o la agrega
async function toque({ x, y, quita }) {
  const { bmp, w, h } = obra, e = L / Math.max(w, h), a = Math.round(w * e), b = Math.round(h * e), n = L * L;
  if (!obra.sam) { postMessage({ paso: 'mira' }); const s = await carga('toca'), d = pixeles(bmp, 0, 0, w, h, a, b, L, L), t = new Float32Array(3 * n), M = [.485, .456, .406], S = [.229, .224, .225];
    for (let i = 0; i < n; i++) if (d[i * 4 + 3]) for (let c = 0; c < 3; c++) t[i + c * n] = (d[i * 4 + c] / 255 - M[c]) / S[c];
    obra.sam = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', t, [1, 3, L, L]) }); await suelta('toca'); }
  const s = await carga('elige'), r = await s.run({ ...obra.sam, input_points: new ort.Tensor('float32', [x * e, y * e], [1, 1, 1, 2]), input_labels: new ort.Tensor('int64', [1n], [1, 1, 1]) });
  const k = 256, mk = r.pred_masks.data, pt = r.iou_scores.data; let perro = 0; for (const v of obra.m) if (v > .5) perro++;
  let mejor = null;
  for (let z = 0; z < 3; z++) { const q = estira(mk.subarray(z * k * k, (z + 1) * k * k), k, k, w, h, a / 4, b / 4), una = pieza(q, w, h, x, y); if (q[Math.round(y) * w + Math.round(x)] < 0) continue;
    let ar = 0, en = 0; for (let i = 0; i < q.length; i++) if (una[i]) { ar++; if (obra.m[i] > .5) en++; }
    // al quitar, nunca se lleva al perro entero; al agregar, no se trae el fondo completo
    if (quita ? en > perro * .45 : ar - en > perro * .8) continue; const p = pt[z] + Math.min(.12, ar / (w * h)); if (!mejor || p > mejor.p) mejor = { una, p }; }
  if (!mejor) throw Error('nada');
  const f = prom(mejor.una, w, h, 2); obra.antes.push(obra.m); if (obra.antes.length > 6) obra.antes.shift();
  obra.m = obra.m.map((v, i) => { const u = escalon(f[i], .3, .7); return quita ? v * (1 - u) : Math.max(v, u); }); if (quita) solo(obra.m, w, h, .03);
  return saca();
}

let fila = Promise.resolve();
onmessage = ({ data: p }) => { fila = fila.then(async () => {
  try { const t = performance.now(), im = p.toque ? await toque(p.toque) : p.regresa ? null : await recorta(p); if (!im) { obra.m = obra.antes.pop() || obra.m; return; } postMessage({ paso: 'listo', im, ms: performance.now() - t }, [im.data.buffer]); }
  catch (x) { postMessage({ paso: 'error', por: x.message }); } }); };
