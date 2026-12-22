// Encode film renders for the web: one shared crop (the union of every exposure's alpha, so the
// clay never jumps between frames), WebP with alpha at two widths, and a manifest for the page.
// Usage: node pipeline/film/encode.mjs
import sharp from 'sharp';
import { mkdirSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath as p } from 'node:url';

const R = new URL('../out/film/r/', import.meta.url);
const OUT = new URL('../../public/film/', import.meta.url);
const spec = JSON.parse(readFileSync(new URL('../out/film/film.json', import.meta.url)));
const WIDTHS = [1100, 640];
mkdirSync(OUT, { recursive: true });

const PARTIAL = process.argv.includes('--partial'); // dev only: stand in the nearest finished render for missing ones
const have = (id) => existsSync(new URL(`${id}.png`, R));
let ids = spec.jobs.map((j) => j.id).filter(have);
const src = {};
if (ids.length !== spec.jobs.length) {
  if (!PARTIAL) throw new Error(`missing renders: ${spec.jobs.length - ids.length}`);
  for (const j of spec.jobs) {
    if (have(j.id)) { src[j.id] = j.id; continue; }
    const i = +j.id.slice(1, 3);
    for (let d = 0; d < 99 && !src[j.id]; d++) for (const k of [i - d, i + d]) {
      const c = `f${String(k).padStart(2, '0')}_0`; if (k >= 0 && have(c)) { src[j.id] = c; break; }
    }
  }
  console.warn('PARTIAL: standing in', spec.jobs.length - ids.length, 'renders');
}

let box = null;
for (const id of PARTIAL ? [] : ids) {
  const { data, info } = await sharp(p(new URL(`${id}.png`, R))).extractChannel(3).raw().toBuffer({ resolveWithObject: true });
  // rows/columns with only a few visible pixels are path-tracing specks on the shadow catcher, not shadow
  const cols = new Uint32Array(info.width), rows = new Uint32Array(info.height);
  for (let y = 0; y < info.height; y++) for (let x = 0; x < info.width; x++) {
    if (data[y * info.width + x] > 6) { cols[x]++; rows[y]++; }
  }
  const on = (n) => n >= 4;
  const x0 = cols.findIndex(on), x1 = cols.findLastIndex(on), y0 = rows.findIndex(on), y1 = rows.findLastIndex(on);
  box = box ? { x0: Math.min(box.x0, x0), y0: Math.min(box.y0, y0), x1: Math.max(box.x1, x1), y1: Math.max(box.y1, y1), W: info.width, H: info.height }
            : { x0, y0, x1, y1, W: info.width, H: info.height };
}
if (!box) box = { x0: 0, y0: 0, x1: 1399, y1: 1399, W: 1400, H: 1400 }; // partial: no crop yet, later poses are taller
const pad = Math.round(box.W * 0.02);
const crop = { left: Math.max(0, box.x0 - pad), top: Math.max(0, box.y0 - pad) };
crop.width = Math.min(box.W, box.x1 + pad) - crop.left;
crop.height = Math.min(box.H, box.y1 + pad) - crop.top;
console.log('crop', crop);

// a shadow tail must fade out, never stop at the image edge: ramp alpha to 0 over the outer 7%
function feather(buf, w, h) {
  const r = 0.07;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const e = Math.min(x / w, (w - 1 - x) / w, y / h, (h - 1 - y) / h) / r;
    const o = (y * w + x) * 4;
    if (e < 1) { const k = e * e * (3 - 2 * e); buf[o + 3] *= k; }
    // the catcher's shadow comes out black; make it a warm umber so it sits on warm paper
    if (buf[o] + buf[o + 1] + buf[o + 2] < 36) { buf[o] = 58; buf[o + 1] = 44; buf[o + 2] = 34; }
  }
}

let bytes = Object.fromEntries(WIDTHS.map((w) => [w, 0]));
for (const id of PARTIAL ? spec.jobs.map((j) => j.id) : ids) {
  for (const w of WIDTHS) {
    const { data, info: m } = await sharp(p(new URL(`${src[id] || id}.png`, R))).extract(crop).resize({ width: w })
      .ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    feather(data, m.width, m.height);
    const info = await sharp(data, { raw: { width: m.width, height: m.height, channels: 4 } })
      .webp({ quality: 74, alphaQuality: 92, effort: 6 }).toFile(p(new URL(`${id}-${w}.webp`, OUT)));
    bytes[w] += info.size;
  }
}
const manifest = { aspect: +(crop.width / crop.height).toFixed(4), widths: WIDTHS, frames: spec.frames.map(({ ch, key, label, variants }) => ({ ch, key, label, variants })) };
writeFileSync(new URL('../../src/film.json', import.meta.url), JSON.stringify(manifest, null, 1));
console.log('frames', ids.length, 'bytes', bytes);
