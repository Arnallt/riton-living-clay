// Encode Cycles renders (RGBA PNG) into AVIF + WebP at two widths for the site.
// Usage: npm run media
import sharp from 'sharp';
import { mkdirSync, existsSync } from 'node:fs';
import { fileURLToPath as p } from 'node:url';

const SRC = new URL('./out/r/', import.meta.url);
const OUT = new URL('../public/media/', import.meta.url);
mkdirSync(OUT, { recursive: true });

const jobs = {
  hero_a: [900, 1800], hero_b: [900, 1800], hero_c: [900, 1800],
  record_1: [1300, 2600], record_2: [1300, 2600], record_3: [1300, 2600],
  smoothed: [1300, 2600], cluster: [700, 1400], mark_blank: [1000, 2000], mark: [1000, 2000],
};

for (const [name, widths] of Object.entries(jobs)) {
  const src = new URL(`${name}.png`, SRC);
  if (!existsSync(src)) { console.warn('missing', name); continue; }
  for (const w of widths) {
    const base = sharp(p(src)).resize({ width: w });
    await base.clone().avif({ quality: 52, effort: 6 }).toFile(p(new URL(`${name}-${w}.avif`, OUT)));
    await base.clone().webp({ quality: 76, alphaQuality: 80 }).toFile(p(new URL(`${name}-${w}.webp`, OUT)));
  }
  console.log('encoded', name);
}
