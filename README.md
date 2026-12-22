# RITON — "Living clay" landing page prototype

A single-page prototype for RITON. One lump of clay changes as you scroll, like a stop-motion film:

1. Five people each feel one part of a problem, and each is left with a partial mark.
2. The marks are smoothed over, and they crack open again.
3. RITON keeps every mark, and plaster is poured into them.
4. The mould falls away to reveal what made the marks: two gears out of step, the finding.
5. The whole lump is kneaded with RITON's steel blue and pushed out into the RITON R.

Type: Funnel Display 800 for headlines, Instrument Sans for text.

**This is a prototype, not the live RITON site.** Its privacy wording is awaiting founder and legal review, and it is marked `noindex`.

## Run it

Requires Node.js 20+ (tested on 24).

```bash
npm install
npm run dev        # http://localhost:4321
npm run build      # static site in dist/
npm run preview    # serve the build
npx astro check
```

Deployment: every push to `main` builds and publishes to GitHub Pages (`.github/workflows/pages.yml`). The workflow sets `BASE_PATH=/<repo-name>`, so the site works under `https://<owner>.github.io/<repo-name>/`.

## How the clay works

- **Frames:** `public/film/` holds 138 pre-rendered exposures: 42 poses plus idle "boil" takes, as WebP at 640 and 1100 px. `src/film.json` lists them.
- **Scroll and stepping:** scroll position chooses the pose. The stage steps toward it at 12 fps. When the page is still, it swaps between takes of the same pose, then rests after 45 s. There is no `requestAnimationFrame` loop.
- **Pausing and loading:** it pauses when the tab is hidden or the stage is off screen. Only the current and next chapter's frames are fetched.
- **Fallbacks:** reduced motion snaps to the five key poses with no idle. Without JavaScript, the page shows one still per chapter.

## Rebuilding the film

Needs Python 3 with numpy, scipy and Pillow, plus Blender 5.3. Not needed to run the site.

```bash
cd pipeline
python film/sim.py                 # sculpt simulation -> out/film/*.npz + film.json
blender -b --factory-startup --python film/render.py -- --res 1400 --samples 64 --out out/film/r
cd .. && node pipeline/film/encode.mjs   # shared crop + WebP -> public/film/, src/film.json
```

The render takes about 40 minutes on an RTX 4060.

## Assets

- **Clay surface texture:** Clay009 from ambientCG, licensed CC0 1.0 (`pipeline/src/ambientcg/`).
- **Everything else:** the geometry, pigment and lighting were simulated and rendered for this project. Nothing is a photograph, and no mark comes from a real person.
- **The `/impressions` page** is an earlier direction (fingerprints), kept for comparison.
