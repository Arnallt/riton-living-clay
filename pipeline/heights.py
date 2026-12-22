"""Compose clay heightfields (units: cm) from slabs and synthetic fingerprint presses.

Each scene writes <name>_h.png (16-bit height, 0..hmax cm), <name>_b.png (8-bit burnish:
where fingers smoothed the surface) and <name>.json (size_cm, hmax) for render.py.
"""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
FP = os.path.join(HERE, 'out', 'fp')


def fbm(shape, rng, scales=(1.4, 0.45), amps=(1, .25), ppc=200):
    out = np.zeros(shape)
    for s, a in zip(scales, amps):
        s = s * ppc  # scales are in cm
        n = ndi.gaussian_filter(rng.standard_normal(shape), s)
        out += a * n / (n.std() + 1e-9)
    return out / sum(amps)


class Canvas:
    def __init__(self, w_cm, h_cm, ppc, seed=0):
        self.ppc = ppc
        self.W, self.H = int(w_cm * ppc), int(h_cm * ppc)
        self.size_cm = (w_cm, h_cm)
        self.h = np.zeros((self.H, self.W), np.float32)
        self.burnish = np.zeros_like(self.h)
        self.inside = np.zeros_like(self.h)
        self.rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.x, self.y = x / ppc, y / ppc  # cm

    def slab(self, cx, cy, a, b, thick, p=4.0, edge=0.9, wobble=0.05, scallop=0.015, undulate=0.04):
        """Hand-rolled slab: superellipse outline with uneven, thumb-scalloped edges."""
        dx, dy = self.x - cx, self.y - cy
        th = np.arctan2(dy / b, dx / a)
        r_mod = 1.0
        for f, amp in [(2, wobble), (3, wobble * .7), (5, wobble * .35), (11, scallop), (17, scallop * .7)]:
            r_mod = r_mod + amp * np.sin(f * th + self.rng.uniform(0, 6.28))
        rho = (np.abs(dx / a) ** p + np.abs(dy / b) ** p) ** (1 / p) / r_mod
        # distance-ish from edge in cm, using the smaller half-axis
        d = (1 - rho) * min(a, b)
        prof = np.clip(d / edge, 0, 1)
        prof = np.sqrt(1 - (1 - prof) ** 2)  # rounded shoulder
        und = fbm(self.h.shape, self.rng, ppc=self.ppc) * undulate
        hs = (thick + und + self.texture()) * prof
        self.h = np.maximum(self.h, hs.astype(np.float32))
        self.inside = np.maximum(self.inside, prof.astype(np.float32) ** 4)
        self.cover = np.maximum(getattr(self, 'cover', np.zeros_like(self.h)), (prof > 0).astype(np.float32))

    def texture(self):
        """Hand-worked surface: grog grain, air-bubble pits, finger-smoothing streaks."""
        p, rng, sh = self.ppc, self.rng, self.h.shape
        grain = ndi.gaussian_filter(rng.standard_normal(sh), p * 0.016)
        grain = grain / grain.std() * 0.0008
        pits = (rng.random(sh) < 1.2e-5 * (200 / p) ** 2).astype(np.float32)
        pits = ndi.gaussian_filter(pits, p * 0.018)
        pits = -pits / (pits.max() + 1e-9) * 0.018
        # streaks: noise stretched along a slowly turning direction, like a thumb smoothing wet clay
        n = rng.standard_normal(sh)
        ang = rng.uniform(0, np.pi)
        streak = ndi.gaussian_filter(n, (p * 0.05, p * 0.35)) if abs(np.cos(ang)) < .5 else ndi.gaussian_filter(n, (p * 0.35, p * 0.05))
        streak = streak / streak.std() * 0.0022 * np.clip(fbm(sh, rng, scales=(2.5,), amps=(1,), ppc=p) + .3, 0, 1)
        return grain + pits + streak

    def lump(self, cx, cy, a, b, height, wobble=0.06):
        """Domed lump of clay, as if pressed out by a palm."""
        dx, dy = self.x - cx, self.y - cy
        th = np.arctan2(dy, dx)
        r_mod = 1 + sum(wobble / (i + 1) * np.sin((i + 2) * th + self.rng.uniform(0, 6.28)) for i in range(4))
        rho = np.sqrt((dx / a) ** 2 + (dy / b) ** 2) / r_mod
        hs = height * np.clip(1 - rho ** 2, 0, 1) ** 0.55 + fbm(self.h.shape, self.rng, ppc=self.ppc) * 0.08 * (rho < 1)
        self.h = np.maximum(self.h, hs.astype(np.float32))
        self.inside = np.maximum(self.inside, (rho < 0.9).astype(np.float32))

    def press(self, fp_id, cx, cy, pad_w=1.55, rot=0.0, depth=0.09, ridge=0.016, lip=0.035,
              tilt=0.25, tilt_dir=0.0, strength=1.0):
        """Press a synthetic fingertip into the surface at (cx, cy) cm, pad width pad_w cm."""
        d = np.load(os.path.join(FP, f'fp_{fp_id}.npz'))
        n = d['ridge'].shape[0]
        s = pad_w / 368.0  # cm per source pixel (pad is 368 px wide in fingerprint.py)
        half = 0.6 * n * s * 1.25
        x0, x1 = int(max(0, (cx - half) * self.ppc)), int(min(self.W, (cx + half) * self.ppc))
        y0, y1 = int(max(0, (cy - half) * self.ppc)), int(min(self.H, (cy + half) * self.ppc))
        if x1 <= x0 or y1 <= y0:
            return
        lx, ly = self.x[y0:y1, x0:x1] - cx, self.y[y0:y1, x0:x1] - cy
        c, si = np.cos(-rot), np.sin(-rot)
        u, v = c * lx - si * ly, si * lx + c * ly  # local, cm
        su, sv = u / s + n / 2, v / s + n / 2
        coords = np.array([sv.ravel(), su.ravel()])
        samp = lambda arr, o=1, cval=0.0: ndi.map_coordinates(arr, coords, order=o, cval=cval).reshape(lx.shape)
        rid = samp(d['ridge'])
        msk = samp(d['mask'])
        r = samp(d['r'], cval=3.0)
        dirx, diry = np.cos(tilt_dir), np.sin(tilt_dir)
        lean = 1 + tilt * np.clip((lx * dirx + ly * diry) / (pad_w * 0.6), -1, 1)
        dome = np.clip(1 - r ** 2, 0, 1) ** 0.6 * lean
        press = depth * dome + ridge * msk * (rid * .5 + .5) * (0.35 + 0.65 * dome)
        ss = lambda e0, e1, t: np.clip((t - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((t - e0) / (e1 - e0), 0, 1))
        # displaced clay lip: rises smoothly outside the pad, gone well before the window edge
        ring = lip * np.exp(-((r - 1.1) / 0.12) ** 2) * ss(0.85, 1.05, r) * (1 - ss(1.18, 1.32, r)) * lean
        region = self.inside[y0:y1, x0:x1]
        # the pad flattens the grain it touches before leaving its own ridges
        loc = self.h[y0:y1, x0:x1]
        flat = np.clip(msk * 1.3, 0, 1) * region
        self.h[y0:y1, x0:x1] = loc * (1 - flat) + ndi.gaussian_filter(loc, self.ppc * 0.04) * flat
        self.h[y0:y1, x0:x1] += (strength * (ring - press) * region).astype(np.float32)
        self.burnish[y0:y1, x0:x1] = np.maximum(self.burnish[y0:y1, x0:x1], strength * msk * region)

    def scrape(self, x0, y0, x1, y1, width=2.2, depth=0.05):
        """A flat tool dragged from (x0,y0) to (x1,y1). It planes the surface down to a level:
        high clay (lips, grain) is cut away, dents deeper than the cut survive as ghosts,
        the blade leaves drag marks, and displaced clay rides up along both edges."""
        px, py = self.x - x0, self.y - y0
        vx, vy = x1 - x0, y1 - y0
        L = np.hypot(vx, vy)
        t = (px * vx + py * vy) / L ** 2
        d = (px * vy - py * vx) / L  # signed distance across the stroke, cm
        ss = lambda e0, e1, v: (lambda q: q * q * (3 - 2 * q))(np.clip((v - e0) / (e1 - e0), 0, 1))
        across = 1 - ss(width / 2 - 0.25, width / 2 + 0.05, np.abs(d))
        along = ss(-0.02, 0.06, t) * (1 - ss(0.94, 1.0, t))
        m = across * along * self.inside
        level = ndi.gaussian_filter(self.h, self.ppc * 1.5) - depth
        cut = np.minimum(self.h, level)
        # drag marks: fine grooves running along the stroke
        n = ndi.gaussian_filter(self.rng.standard_normal(self.h.shape), self.ppc * 0.02)
        ang = np.arctan2(vy, vx)
        drag = ndi.rotate(ndi.gaussian_filter1d(ndi.rotate(n, np.degrees(ang), reshape=False, order=1), self.ppc * 0.8, axis=1),
                          -np.degrees(ang), reshape=False, order=1)
        drag = drag / (drag.std() + 1e-9) * 0.004
        self.h = (self.h * (1 - m) + (cut + drag) * m).astype(np.float32)
        ridge = np.exp(-((np.abs(d) - width / 2 - 0.08) / 0.12) ** 2) * along * self.inside
        self.h += (0.022 * ridge).astype(np.float32)
        self.burnish = np.maximum(self.burnish * (1 - m), m * 0.6)

    def stamp_text(self, text, cx, cy, height_cm, depth=0.06, font=None, rot=0.0):
        """Letters pressed in like a maker's mark (rounded, uneven pressure)."""
        from PIL import ImageDraw, ImageFont
        fs = int(height_cm * self.ppc * 1.35)
        f = ImageFont.truetype(font, fs)
        bbox = f.getbbox(text)
        im = Image.new('L', (bbox[2] - bbox[0] + 40, bbox[3] - bbox[1] + 40), 0)
        ImageDraw.Draw(im).text((20 - bbox[0], 20 - bbox[1]), text, fill=255, font=f)
        im = im.rotate(np.degrees(rot), expand=True, resample=Image.BICUBIC)
        a = np.asarray(im, np.float32) / 255
        a = ndi.gaussian_filter(a, self.ppc * 0.03)
        h, w = a.shape
        X0, Y0 = int(cx * self.ppc - w / 2), int(cy * self.ppc - h / 2)
        uneven = 0.75 + 0.5 * ndi.gaussian_filter(self.rng.random(a.shape), self.ppc * .8) * 4
        uneven = np.clip(uneven, 0.6, 1.2)
        sl = (slice(Y0, Y0 + h), slice(X0, X0 + w))
        self.h[sl] -= (depth * a * uneven * self.inside[sl]).astype(np.float32)
        lipm = np.clip(ndi.gaussian_filter(a, self.ppc * .06) - a, 0, 1)
        self.h[sl] += (depth * 0.5 * lipm * self.inside[sl]).astype(np.float32)
        self.burnish[sl] = np.maximum(self.burnish[sl], a * 0.6)

    def stamp_image(self, path, cx, cy, width_cm, depth=0.07, rot=0.0):
        """Press a flat die (the logo's alpha) into the clay: soft-edged, uneven pressure, raised lip."""
        im = Image.open(path).convert('RGBA')
        w = int(width_cm * self.ppc)
        im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        if rot:
            im = im.rotate(np.degrees(rot), expand=True, resample=Image.BICUBIC)
        a = np.asarray(im, np.float32)[..., 3] / 255
        a = ndi.gaussian_filter(a, self.ppc * 0.012)
        h, w = a.shape
        X0, Y0 = int(cx * self.ppc - w / 2), int(cy * self.ppc - h / 2)
        sl = (slice(Y0, Y0 + h), slice(X0, X0 + w))
        yy, xx = np.mgrid[0:h, 0:w] / self.ppc
        uneven = 0.8 + 0.25 * (xx / xx.max()) + 0.08 * ndi.gaussian_filter(self.rng.standard_normal(a.shape), self.ppc * .5) * 8
        wall = ndi.gaussian_filter(a, self.ppc * 0.05)
        lipm = np.clip(wall - a, 0, 1)
        ins = self.inside[sl]
        self.h[sl] += ((-depth * a * np.clip(uneven, .6, 1.2) + depth * 0.45 * lipm) * ins).astype(np.float32)
        self.burnish[sl] = np.maximum(self.burnish[sl], a * 0.7 * ins)

    def save(self, name, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        h = self.h - min(0.0, float(self.h.min()))
        hmax = float(h.max())
        Image.fromarray((h / hmax * 65535).astype(np.uint16)).save(os.path.join(out_dir, name + '_h.png'))
        cov = ndi.gaussian_filter(getattr(self, 'cover', (self.h > 0.002).astype(np.float32)), 1.2)
        Image.fromarray((np.clip(cov, 0, 1) * 255).astype(np.uint8)).save(os.path.join(out_dir, name + '_a.png'))
        b = ndi.gaussian_filter(self.burnish, 2)
        Image.fromarray((np.clip(b, 0, 1) * 255).astype(np.uint8)).save(os.path.join(out_dir, name + '_b.png'))
        json.dump({'size_cm': self.size_cm, 'hmax': hmax}, open(os.path.join(out_dir, name + '.json'), 'w'))
        print(name, self.W, self.H, 'hmax', round(hmax, 3))
