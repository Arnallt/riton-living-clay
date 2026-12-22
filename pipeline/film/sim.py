"""Living clay: a numpy sculpt simulation that writes one heightfield + pigment map per exposure.

    python film/sim.py            -> out/film/<id>.npz, out/film/film.json (render jobs + web manifest)
    python film/sim.py --sheet    -> also out/film/sheet.png, a fast top-down contact sheet for checking

State (all on an N x N grid, 16 cm square, row 0 = world y min):
    H  height in cm; below 0 is hidden under the shadow-catcher (the board)
    A  pigment absorbance (RGB, Beer-Lambert): albedo = BASE * exp(-A). Mixing/smearing = blurring A.
    B  burnish 0..1 (where a palm or tool polished the surface; slightly glossier)

The film is a list of exposures. Each transition is f(reference_state, s) so in-betweens are
recomputed from the same start; every exposure also carries its own "handling" seed so successive
frames differ by a hair, the way a stop-motion puppet does after a hand has been near it.
"""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'out', 'film')
N, S = 640, 16.0
CELL = S / N
_ax = (np.arange(N) + 0.5) * CELL - S / 2
X, Y = np.meshgrid(_ax, _ax)  # X[row, col], Y ascends with row


def lin(hexs):
    c = np.array([int(hexs[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


BASE = lin('#E2DACE')  # grey-bone stoneware: warmer read as skin (critic, round 1)  # pale, unpigmented body
PIG = {k: -np.log(lin(v) / BASE) for k, v in {
    'ochre': '#C08A2A', 'sienna': '#A8482A', 'umber': '#5A3F2E', 'terra': '#9C4A2C'}.items()}


def sstep(e0, e1, v):
    q = np.clip((v - e0) / (e1 - e0), 0, 1)
    return q * q * (3 - 2 * q)


def noise(seed, sigma_cm, shape=(N, N)):
    n = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), sigma_cm / CELL, mode='wrap')
    return n / (n.std() + 1e-9)


class State:
    def __init__(self, H, A, B):
        self.H, self.A, self.B = H, A, B

    def copy(self):
        return State(self.H.copy(), self.A.copy(), self.B.copy())


# ---- the body ------------------------------------------------------------------------------
def lump(seed=3):
    """A hand-worked lump: domed bun with steep sides, palm-patted facets, low lumps and pits."""
    rng = np.random.default_rng(seed)
    r, th = np.hypot(X, Y), np.arctan2(Y, X)
    R = 4.7 * (1 + sum(a * np.sin(k * th + rng.uniform(0, 6.28)) for k, a in [(2, .045), (3, .03), (5, .012), (7, .006)]))
    rho = r / R
    Ht = 3.1
    h = Ht * np.clip(1 - rho ** 2.6, 0, None) ** 0.62
    # palm facets: smooth-min against a few tilted planes, like a lump patted into shape
    for az, tilt, z0 in [(0.4, 0.42, 3.15), (2.6, 0.36, 3.0), (4.4, 0.5, 3.25)]:
        p = z0 - tilt * (X * np.cos(az) + Y * np.sin(az))
        k = 0.35
        hh = np.clip(k - np.abs(h - p), 0, None) / k
        h = np.minimum(h, p) - hh * hh * k / 4
    h += 0.07 * noise(seed + 1, 1.2) + 0.025 * noise(seed + 2, 0.35)
    pits = sum(ndi.gaussian_filter((rng.random((N, N)) < 2.5e-5).astype(float), sg) * sg for sg in (0.8, 1.4, 2.2))
    h -= 0.05 * pits / pits.max()
    H = np.where(rho < 1, h, -(rho - 1) * R * 3)
    H = np.maximum(H, -0.3)
    H = ndi.gaussian_filter(H, 1.4)  # a rounded foot: a one-cell cliff renders as vertical striations
    return State(H.astype(np.float32), np.zeros((N, N, 3), np.float32), np.zeros((N, N), np.float32))


# ---- operations -----------------------------------------------------------------------------
def press(st, cx, cy, r=0.62, depth=0.3, rot=0.0, elong=1.25, tilt=0.12, pig=None, amount=0.5, s=1.0, seed=0, rim=0.65, curv=1.4, pool_r=0.35, drag_k=0.35):
    """A rounded pad (thumb or tool) pressed in at (cx, cy). Clay under the pad goes; most of it
    rises as a rim, heavier on the side the thumb pushes toward. The pad leaves pigment where it touched."""
    st = st.copy()
    if s <= 0:
        return st
    cx, cy = cx + 0.06 * (1 - s) * np.cos(rot), cy + 0.06 * (1 - s) * np.sin(rot)  # the thumb rolls as it sinks
    dx, dy = X - cx, Y - cy
    c, si = np.cos(rot), np.sin(rot)
    u, v = c * dx + si * dy, -si * dx + c * dy
    d = np.hypot(u / (r * elong), v / r)
    foot = d < 0.85
    if not foot.any():
        return st
    zc = np.percentile(st.H[foot], 70)
    rho = r * 1.15  # pad curvature
    sd = np.minimum(d * r, rho * 0.999)
    z_pad = zc - depth * s + (rho - np.sqrt(rho ** 2 - sd ** 2)) * curv + tilt * u
    z_pad = np.where(d < 1.6, z_pad, 1e3)
    floor = np.where(st.H > 0.25, 0.25, st.H)
    z_pad = np.maximum(z_pad, floor)
    removed = np.clip(st.H - z_pad, 0, None)
    vol = removed.sum()
    ring = np.exp(-((d - 1.18) / 0.36) ** 2) * (1 + 0.55 * np.clip(u / r, -1, 1)) * (st.H > 0.05)
    ring *= 1 + 0.25 * noise(seed + 11, 0.12)
    ring = np.clip(ring, 0, None)
    if ring.sum() > 0:
        ring *= rim * vol / ring.sum()
    H = np.minimum(st.H - removed + ring * s, np.where(d < 1.0, z_pad, 1e3))
    st.H = H.astype(np.float32)
    touch = ndi.gaussian_filter(np.clip(removed / 0.04, 0, 1), 1.2)
    st.B = (st.B * (1 - touch)).astype(np.float32)  # pigment pads leave a matte floor, never a gloss bead
    if pig is not None:
        patch = np.clip(0.85 + 0.2 * noise(seed + 7, 0.08), 0, 1.2)
        # pigment pools in the floor, thins up the walls, and the thumb drags a little out over the rim
        pool = sstep(1.0, pool_r, d) * patch
        drag = np.exp(-((d - 1.05) / 0.25) ** 2) * np.clip(u / r, 0, 1) * drag_k
        dep = amount * s ** 2 * (pool + drag)  # the colour shows once the thumb is fully in: half-presses arrive pale
        st.A = st.A + (dep[..., None] * PIG[pig]).astype(np.float32)
    return st


def smooth_over(st, s, ang=-0.35, seed=40):
    """A damp palm drawn across the top: marks are filled and dragged, pigment smears and thins."""
    st = st.copy()
    dirx, diry = np.cos(ang), np.sin(ang)
    along = X * dirx + Y * diry
    xs = -5.2 + 10.6 * s
    W = sstep(0.55, -0.05, along - xs) * sstep(0.2, 2.2, st.H)  # behind the palm, on the upper surface
    big = ndi.gaussian_filter(st.H, 0.55 / CELL)
    Hn = st.H * (1 - 0.88 * W) + big * 0.88 * W - 0.05 * W
    bow = 0.09 * np.exp(-((along - xs - 0.25) / 0.3) ** 2) * sstep(0.2, 2.2, st.H) * (s < 0.999)
    Hn += bow
    # drag lines from the palm's creases, running with the stroke
    n = noise(seed, 0.03)
    drag = ndi.rotate(ndi.gaussian_filter1d(ndi.rotate(n, np.degrees(ang), reshape=False, order=1), 0.9 / CELL, axis=1),
                      -np.degrees(ang), reshape=False, order=1)
    Hn += 0.0035 * (0.6 + 0.4 * noise(seed + 3, 1.0)) * drag / (drag.std() + 1e-9) * W
    st.H = Hn.astype(np.float32)
    As = np.stack([_smear(st.A[..., i], ang, 0.7) for i in range(3)], -1)
    st.A = (st.A * (1 - W[..., None]) + 0.62 * As * W[..., None]).astype(np.float32)
    st.B = np.maximum(st.B * (1 - W), 0.85 * W).astype(np.float32)
    return st


def _smear(a, ang, length):
    rot = ndi.rotate(a, np.degrees(ang), reshape=False, order=1)
    rot = ndi.gaussian_filter1d(rot, length / CELL, axis=1)
    rot = ndi.shift(rot, (0, -0.4 * length / CELL), order=1)  # pigment trails behind the palm
    return ndi.rotate(rot, -np.degrees(ang), reshape=False, order=1)


def pinch(st, s, c=(0.35, 0.15), Rb=2.85, seed=60):
    """Thumbs working from the centre out: a hollow opens, its walls rise, the pigment scattered
    over the top is gathered and kneaded into the floor, where it deepens to one colour."""
    st = st.copy()
    if s <= 0:
        return st
    dx, dy = X - c[0], Y - c[1]
    r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    # 1. gather + knead pigment: sample from further out (contracts toward the centre), with a swirl
    reach = 1.55 * Rb
    w = np.clip(1 - r / reach, 0, 1)
    k = 1 + 1.1 * s * w
    sw = 1.9 * s * w ** 1.5
    sx = c[0] + k * (dx * np.cos(sw) - dy * np.sin(sw))
    sy = c[1] + k * (dx * np.sin(sw) + dy * np.cos(sw))
    coords = np.array([(sy + S / 2) / CELL - 0.5, (sx + S / 2) / CELL - 0.5])
    A = np.stack([ndi.map_coordinates(st.A[..., i], coords, order=1, mode='nearest') for i in range(3)], -1)
    inside = sstep(Rb * 1.02, Rb * 0.7, r)
    A *= (1 + 0.35 * s * inside)[..., None]
    # the gathered colours are kneaded toward one even terracotta; earlier pigments survive only as streaks
    marble = 0.5 + 0.5 * np.sin(4 * th + 7 * r / Rb + 1.6 * noise(seed, 0.5) + sw * 3)
    knead = (0.75 * s * inside)[..., None]
    Ab = np.stack([ndi.gaussian_filter(A[..., i], 0.22 / CELL) for i in range(3)], -1)
    A = A * (1 - knead) + Ab * knead
    # the reworked wall loses the stretched colour (it read as smeared finger-streaks, critic round 2)
    wallc = (sstep(Rb * 0.45, Rb * 0.62, r) * sstep(Rb * 1.05, Rb * 0.9, r) * 0.92 * s ** 1.3)[..., None]
    A = A * (1 - wallc)
    # one floor with a defined edge, laid after kneading so it stays crisp
    floor = sstep(Rb * 0.57, Rb * 0.52, r) * s ** 0.8
    one = (0.95 + 0.05 * marble)[..., None] * PIG['terra'] * 1.15
    A = A * (1 - 0.97 * floor[..., None]) + one * floor[..., None]
    st.B = (st.B * (1 - floor)).astype(np.float32)
    st.A = A.astype(np.float32)
    # the chapter-III presses are folded inward with their pigment, not painted over
    base = ndi.gaussian_filter(st.H, 0.5 / CELL)
    rel = ndi.map_coordinates(st.H - base, coords, order=1, mode='nearest') * (r < reach)
    st.H = (base + rel + (st.H - base) * (r >= reach)).astype(np.float32)
    # 2. the hollow and its walls
    hc = ndi.gaussian_filter(st.H, 0.4 / CELL)
    zt = float(hc[np.abs(r - Rb) < 0.1].mean())
    zfloor = (1 - s) * float(hc[r < 0.4].mean()) + s * 0.55
    wall = 0.95 * s
    z_in = zfloor + (zt + wall - zfloor) * np.clip(r / Rb, 0, 1) ** 2.3
    lip = 1 + 0.05 * np.sin(3 * th + 1.0) + 0.03 * np.sin(7 * th + 2.0) + 0.02 * noise(seed + 1, 0.4)
    z_in = z_in * np.where(r < Rb, 1, lip)
    removed = np.clip(st.H - z_in, 0, None) * (r < Rb)
    ringw = np.exp(-((r - Rb * 1.1) / (0.34 * Rb)) ** 2) * (st.H > 0.05) * lip
    ringw *= 0.85 * removed.sum() / max(ringw.sum(), 1e-6)
    H = st.H - removed + ringw
    # inside, the thumbs rework the surface: little of the old relief survives the hollowing
    fresh = z_in + 0.04 * noise(seed + 5, 0.3)
    keep = 1 - 0.96 * s ** 1.4
    inner = np.minimum(H, z_in) * keep + fresh * (1 - keep)
    wi = sstep(Rb * 1.02, Rb * 0.88, r)  # blend, never switch: a hard edge here renders as a crack
    H = inner * wi + H * (1 - wi)
    # 3. pinching thumb marks: facets inside the wall, appearing one by one around the bowl
    st.H = H.astype(np.float32)
    rng = np.random.default_rng(seed + 2)
    n_marks = 7
    pigs = ['ochre', 'sienna', 'umber']
    for i in range(n_marks):
        ti = max(0.0, min(1.0, s * n_marks * 1.15 - i))
        if ti <= 0:
            break
        a = i * 2 * np.pi / n_marks + rng.normal(0, 0.12)
        rr = Rb * 0.66
        # a thumb dish follows the wall (subtracted along it), unlike a flat pad which would cut a shelf
        fx, fy = c[0] + rr * np.cos(a), c[1] + rr * np.sin(a)
        u = (X - fx) * np.cos(a) + (Y - fy) * np.sin(a)
        v = -(X - fx) * np.sin(a) + (Y - fy) * np.cos(a)
        d = np.hypot(u / 0.85, v / 0.6)
        dish = np.clip(1 - d ** 2, 0, None) ** 1.5
        st.H = (st.H - 0.16 * ti * dish).astype(np.float32)
        dab = sstep(0.5, 0.2, d) * ti * (0.45 if pigs[i % 3] != 'umber' else 0.25)  # one small dab of its own colour
        st.A = (st.A + (dab * (0.85 + 0.2 * noise(seed + 30 + i, 0.06)))[..., None] * PIG[pigs[i % 3]]).astype(np.float32)
    band = np.exp(-((r - Rb * 1.03) / 0.7) ** 2)
    st.H = (st.H * (1 - 0.92 * band) + ndi.gaussian_filter(st.H, 0.26 / CELL) * 0.92 * band).astype(np.float32)
    return st


def handle(st, seed, amp=1.0, settle=0.0):
    """Per-exposure handling: the hair's-breadth differences between two frames of stop-motion,
    plus (for idle variants) the clay settling a fraction under its own weight."""
    st = st.copy()
    inside = st.H > 0
    st.H = st.H + (amp * (0.010 * noise(seed, 0.9) + 0.004 * noise(seed + 1, 0.25)) * inside).astype(np.float32)
    if settle:
        st.H = np.where(inside, st.H * (1 - settle), st.H).astype(np.float32)
    return st


# ---- the film ---------------------------------------------------------------------------------
IMPRESSIONS = [  # (x, y, rot, pigment, amount) — five separate presses, nowhere near each other
    (-2.2, 1.4, 2.6, 'ochre', 0.55), (2.1, 2.2, -0.5, 'sienna', 0.5), (0.4, -2.4, 1.3, 'ochre', 0.45),
    (-2.6, -1.2, 3.6, 'umber', 0.45), (2.7, -0.9, -1.2, 'sienna', 0.4)]


def many_presses():
    rng = np.random.default_rng(77)
    out = []
    c = np.array([0.35, 0.15])
    pigs = ['ochre', 'sienna', 'umber', 'ochre', 'sienna']
    for i in range(18):
        a = rng.uniform(0, 2 * np.pi)
        rad = 2.7 - 1.7 * (i / 17) + rng.normal(0, 0.25)  # later presses land closer to where the others are
        x, y = c + rad * np.array([np.cos(a), np.sin(a)])
        amt = rng.uniform(0.7, 0.95) * (0.5 if pigs[i % 5] == 'umber' else 1.0)  # umber stays a minority, never a dark core
        out.append((x, y, a + np.pi + rng.normal(0, 0.4), pigs[i % 5], amt, rng.uniform(0.72, 0.92)))
    return out


def film():
    """Yield (chapter, label, state_fn, cam) per exposure. Key poses are marked hold=True."""
    ex = []
    K0 = lump()
    ex.append(dict(ch=0, key=True, st=K0, label='K0 whole'))
    # T1: five separate impressions, each in two exposures (sinking, pressed)
    st = K0
    for i, (x, y, rot, pig, amt) in enumerate(IMPRESSIONS):
        for s in (0.5, 1.0):
            f = press(st, x, y, rot=rot, pig=pig, amount=amt * 2.6, s=s, seed=100 + i)
            ex.append(dict(ch=1, key=False, st=f, label=f'T1 press {i + 1} s={s}'))
        st = f
    ex[-1]['key'] = True
    ex[-1]['label'] = 'K1 impressions'
    K1 = st
    # T2: smoothed over, six exposures
    for j, s in enumerate((0.16, 0.32, 0.5, 0.68, 0.85, 1.0)):
        ex.append(dict(ch=2, key=s == 1.0, st=smooth_over(K1, s), label=('K2 smoothed' if s == 1 else f'T2 s={s}')))
    K2 = ex[-1]['st']
    # T3: many impressions, kept — two presses land per exposure, one still sinking
    mp = many_presses()
    st = K2
    for e in range(9):
        a, b = mp[2 * e], mp[2 * e + 1]
        kw = dict(depth=0.17, rim=0.1, elong=1.25, curv=0.7, pool_r=0.2, drag_k=0.0)  # shallow open ovals: marks, not beads (critic r2)
        f = press(st, a[0], a[1], r=a[5], rot=a[2], pig=a[3], amount=a[4], seed=200 + 2 * e, **kw)
        st_next = press(f, b[0], b[1], r=b[5], rot=b[2], pig=b[3], amount=b[4], seed=201 + 2 * e, **kw)
        shown = press(f, b[0], b[1], r=b[5], rot=b[2], pig=b[3], amount=b[4], seed=201 + 2 * e, s=0.5, **kw) if e < 8 else st_next
        ex.append(dict(ch=3, key=e == 8, st=shown, label=('K3 many' if e == 8 else f'T3 e={e}')))
        st = st_next
    K3 = st
    # T4: the hollow forms
    for j, s in enumerate(np.linspace(0.1, 1.0, 10)):
        ex.append(dict(ch=4, key=j == 9, st=pinch(K3, float(s)), label=('K4 hollow' if j == 9 else f'T4 s={s:.2f}')))
    return ex


def camera(i, n_total, ex):
    """Stepped camera: low and close on the whole lump, rising to look into the hollow."""
    ch = ex[i]['ch']
    t4 = [j for j, e in enumerate(ex) if e['ch'] == 4]
    f = 0.0 if ch < 4 else (t4.index(i) + 1) / len(t4)
    el = 30 + 18 * f
    az = -96 + 14 * f
    return dict(el=round(el, 2), az=round(az, 2), dist=46 - 3 * f, target=[0.2, 0.1, 1.0 - 0.3 * f])


def main(sheet=False):
    os.makedirs(OUT, exist_ok=True)
    ex = film()
    # handling noise bank: Blender adds amp * bank[k] to H, so variants cost no extra disk
    bank = np.stack([0.010 * noise(900 + 2 * k, 0.9) + 0.004 * noise(901 + 2 * k, 0.25) for k in range(8)]).astype(np.float32)
    np.save(os.path.join(OUT, 'bank.npy'), bank)
    jobs, frames = [], []
    for i, e in enumerate(ex):
        st = e['st']
        np.savez(os.path.join(OUT, f'e{i:02d}.npz'), H=st.H, alb=(BASE * np.exp(-st.A)).astype(np.float16), B=st.B.astype(np.float16))
        cam = camera(i, len(ex), ex)
        n_var = 5 if e['key'] else 3
        for v in range(n_var):
            rng = np.random.default_rng(i * 10 + v)
            jobs.append(dict(id=f'f{i:02d}_{v}', ex=f'e{i:02d}', cam=cam, noise=int((i * 3 + v) % 8),
                             amp=0.6 if v == 0 else 1.0, settle=(0.0035 * [0, 1, 2, 1, 0.5][v] if e['key'] else 0.0),
                             jitter=[float(x) for x in rng.normal(0, 1, 4)]))
        frames.append(dict(i=i, ch=e['ch'], key=e['key'], label=e['label'], variants=n_var))
        print(i, e['label'])
    json.dump(dict(jobs=jobs, frames=frames), open(os.path.join(OUT, 'film.json'), 'w'), indent=1)
    if sheet:
        contact_sheet(ex)


def contact_sheet(ex):
    from PIL import Image
    tiles = []
    for e in ex:
        st = e['st']
        gy, gx = np.gradient(st.H, CELL)
        shade = np.clip(0.55 + 0.45 * (-gx * 0.6 + gy * 0.5 + 1) / np.sqrt(gx ** 2 + gy ** 2 + 1), 0, 1.2)
        alb = BASE * np.exp(-st.A)
        img = (alb * shade[..., None]) ** (1 / 2.2)
        img = np.where((st.H > 0)[..., None], img, 0.93)
        tiles.append(Image.fromarray((np.clip(img[::-1], 0, 1) * 255).astype(np.uint8)).resize((240, 240)))
    cols = 8
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * 240, rows * 240), (238, 233, 225))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * 240, (k // cols) * 240))
    sheet.save(os.path.join(OUT, 'sheet.png'))


if __name__ == '__main__':
    main(sheet='--sheet' in sys.argv)
