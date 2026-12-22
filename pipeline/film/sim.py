"""Living clay (the cast): a numpy sculpt simulation that writes one heightfield + pigment map per exposure.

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


def handle(st, seed, amp=1.0, settle=0.0):
    """Per-exposure handling: the hair's-breadth differences between two frames of stop-motion,
    plus (for idle variants) the clay settling a fraction under its own weight."""
    st = st.copy()
    inside = st.H > 0
    st.H = st.H + (amp * (0.010 * noise(seed, 0.9) + 0.004 * noise(seed + 1, 0.25)) * inside).astype(np.float32)
    if settle:
        st.H = np.where(inside, st.H * (1 - settle), st.H).astype(np.float32)
    return st


# ---- the cast story ---------------------------------------------------------------------------
# Something nobody can see presses on the organisation. Each person feels one part of it and is left
# with a partial mark. Smoothed over, the marks crack back open. RITON keeps every mark; filled with
# plaster and lifted out, together they show the shape that made them: two gears out of step
# (the finding card's "different clocks"). Then, every week, it is worked into RITON's mark.
PLASTER = -np.log(lin('#F1EEE8') / BASE)  # brighter than the body: negative absorbance
STEEL = -np.log(lin('#42788A') / BASE)   # the RITON logo colour


def gear(cx, cy, r_root, r_tip, n, phase, hole):
    dx, dy = X - cx, Y - cy
    r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    edge = r_root + (r_tip - r_root) * sstep(-0.3, 0.4, np.cos(n * (th - phase)))
    return sstep(edge + 0.04, edge - 0.04, r) * sstep(hole - 0.04, hole + 0.04, r)


def the_shape():
    """Two gears whose teeth meet tip to tip: they are out of step, so they jam."""
    a = -0.22
    c1 = np.array([-1.15, 0.3])
    c2 = c1 + 2.32 * np.array([np.cos(a), np.sin(a)])
    g1 = gear(*c1, 1.2, 1.55, 9, a, 0.3)
    g2 = gear(*c2, 0.82, 1.15, 7, a + np.pi, 0.24)
    return np.maximum(g1, g2).astype(np.float32)


def fragments(M, n=15, seed=5):
    """Split the shape into the parts different people felt: Voronoi cells over the shape."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(M > 0.6)
    pick = [rng.integers(len(xs))]
    for _ in range(n - 1):  # farthest-point seeds: fragments of similar size, none tiny
        d = np.min([np.hypot(xs - xs[q], ys - ys[q]) for q in pick], axis=0)
        pick.append(int(np.argmax(d * rng.uniform(0.85, 1.0, len(d)))))
    sx, sy = _ax[xs[pick]], _ax[ys[pick]]
    lab = np.argmin([(X - x) ** 2 + (Y - y) ** 2 for x, y in zip(sx, sy)], axis=0)
    return [ndi.gaussian_filter((lab == q).astype(np.float32), 1.2) * M for q in range(n)]


def dent(st, F, depth=0.3, s=1.0, pig=None, amount=0.9, seed=0):
    """One person's partial mark: the fragment pressed in, the clay it moves rising as a low lip."""
    st = st.copy()
    if s <= 0:
        return st
    Fb = ndi.gaussian_filter(F, 0.05 / CELL)
    lip = np.clip(ndi.gaussian_filter(F, 0.22 / CELL) - Fb, 0, None)
    st.H = st.H - depth * s * Fb + (0.3 * depth * s * Fb.sum() / max(lip.sum(), 1e-6)) * lip
    st.B = st.B * (1 - Fb)
    if pig is not None:
        patch = 0.85 + 0.15 * noise(seed + 7, 0.08)
        st.A = st.A + ((amount * s ** 2 * Fb * patch)[..., None] * PIG[pig])
    st.H, st.A, st.B = st.H.astype(np.float32), st.A.astype(np.float32), st.B.astype(np.float32)
    return st


def cracks(st, F, s, seed=50):
    """Smoothed-over marks do not hold: hairline cracks open along where they were."""
    st = st.copy()
    if s <= 0:
        return st
    w = 0.07 / CELL  # wander the outline a little so the crack is not a tracing
    dy, dx = w * noise(seed, 0.5), w * noise(seed + 1, 0.5)
    rr, cc = np.mgrid[0:N, 0:N].astype(np.float32)
    Fw = ndi.map_coordinates(ndi.gaussian_filter(F, 1.0), [rr + dy, cc + dx], order=1)
    line = np.exp(-((Fw - 0.5) / 0.09) ** 2) * (Fw > 0.02)
    grow = sstep(1 - s, 1.15 - s, sstep(-1.2, 1.2, noise(seed + 2, 0.4)))  # cracks lengthen over the exposures
    c = ndi.gaussian_filter(line * grow * sstep(-0.3, 0.4, noise(seed + 3, 0.18)), 0.6)
    st.H = (st.H - 0.09 * c).astype(np.float32)
    st.A = (st.A + (0.5 * c)[..., None] * PIG['umber']).astype(np.float32)
    return st


def pour(st, M, S0, depth, s):
    """Plaster poured into the kept marks, rising level by level until it is flush with the clay."""
    st = st.copy()
    Mb = ndi.gaussian_filter(M, 0.05 / CELL)
    level = S0 - depth * (1 - s) - 0.01
    fill = np.clip(level - st.H, 0, None) * (Mb > 0.05)
    wet = sstep(0.0, 0.03, fill)
    st.H = (st.H + fill).astype(np.float32)
    st.A = (st.A * (1 - wet[..., None]) + PLASTER * wet[..., None]).astype(np.float32)
    st.B = (st.B * (1 - wet) + 0.25 * wet).astype(np.float32)
    return st


def unmould(st, M, S0, trace, s, rise=0.85):
    """The clay mould falls away and the cast stands where the marks were. Its face keeps a faint
    trace of every pigment that was pressed into it."""
    st = st.copy()
    Mb = ndi.gaussian_filter(M, 0.04 / CELL)
    top = sstep(0.4, 2.2, st.H)
    clay = st.H - rise * s * top
    clay = clay * (1 - 0.6 * s * top) + ndi.gaussian_filter(clay, 0.35 / CELL) * 0.6 * s * top  # the falling clay slumps
    cast = S0 + 0.03 * noise(71, 0.6) * 0.3
    st.H = (cast * Mb + clay * (1 - Mb)).astype(np.float32)
    face = PLASTER + 0.22 * s * trace
    out = sstep(0.15, 0.6, Mb)
    st.A = (st.A * (1 - out[..., None]) + face * out[..., None]).astype(np.float32)
    # outside, the mould still carries the colours where it held the marks
    return st


def r_mark(width=7.6, cx=0.1, cy=0.15):
    """The R emblem from the RITON logo, as a mask on the grid (image up = world +Y)."""
    from PIL import Image
    im = Image.open(os.path.join(HERE, '..', '..', 'public', 'brand', 'riton-logo-steel.png')).convert('RGBA')
    a = np.asarray(im)[:, :365, 3].astype(np.float32) / 255  # the emblem is the first 365 px
    h, w = a.shape
    sc = width / w
    xs = (X - cx) / sc + w / 2
    ys = (cy - Y) / sc + h / 2
    m = ndi.map_coordinates(a, [ys, xs], order=1, cval=0.0)
    return ndi.gaussian_filter(m, 0.04 / CELL).astype(np.float32)


def sdf(mask):
    """Signed distance in cm: negative inside the mask."""
    m = mask > 0.5
    return ((ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)) * CELL).astype(np.float32)


def profile(d, T, rr=0.75):
    """A slab of clay of thickness T over the footprint d<0, its edges rolled round by hand."""
    inside = np.clip(-d, 0, None)
    return np.where(d < 0, T * np.sqrt(1 - (1 - np.clip(inside / rr, 0, 1)) ** 2), -np.minimum(0.3, 3 * d))


def to_r(st4, M, Rm, s, seed=80):
    """The whole lump, cast and all, is kneaded with steel and pushed out into RITON's R."""
    st = st4.copy()
    q1 = sstep(0.0, 0.35, s)  # the cast is pressed back into the clay
    q2 = sstep(0.25, 1.0, s)  # and the whole lump is worked into the R
    Mb = ndi.gaussian_filter(M, 0.06 / CELL)
    Ha = st4.H - 0.8 * q1 * Mb
    Ha = Ha * (1 - 0.5 * q1) + ndi.gaussian_filter(Ha, 0.25 / CELL) * 0.5 * q1
    dL, dR = sdf(st4.H > 0), sdf(Rm)
    T0, T1 = 3.1, 1.55
    base0 = profile(dL, T0)
    residual = np.where(dL < 0, Ha - base0, 0.0)  # the lump's own surface, carried and flattened out
    d = (1 - q2) * dL + q2 * dR
    hand = 0.05 * noise(seed, 0.9) + 0.02 * noise(seed + 1, 0.3)  # pressed out by thumbs, not machined
    H = profile(d, T0 + (T1 - T0) * q2) + (1 - q2) * residual + q2 * hand * (d < 0)
    st.H = ndi.gaussian_filter(H, 1.0).astype(np.float32)
    # steel kneaded through: streaks first, then one even colour
    k = sstep(0.1, 1.0, s)
    marble = 0.5 + 0.5 * np.sin(5 * X / 3 + 3 * noise(seed + 2, 0.8))
    streak = np.clip(k * 1.6 * marble ** (2 - 1.5 * k) + sstep(0.6, 1.0, s), 0, 1)  # streaks, then fully worked through
    even = (0.96 + 0.04 * noise(seed + 3, 0.5))[..., None] * STEEL
    st.A = (st4.A * (1 - streak[..., None]) + even * streak[..., None]).astype(np.float32)
    st.B = (st4.B * (1 - k) + 0.3 * k).astype(np.float32)
    return st


PIGS = ['ochre', 'sienna', 'umber', 'ochre', 'sienna', 'terra']


def film():
    """Exposures as dicts: ch (page chapter), key (held pose), label, st (state)."""
    ex = []
    K0 = lump()
    S0 = K0.H.copy()
    M = the_shape()
    Fs = fragments(M)
    DEPTH = 0.32
    # hero: whole, with the faintest sign of something underneath
    k0 = K0.copy()
    k0.H = (k0.H + 0.025 * ndi.gaussian_filter(M, 0.3 / CELL)).astype(np.float32)
    ex.append(dict(ch=0, key=True, st=k0, label='K0 whole'))
    # I: five people each feel one part of it
    st = k0
    # five far-apart fragments, across both gears: no one person feels more than one part
    cen = np.array([[(X * F).sum() / F.sum(), (Y * F).sum() / F.sum()] for F in Fs])
    first = [int(np.argmin(cen[:, 0]))]
    while len(first) < 5:
        first.append(int(np.argmax(np.min([np.hypot(*(cen - cen[q]).T) for q in first], axis=0))))
    for n, q in enumerate(first):
        for s in (0.5, 1.0):
            f = dent(st, Fs[q], DEPTH, s, PIGS[q % 6], 0.95, seed=100 + q)
            ex.append(dict(ch=1, key=False, st=f, label=f'T1 mark {n + 1} s={s}'))
        st = f
    ex[-1].update(key=True, label='K1 partial marks')
    K1 = st
    # II: smoothed over ... and it cracks back open along the old marks
    for s in (0.3, 0.6, 1.0):
        ex.append(dict(ch=2, key=False, st=smooth_over(K1, s), label=f'T2 smooth s={s}'))
    sm = ex[-1]['st']
    F1 = np.maximum.reduce([Fs[q] for q in first])
    for s in (0.35, 0.7, 1.0):
        ex.append(dict(ch=2, key=s == 1.0, st=cracks(sm, F1, s), label=('K2 cracked' if s == 1.0 else f'T2 crack s={s}')))
    K2 = ex[-1]['st']
    # III: every mark is kept — the first ones re-open, the rest arrive — then plaster is poured
    st = K2
    for q in first:
        st = dent(st, Fs[q], DEPTH * 0.6, 1.0, PIGS[q % 6], 0.5, seed=300 + q)
    ex.append(dict(ch=3, key=False, st=st, label='T3 reopened'))
    rest = [q for q in range(len(Fs)) if q not in first]
    for e in range(5):
        a, b = rest[2 * e], rest[2 * e + 1]
        f = dent(st, Fs[a], DEPTH, 1.0, PIGS[a % 6], 0.9, seed=200 + a)
        ex.append(dict(ch=3, key=False, st=dent(f, Fs[b], DEPTH, 0.5, PIGS[b % 6], 0.9, seed=200 + b), label=f'T3 marks e={e}'))
        st = dent(f, Fs[b], DEPTH, 1.0, PIGS[b % 6], 0.9, seed=200 + b)
    marked = st
    trace = np.stack([ndi.gaussian_filter(marked.A[..., c], 0.06 / CELL) for c in range(3)], -1)
    for s in (0.4, 0.75, 1.0):
        ex.append(dict(ch=3, key=s == 1.0, st=pour(marked, M, S0, DEPTH, s), label=('K3 poured' if s == 1.0 else f'T3 pour s={s}')))
    K3 = ex[-1]['st']
    # IV: the mould falls away: the shape that made the marks
    for j, s in enumerate(np.linspace(0.125, 1.0, 8)):
        ex.append(dict(ch=4, key=j == 7, st=unmould(K3, M, S0, trace, float(s)), label=('K4 the cast' if j == 7 else f'T4 s={s:.2f}')))
    K4 = ex[-1]['st']
    # close: the whole lump becomes RITON's mark
    R = r_mark()
    for j, s in enumerate(np.linspace(0.125, 1.0, 8)):
        ex.append(dict(ch=6, key=j == 7, st=to_r(K4, M, R, float(s)), label=('K5 the R' if j == 7 else f'T5 s={s:.2f}')))
    return ex


def camera(i, n_total, ex):
    """Stepped camera: low and close on the whole lump, rising to look down on the cast and the mark."""
    ch = ex[i]['ch']
    t4 = [j for j, e in enumerate(ex) if e['ch'] == 4]
    f = 0.0 if ch < 4 else 1.0 if ch == 6 else (t4.index(i) + 1) / len(t4)
    el = 30 + 26 * f + (8 if ch == 6 else 0)  # the R is read from higher up
    az = -96 + 6 * f
    return dict(el=round(el, 2), az=round(az, 2), dist=46 - 4 * f, target=[0.1, 0.0, 1.0 - 0.2 * f])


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
