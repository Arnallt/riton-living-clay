"""Synthetic fingerprint generator (no real biometrics).

Ridges grow from noise by iterative, orientation-tuned Gabor filtering over a
zero-pole orientation field (the method behind SFinGe-style synthetic prints).
Output: float32 array in [-1, 1], +1 = finger ridge, with a soft pad mask.

    python fingerprint.py out_dir  -> writes fp_<kind>_<seed>.npy + preview pngs
"""
import sys, os
import numpy as np
from PIL import Image

N = 640
PAD = (184, 235)  # pad half-axes in px; leaves room for the lip inside the canvas
BINS = 24


def orientation_field(kind, rng, n=N):
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    z = ((x - n / 2) + 1j * (y - n / 2)) / (n / 2)  # roughly [-1, 1]
    j = lambda a: complex(*a) + complex(rng.normal(0, 0.04), rng.normal(0, 0.04))
    if kind == 'loop':
        s = rng.choice([-1, 1])
        cores, deltas = [j((0.05 * s, -0.08))], [j((-0.42 * s, 0.42))]
    elif kind == 'whorl':
        cores, deltas = [j((-0.06, -0.12)), j((0.06, 0.02))], [j((-0.55, 0.45)), j((0.55, 0.5))]
    else:  # tented arch-ish: core and delta stacked closely
        cores, deltas = [j((0.0, 0.05))], [j((0.0, 0.32))]
    th = np.zeros_like(x)
    # core = index +1/2, delta = index -1/2
    for c in cores:
        th += np.angle(z - c)
    for d in deltas:
        th -= np.angle(z - d)
    th = 0.5 * th
    # gentle low-frequency wobble so no two prints share geometry
    wob = np.zeros_like(x)
    for _ in range(3):
        f = rng.uniform(1, 3)
        p = rng.uniform(0, 2 * np.pi, 2)
        wob += np.sin(f * np.pi * x / n + p[0]) * np.cos(f * np.pi * y / n + p[1])
    return th + 0.12 * wob


def gabor_bank(period, sigma, n=N):
    ks = []
    r = int(3 * sigma)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    for k in range(BINS):
        a = np.pi * k / BINS  # ridge direction; wave runs perpendicular
        u = -xx * np.sin(a) + yy * np.cos(a)
        g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * u / period)
        g -= g.mean()
        pad = np.zeros((n, n))
        pad[:g.shape[0], :g.shape[1]] = g
        pad = np.roll(pad, (-r, -r), axis=(0, 1))
        ks.append(np.fft.rfft2(pad))
    return ks


def make_print(kind='loop', seed=0, period=9.0):
    rng = np.random.default_rng(seed)
    th = np.mod(orientation_field(kind, rng), np.pi)
    ks = gabor_bank(period, sigma=period * 0.45)
    pos = th / np.pi * BINS
    k0 = np.floor(pos).astype(int) % BINS
    k1 = (k0 + 1) % BINS
    w = pos - np.floor(pos)
    img = rng.uniform(-1, 1, (N, N))
    for it in range(18):
        F = np.fft.rfft2(img)
        R = np.stack([np.fft.irfft2(F * k, s=(N, N)) for k in ks])
        out = np.take_along_axis(R, k0[None], 0)[0] * (1 - w) + np.take_along_axis(R, k1[None], 0)[0] * w
        img = np.tanh(out / (out.std() + 1e-9) * 1.6)
    # pad mask: fingertip ellipse with a hand-drawn, irregular edge
    y, x = np.mgrid[0:N, 0:N].astype(np.float64)
    ang = np.arctan2(y - N / 2, x - N / 2)
    edge = 1 + 0.035 * np.sin(3 * ang + rng.uniform(0, 6)) + 0.02 * np.sin(7 * ang + rng.uniform(0, 6))
    r = np.sqrt(((x - N / 2) / PAD[0]) ** 2 + ((y - N / 2) / PAD[1]) ** 2) / edge
    mask = np.clip((1 - r) / 0.12, 0, 1) ** 1.5
    return img.astype(np.float32), mask.astype(np.float32), r.astype(np.float32)


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    specs = [('loop', 1, 8.6), ('whorl', 2, 9.2), ('loop', 3, 9.8), ('arch', 4, 8.9),
             ('whorl', 5, 8.2), ('loop', 6, 10.2), ('loop', 7, 9.0), ('whorl', 8, 9.6)]
    for kind, seed, period in specs:
        img, mask, r = make_print(kind, seed, period)
        np.savez_compressed(os.path.join(out, f'fp_{seed}.npz'), ridge=img, mask=mask, r=r)
        prev = ((img * mask) * 0.5 + 0.5) * 255
        Image.fromarray(prev.astype(np.uint8)).save(os.path.join(out, f'fp_{seed}.png'))
        print('wrote', kind, seed)
