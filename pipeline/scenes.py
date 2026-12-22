"""Heightfield scenes.  python scenes.py name [name...]"""
import os, sys
import numpy as np
from heights import Canvas, HERE

OUT = os.path.join(HERE, 'out', 'h')


def concept_a():  # macro: one thumbprint, filling the frame
    c = Canvas(7, 5, 420, seed=11)
    c.slab(3.5, 2.5, 6, 6, 0.8, edge=1.0)
    c.press(2, 3.6, 2.45, pad_w=2.2, rot=0.35, depth=0.12, ridge=0.02, tilt=0.35, tilt_dir=-1.2)
    return c


def concept_b():  # sculptural: a palm-pressed lump with a few prints on its crown
    c = Canvas(14, 10, 220, seed=12)
    c.lump(7, 5, 5.2, 3.6, 3.2)
    for i, (x, y, r) in enumerate([(5.6, 4.3, .5), (7.4, 4.1, -.2), (8.6, 5.5, -.6), (6.6, 5.9, .9)]):
        c.press(i + 1, x, y, pad_w=1.6, rot=r, depth=.1, tilt=.4, tilt_dir=r + 1.6)
    return c


def concept_c():  # document: a thin tablet with a row of impressions, read like a page
    c = Canvas(20, 13, 190, seed=13)
    c.slab(10, 6.5, 8.6, 5.6, 0.7, p=3.2, edge=0.7)
    xs = [4.2, 6.3, 8.4, 10.5, 12.6, 14.7]
    for i, x in enumerate(xs):
        c.press(i % 8 + 1, x + np.sin(i) * .2, 5.2 + np.cos(i * 1.7) * .25, pad_w=1.5, rot=np.sin(i * 2.3) * .3, depth=.08)
    c.press(7, 15.4, 9.1, pad_w=1.5, rot=.9, depth=.07)
    return c




# ---- final scenes -------------------------------------------------------------
# One tablet, 24 x 15 cm. Image y runs down; world Y = 7.5 - y, world X = x - 12.
HERO = (2, 4.3, 10.9, 0.32)  # near the bottom-left corner: the opening shot shows two real slab edges
CLUSTER_C = (15.9, 8.4)


def _prints():
    rng = np.random.default_rng(7)
    singles = [(5.2, 4.0), (9.4, 3.6), (9.8, 11.8), (12.2, 6.1), (19.6, 4.2), (20.4, 11.1), (7.0, 7.0), (13.0, 12.2), (18.3, 2.9)]
    singles = [(int(rng.integers(1, 9)), x + rng.normal(0, .15), y + rng.normal(0, .15), rng.normal(0, .5)) for x, y in singles]
    cluster = []
    while len(cluster) < 12:  # scattered presses from many hands, not a rosette
        u, v = rng.uniform(-1, 1, 2)
        if u * u + v * v > 1:
            continue
        cluster.append((len(cluster) % 8 + 1, CLUSTER_C[0] + u * 1.9, CLUSTER_C[1] + v * 1.35, rng.normal(0.2, 0.7)))
    return singles, cluster


def _record(n_single, n_cluster, seed=21):
    c = Canvas(24, 15, 200, seed=seed)
    c.slab(12, 7.5, 10.8, 6.6, 0.9, p=3.4, edge=0.95, wobble=0.035, scallop=0.012)
    fp, x, y, r = HERO
    c.press(fp, x, y, pad_w=1.6, rot=r, depth=.1, tilt=.3, tilt_dir=r + 1.4)
    singles, cluster = _prints()
    for fp, x, y, r in singles[:n_single]:
        c.press(fp, x, y, pad_w=np.random.default_rng(fp).uniform(1.35, 1.7), rot=r, depth=.085, tilt=.3, tilt_dir=r + 1.2)
    for fp, x, y, r in cluster[:n_cluster]:
        c.press(fp, x, y, pad_w=np.random.default_rng(int(x * 100)).uniform(1.35, 1.65), rot=r, depth=.075, ridge=.013, lip=.025, tilt=.35, tilt_dir=r + 1.5)
    return c


def record_1():
    return _record(0, 0)


def record_2():
    return _record(4, 3)


def record_3():
    return _record(9, 12)


def smoothed():
    c = _record(9, 12, seed=21)
    c.scrape(-1, 4.2, 25, 10.8, width=3.6, depth=0.04)
    c.scrape(2, 12.6, 15, 9.8, width=2.2, depth=0.03)
    return c


def mark():
    c = Canvas(16, 9, 220, seed=31)
    c.slab(8, 4.5, 7.0, 3.6, 0.9, p=3.0, edge=0.9, wobble=0.04)
    logo = os.path.join(HERE, '..', '..', 'site', 'public', 'brand', 'riton-logo-steel.png')
    c.stamp_image(logo, 7.2, 4.4, 8.2, depth=0.08, rot=0.02)
    c.press(5, 13.0, 5.4, pad_w=1.45, rot=0.5, depth=.09, tilt=.3, tilt_dir=2)
    return c


def mark_blank():  # the same slab before the mark is pressed
    c = Canvas(16, 9, 220, seed=31)
    c.slab(8, 4.5, 7.0, 3.6, 0.9, p=3.0, edge=0.9, wobble=0.04)
    return c


if __name__ == '__main__':
    for name in sys.argv[1:]:
        globals()[name]().save(name, OUT)
