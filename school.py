"""The school outline: a union of simple shapes (U-shaped block, round hall,
semicircular west wing). Everything is vectorised: x, y may be numpy arrays."""

import numpy as np

# Rectangles as (x0, y0, x1, y1), in metres.
RECTS = [
    (20, 30, 80, 45),   # main block
    (20, 12, 32, 30),   # west wing (top-left arm of the U)
    (68, 12, 80, 30),   # east wing (top-right arm of the U)
    (47, 45, 53, 47),   # corridor to the round hall
]
HALL = (50, 55, 9)                 # round hall: centre (50, 55), radius 9
SEMI = (20, 37.5, 7.5)             # semicircle: centre (20, 37.5), radius 7.5, left half only

# Bounding box of the whole school (used for rejection sampling).
BBOX = (12.5, 12, 80, 64)


def contains(x, y):
    """True where the point (x, y) lies inside the school."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    inside = np.zeros(np.broadcast(x, y).shape, dtype=bool)
    for x0, y0, x1, y1 in RECTS:
        inside |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    cx, cy, r = HALL
    inside |= (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
    cx, cy, r = SEMI
    inside |= ((x - cx) ** 2 + (y - cy) ** 2 <= r ** 2) & (x <= cx)
    return inside


def sample_uniform(rng, n=1):
    """n points uniform inside the school, by rejection sampling:
    draw uniformly in the bounding box, keep only points inside the school.
    The kept points are uniform on the school because every point of the
    school was equally likely to be drawn."""
    x0, y0, x1, y1 = BBOX
    out = []
    while len(out) < n:
        pts = rng.uniform((x0, y0), (x1, y1), size=(4 * n, 2))
        out.extend(pts[contains(pts[:, 0], pts[:, 1])])
    return np.array(out[:n])


_area_cache = None


def area():
    """|S|, the school's area, by Monte Carlo (simpler than adding up the
    overlapping shapes by hand):
    area = (bbox area) * (fraction of random bbox points inside the school)."""
    global _area_cache
    if _area_cache is None:
        rng = np.random.default_rng(0)            # fixed seed: same answer every run
        x0, y0, x1, y1 = BBOX
        pts = rng.uniform((x0, y0), (x1, y1), size=(1_000_000, 2))
        frac = contains(pts[:, 0], pts[:, 1]).mean()
        _area_cache = (x1 - x0) * (y1 - y0) * frac
    return _area_cache
