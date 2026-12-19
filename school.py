"""The school outline: a union of simple shapes (U-shaped block, round hall,
semicircular west wing). Everything is vectorised: x, y may be numpy arrays."""

import numpy as np

# Note that (0,0) is upper left corner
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
    """True where the point (x, y) lies inside the school.
    Returns a list of True/False according to whether each (xi,yi) is contained in school or not"""
    # Parameters x and y are the coordinates in metres: single numbers or arrays
    # Turn both into float arrays, so the same code works for one point or many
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
    # Rejection sampling is very cool!!! :)
    x0, y0, x1, y1 = BBOX
    out = []
    # Keep drawing until we have enough points
    while len(out) < n:
        # Draw random (x, y) points in the bounding box, one point per row
        # Only about half of them land in the school
        # So we draw 4 * n, and one round is usually enough
        pts = rng.uniform((x0, y0), (x1, y1), size=(4 * n, 2))
        # Keep only the rows where contains() says True
        out.extend(pts[contains(pts[:, 0], pts[:, 1])])
    return np.array(out[:n]) # we may have collected more than n, so cut the extras


_area_cache = None


def area():
    """|S|, the school's area, by Monte Carlo (simpler than adding up the
    overlapping shapes by hand):
    area = (bbox area) * (fraction of random bbox points inside the school)."""
    # Holy method for calculating the area of any shape
    # global keyword is needed to edit the global variable inside a function
    global _area_cache
    # Calculate only on the first call, later calls reuse the saved answer
    if _area_cache is None:
        rng = np.random.default_rng(0)            # fixed seed: same answer every run
        x0, y0, x1, y1 = BBOX
        # Draw a million random points in the bounding box
        # More points means a more accurate area
        pts = rng.uniform((x0, y0), (x1, y1), size=(1_000_000, 2))
        # contains() gives True/False, which count as 1/0
        # So their mean is the fraction of points inside the school
        frac = contains(pts[:, 0], pts[:, 1]).mean()
        # Scale the bounding box area by that fraction
        _area_cache = (x1 - x0) * (y1 - y0) * frac
    return _area_cache
