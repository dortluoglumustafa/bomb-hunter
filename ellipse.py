"""Ellipses: geometry, and the bot's 'smallest ellipse with probability p'.

An ellipse is (cx, cy, a, b, angle): centre, semi-axes a and b, rotation in radians.
"""

import numpy as np


def _local_coords(pts, cx, cy, angle):
    """Rotate the points into the ellipse's own frame (u along axis a, v along b)."""
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    cos, sin = np.cos(angle), np.sin(angle)
    return dx * cos + dy * sin, -dx * sin + dy * cos


def contains(ell, pts):
    """True for each point inside the ellipse: (u/a)^2 + (v/b)^2 <= 1."""
    cx, cy, a, b, angle = ell
    u, v = _local_coords(np.atleast_2d(pts), cx, cy, angle)
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def area(ell):
    return np.pi * ell[2] * ell[3]


def outline(ell, n=72):
    """n points around the ellipse (for drawing)."""
    cx, cy, a, b, angle = ell
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = a * np.cos(t), b * np.sin(t)
    cos, sin = np.cos(angle), np.sin(angle)
    return np.column_stack([cx + u * cos - v * sin, cy + u * sin + v * cos])


def _fit(samples, p, cx, cy, angle, ratio):
    """For a FIXED centre, angle and shape (a = ratio * b), return the smallest
    such ellipse that contains a fraction p of the samples.

    Each sample has an 'elliptical radius' r = sqrt((u/ratio)^2 + v^2): it lies
    inside the ellipse with b = R exactly when r <= R. So the smallest R that
    covers a fraction p of the samples is the p-quantile of r.
    """
    u, v = _local_coords(samples, cx, cy, angle)
    r = np.sqrt((u / ratio) ** 2 + v ** 2)
    R = np.quantile(r, p)
    return (cx, cy, ratio * R, R, angle)


def min_area_ellipse(samples, p):
    """Smallest-area ellipse holding a fraction p of the posterior samples.

    Since each sample is equally likely, 'fraction of samples inside' estimates
    P(bomb in ellipse | x). The size is solved exactly by _fit, which leaves 4
    numbers to search: cx, cy, angle, ratio.
      1. coarse grid over angle and ratio, from a few candidate centres
      2. local 'pattern search': nudge each number, keep improvements,
         halve the nudge size when nothing improves
    """
    # Candidate centres: the mean, the median, and the sample with most
    # neighbours (the densest spot, good when the posterior has two peaks).
    sub = samples[:: max(1, len(samples) // 400)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2)
    densest = sub[np.argmax((d2 < np.median(d2) * 0.05).sum(axis=1))]
    centres = [samples.mean(axis=0), np.median(samples, axis=0), densest]

    best = None
    for cx, cy in centres:
        for angle in np.linspace(0, np.pi, 12, endpoint=False):
            for ratio in (1.0, 1.5, 2.2, 3.3, 5.0):
                e = _fit(samples, p, cx, cy, angle, ratio)
                if best is None or area(e) < area(best):
                    best = e

    # Pattern search over (cx, cy, angle, ratio).
    x = np.array([best[0], best[1], best[4], best[2] / best[3]])
    step = np.array([best[3] * 0.5, best[3] * 0.5, 0.2, 0.3])
    for _ in range(60):
        improved = False
        for i in range(4):
            for sign in (1, -1):
                trial = x.copy()
                trial[i] += sign * step[i]
                trial[3] = max(trial[3], 1.0)        # keep a >= b
                e = _fit(samples, p, *trial)
                if area(e) < area(best):
                    best, x, improved = e, trial, True
        if not improved:
            step /= 2
            if step[0] < 0.01:
                break
    return best
