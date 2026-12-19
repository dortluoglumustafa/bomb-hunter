"""Ellipses: geometry, and the bot's 'smallest ellipse with probability p'.

An ellipse is (cx, cy, a, b, angle): centre, semi-axes a and b, rotation in radians.
"""

import numpy as np


def _local_coords(pts, cx, cy, angle):
    """Rotates the points into the ellipse's own frame (u along axis a, v along b)"""
    # Shift the points, so that the ellipse's centre becomes (0, 0)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy

    # Turn the points back by the angle, so that the ellipse is no longer tilted
    # Now the simple ellipse formula works: (u/a)^2 + (v/b)^2 <= 1
    # We apply the A.R(-theta) transformation
    # We first shift every point by a vector, then rotate them by -theta
    # We obtain point coordinates respect to the ellipse's perspective
    cos, sin = np.cos(angle), np.sin(angle)
    return dx * cos + dy * sin, -dx * sin + dy * cos


def contains(ell, pts):
    """Returns True for each point inside the ellipse: (u/a)^2 + (v/b)^2 <= 1"""
    cx, cy, a, b, angle = ell
    # atleast_2d turns a single point [x, y] into a table with one row [[x, y]]
    # So the same code works for one point or many
    u, v = _local_coords(np.atleast_2d(pts), cx, cy, angle)
    return (u / a) ** 2 + (v / b) ** 2 <= 1


def area(ell):
    """Returns the ellipse's area: pi * a * b"""
    return np.pi * ell[2] * ell[3]


def outline(ell, n=72):
    """Returns n points around the ellipse (for drawing)"""
    cx, cy, a, b, angle = ell

    # Walk once around the ellipse, as if it was not tilted and its centre was (0, 0)
    # endpoint=False because 2*pi is the same point as 0
    # t = [0.0, 0.087, 0.175, ..., 6.196]   # 0°, 5°, 10°, ..., 355°
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u, v = a * np.cos(t), b * np.sin(t)

    # Tilt the points and move them to the real centre
    # This is the opposite of _local_coords
    # column_stack transforms the array of pairs into a 72 x 2 matrix.
    cos, sin = np.cos(angle), np.sin(angle)
    return np.column_stack([cx + u * cos - v * sin, cy + u * sin + v * cos])


# Here the centre, the angle and the shape (ratio = a / b) are FIXED, only the size is unknown
# Example for p = 0.6 and 5 samples:
# r = [1.0, 2.0, 3.0, 4.0, 5.0]   how big b must be to reach each sample
# R = 3.4                         an ellipse with b = 3.4 holds 3 of the 5 samples (60%)
# samples will be the points that we obtain from world.py
def _fit(samples, p, cx, cy, angle, ratio):
    """Returns the smallest ellipse of this shape that holds a fraction p of the samples,
    the main function we are looking for"""
    u, v = _local_coords(samples, cx, cy, angle)

    # Find the 'elliptical radius' of each sample
    # Dividing u by the ratio squeezes the ellipse into a circle
    # So a sample is inside the ellipse with b = R exactly when r <= R
    r = np.sqrt((u / ratio) ** 2 + v ** 2)

    # The p-quantile is the value that a fraction p of the r's stay below
    # So it is the smallest size that covers enough samples
    # Our initial ellipse guess is with a = ratio b = 1. Then we scale it with λ. 
    # λ is determined so that the ellipse contains p frequency of the points
    λ = np.quantile(r, p)
    return (cx, cy, ratio * λ, λ, angle)


# The samples are possible bomb positions, drawn by the MCMC (inference.py)
# Each sample is equally likely, so 'fraction of samples inside' estimates P(bomb in ellipse | x)
# _fit finds the size, which leaves 4 numbers to search: cx, cy, angle, ratio
#   1. Coarse grid: try some angles and ratios from a few centres
#   2. Pattern search: improve the winner with smaller and smaller nudges
def min_area_ellipse(samples, p):
    """Finds the smallest-area ellipse that holds a fraction p of the samples"""
    # Take about 400 samples, evenly spaced
    # The next step compares every pair, which would be slow with all of them
    # rows 0, k, 2k ... are kept where k = \floor{n}{400} v 1
    sub = samples[:: max(1, len(samples) // 400)]

    # Squared distance between every pair of samples
    # The None's line up each sample against all the others, d2[i, j] is the distance from i to j
    # d2 is a diagonal matrix of distances. It is symmetric over the diagonal, and d2[ij] or d2[ji] corresponds to the distance of points i and j. 
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(axis=2)

    # Find the sample with the most close neighbours, the densest spot
    # 'Close' means below 5% of the median squared distance
    # d2 < np.median(d2) * 0.05) returns a True/False matrix where a[i][j] = True means point i and j are 'Close'
    # Summing over axis = 1, returns a 1D array where a[i] is # of close points to point i.
    # densest is the point having the most neighbours.
    closeness = (d2 < np.median(d2) * 0.05)
    densest = sub[np.argmax(closeness.sum(axis=1))]

    # Candidate centres: the mean, the median and the densest spot
    # If the samples form two groups, the mean can fall in the empty gap between them
    # The densest spot is always inside a group
    # axis=0 goes down the rows, so x and y are calculated separately
    # Example: samples = [[1, 3], [2, 1], [3, 2], [2, 4], [12, 5]]
    # mean   = [4, 3]   x: (1 + 2 + 3 + 2 + 12) / 5, the far point pulls it away
    # median = [2, 3]   x: middle of 1, 2, 2, 3, 12, the far point doesn't matter
    centres = [samples.mean(axis=0), np.median(samples, axis=0), densest]

    # Coarse grid: try every centre, angle and ratio, keep the smallest ellipse
    best = None
    for cx, cy in centres:
        # Half a turn is enough, an ellipse looks the same after 180 degrees
        for angle in np.linspace(0, np.pi, 12, endpoint=False):
            # Actually we don't need to traverse different angles for the circle where ratio = 1.
            # possible improvement.
            for ratio in (1.0, 1.5, 2.2, 3.3, 5.0):  # from a circle to a long thin ellipse
                e = _fit(samples, p, cx, cy, angle, ratio)
                # Returns a sized ellipse with cx, cy, a, b, angle.
                if best is None or area(e) < area(best):
                    best = e

    # Pattern search: start from the winner of the grid
    # best is an ellipse of the form cx, cy, a, b, angle
    # x holds the 4 numbers we search: cx, cy, angle, ratio
    # step holds the nudge size of each one
    x = np.array([best[0], best[1], best[4], best[2] / best[3]])
    step = np.array([best[3] * 0.5, best[3] * 0.5, 0.2, 0.3])
    for _ in range(90):
        improved = False
        # Nudge each number up and down, one at a time
        for i in range(4):
            for sign in (1, -1):
                trial = x.copy() # copy, so a failed nudge doesn't change x
                trial[i] += sign * step[i]
                trial[3] = max(trial[3], 1.0)        # keep a >= b ratio = a/b
                e = _fit(samples, p, *trial)
                # Keep the nudge only if the ellipse got smaller
                if area(e) < area(best):
                    best, x, improved = e, trial, True

        # No nudge helped, so we are close: halve the nudges and look more carefully
        # Stop when the centre would move less than 0.01 m (1 cm)
        if not improved:
            step /= 2
            if step[0] < 0.01:
                break
    return best
