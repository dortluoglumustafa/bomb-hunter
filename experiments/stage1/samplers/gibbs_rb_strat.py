"""Card 6 (stage 1, cycle 2): gibbs_rb, with the m draws per label set spread evenly (stratified).

The chain is exactly gibbs_rb's (4000 kept sweeps, m = 6). Only the m recorded
draws of b given the labels are made differently: evenly spaced angles and one
radius per probability band, instead of m independent draws. Each row on its own
is still an exact draw from P(b | z, x); together they clump less.

Sources: stratified sampling / Latin hypercube, McKay, Beckman & Conover (1979,
Technometrics) and Owen, "Monte Carlo theory, methods and examples", ch. 10;
polar form of the normal, Box & Muller (1958). Applying it here: own (Ideator, Card 6).
"""

import os
import sys

import numpy as np

# bench.py loads this file by path, so make its neighbour gibbs_rb.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_da  # noqa: E402
import gibbs_rb  # noqa: E402
import school  # noqa: E402

counts = gibbs_rb.counts        # shared fallback counters


def draw_one_cut(m0, sd, rng):
    """Returns one exact draw from N(m0, sd^2 I) cut to the school, or None if 20 batches of 4 all miss"""
    for _ in range(gibbs_da.TRIES):
        cand = m0 + sd * rng.standard_normal((4, 2))
        ok = school.contains(cand[:, 0], cand[:, 1])
        if ok.any():
            return cand[np.argmax(ok)]
    return None


# Example output for m = 4 (one NaN row would mean "fill with the chain's b", done in gibbs_rb.sample):
# [[40.3, 37.1], [39.6, 37.8], [39.9, 36.4], [40.8, 37.5]]
def draw_many_b_strat(n0, m0, m, rng):
    """Returns m stratified draws from N(m0, s1^2 / n0) cut to the school (NaN rows where all tries failed)"""
    # No bomb-labelled particle: the conditional is uniform on the school, no stratifying
    if n0 == 0:
        return school.sample_uniform(rng, m)
    sd = gibbs_da.S1 / np.sqrt(n0)

    # Evenly spaced angles, all turned by one uniform angle
    # So each angle on its own is uniform
    theta = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(m) / m

    # One radius per probability band [k/m, (k+1)/m), bands given to the angles in random order
    # So each u on its own is uniform on (0, 1), independent of its angle
    # r = sqrt(-2 log(1 - u)) is the inverse CDF of the Rayleigh distribution,
    # the length of a standard 2-D normal vector (uniform angle + Rayleigh radius = Box-Muller)
    u = (rng.permutation(m) + rng.random(m)) / m
    r = np.sqrt(-2 * np.log1p(-u))
    rows = m0 + sd * r[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])

    # Replace (never drop) each row outside the school by an independent exact cut-to-school draw
    # Kept + replaced rows then have density f 1_S + (1 - P_in) f 1_S / P_in = f 1_S / P_in, the exact conditional
    # Dropping them instead would wrongly weight each label set by its in-school probability
    outside = ~school.contains(rows[:, 0], rows[:, 1])
    for i in np.flatnonzero(outside):
        new = draw_one_cut(m0, sd, rng)
        rows[i] = np.nan if new is None else new
    return rows


def sample(pts, rng, start=None, freeze_cw=False, n_sweeps=4000, m=6):
    """Returns an array (n_sweeps * m, 2) of bomb positions drawn from P(b | x), by gibbs_rb with stratified draws"""
    return gibbs_rb.sample(pts, rng, start=start, n_sweeps=n_sweeps, m=m, burn_in=200,
                           p_mode=0.25, freeze_cw=freeze_cw, draw_fn=draw_many_b_strat)
