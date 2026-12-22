"""Fix round (stage 1): gibbs_rb_strat_max with batched re-draws and a longer warm-up.

Same chain and settings as gibbs_rb_strat_max (4000 kept sweeps, m = 10, p_mode 0.25,
40000 rows), with two fixes found by the Lead on the confirmation rounds:
  A. Rows that fall outside the school are re-drawn from one shared pool of candidates,
     made in a few large chunks, instead of 4 candidates at a time per row.
     This changes only the speed: every replaced row is still an exact draw.
  B. A longer warm-up (BURN_IN), sized from the settle sweeps measured on the
     screening seeds by experiments/stage1/warmup.py.
The old sampler files are unchanged, so earlier results stay reproducible.

Sources: as Card 6 (gibbs_rb_strat.py) for the stratified draws; rejection sampling
from a cut distribution, Robert & Casella, "Monte Carlo Statistical Methods", §2.3.
Fixes A and B: own (Lead's diagnosis, fix round).
"""

import os
import sys

import numpy as np

# bench.py loads this file by path, so make its neighbours importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_da  # noqa: E402
import gibbs_rb  # noqa: E402
import school  # noqa: E402

counts = gibbs_rb.counts        # shared fallback counters (the same dict as gibbs_da.counts)

# Warm-up sweeps (Fix B), sized by experiments/stage1/warmup.py on screening seeds 0-299, 10 chains each:
# the slowest of 2930 chains reached the right mode after 938 sweeps, and 938 x 1.5 = 1407, rounded up to 1500
BURN_IN = 1500


# Example output for m = 4 (one NaN row would mean "fill with the chain's b", done in gibbs_rb.sample):
# [[40.3, 37.1], [39.6, 37.8], [39.9, 36.4], [40.8, 37.5]]
def draw_many_b_strat_batched(n0, m0, m, rng):
    """Returns m stratified draws from N(m0, s1^2 / n0) cut to the school, outside rows re-drawn in batches"""
    # No bomb-labelled particle: the conditional is uniform on the school, no stratifying
    if n0 == 0:
        return school.sample_uniform(rng, m)
    sd = gibbs_da.S1 / np.sqrt(n0)

    # Stratified rows, made exactly as in gibbs_rb_strat.draw_many_b_strat
    # Evenly spaced angles turned by one uniform angle, one Rayleigh radius per probability band
    theta = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(m) / m
    u = (rng.permutation(m) + rng.random(m)) / m
    r = np.sqrt(-2 * np.log1p(-u))
    rows = m0 + sd * r[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])

    # Rows outside the school must be replaced (never dropped), as in Card 6
    outside = np.flatnonzero(~school.contains(rows[:, 0], rows[:, 1]))
    k = len(outside)
    if k == 0:
        return rows

    # One shared pool of iid candidates from N(m0, sd^2 I), made in chunks of 4k, 8k, 16k ...
    # The total budget is 4 * TRIES candidates per outside row, the same as draw_one_cut's
    # The in-school candidates of an iid stream are iid exact cut draws,
    # so taking the first k of them gives k independent exact draws, whatever the chunk sizes
    budget = 4 * gibbs_da.TRIES * k
    chunk = 4 * k
    found = []
    n_found = 0
    while n_found < k and budget > 0:
        size = min(chunk, budget)
        cand = m0 + sd * rng.standard_normal((size, 2))
        cand = cand[school.contains(cand[:, 0], cand[:, 1])]   # one contains call per chunk
        found.append(cand)
        n_found += len(cand)
        budget -= size
        chunk *= 2
    new = np.concatenate(found)[:k]

    # Give the first k in-school candidates to the outside rows
    # Rows still missing after the budget stay NaN, and gibbs_rb.sample fills them with the chain's b
    rows[outside] = np.nan
    rows[outside[:len(new)]] = new
    return rows


def sample(pts, rng, start=None, freeze_cw=False):
    """Returns an array (40000, 2) of bomb positions drawn from P(b | x), by gibbs_rb_strat_max with fixes A and B"""
    return gibbs_rb.sample(pts, rng, start=start, n_sweeps=4000, m=10, burn_in=BURN_IN,
                           p_mode=0.25, freeze_cw=freeze_cw, draw_fn=draw_many_b_strat_batched)
