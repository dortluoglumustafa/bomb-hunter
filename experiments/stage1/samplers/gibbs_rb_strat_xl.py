"""Card 8 (stage 1, cycle 3): Card 6 (gibbs_rb_strat.py) with 4000 sweeps and m = 20, 80000 rows.

Source: as Card 6 (stratified sampling, Box-Muller); sizing: own (Ideator, Card 8).
"""

import os
import sys

# bench.py loads this file by path, so make its neighbour gibbs_rb_strat.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_rb_strat  # noqa: E402

counts = gibbs_rb_strat.counts  # shared fallback counters


def sample(pts, rng, start=None, freeze_cw=False):
    """Returns an array (80000, 2) of bomb positions drawn from P(b | x), by Card 6 with m = 20"""
    return gibbs_rb_strat.sample(pts, rng, start=start, freeze_cw=freeze_cw, n_sweeps=4000, m=20)
