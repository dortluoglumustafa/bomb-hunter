"""Card 9 (stage 1, cycle 3): Card 6 (gibbs_rb_strat.py) with 2000 sweeps and m = 20, 40000 rows.

Same rows as gibbs_rb_strat_max, but from half as many label sets.
Source: own (Ideator, Card 9: splits the noise between label sets and draws within a label set).
"""

import os
import sys

# bench.py loads this file by path, so make its neighbour gibbs_rb_strat.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_rb_strat  # noqa: E402

counts = gibbs_rb_strat.counts  # shared fallback counters


def sample(pts, rng, start=None, freeze_cw=False):
    """Returns an array (40000, 2) of bomb positions drawn from P(b | x), by Card 6 with 2000 sweeps and m = 20"""
    return gibbs_rb_strat.sample(pts, rng, start=start, freeze_cw=freeze_cw, n_sweeps=2000, m=20)
