"""Card 7 (stage 1, cycle 2): Card 6 (gibbs_rb_strat.py) with m = 10 draws per label set, 40000 rows.

Source: as Card 6.
"""

import os
import sys

# bench.py loads this file by path, so make its neighbour gibbs_rb_strat.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_rb_strat  # noqa: E402

counts = gibbs_rb_strat.counts  # shared fallback counters


def sample(pts, rng, start=None, freeze_cw=False):
    """Returns an array (40000, 2) of bomb positions drawn from P(b | x), by Card 6 with m = 10"""
    return gibbs_rb_strat.sample(pts, rng, start=start, freeze_cw=freeze_cw, n_sweeps=4000, m=10)
