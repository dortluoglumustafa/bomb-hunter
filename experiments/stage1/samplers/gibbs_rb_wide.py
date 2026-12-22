"""Card 5 (stage 1, cycle 2): gibbs_rb with the spare time budget spent on more rows.

The same sampler as gibbs_rb.py (Card 2), with 4000 kept sweeps and m = 6 draws
per sweep, so 24000 rows instead of 8000.
Source: own (sizing of Card 2).
"""

import os
import sys

# bench.py loads this file by path, so make its neighbour gibbs_rb.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_rb  # noqa: E402

counts = gibbs_rb.counts        # shared fallback counters


def sample(pts, rng, start=None, freeze_cw=False):
    """Returns an array (24000, 2) of bomb positions drawn from P(b | x), by gibbs_rb with 4000 sweeps and m = 6"""
    return gibbs_rb.sample(pts, rng, start=start, n_sweeps=4000, m=6, burn_in=200,
                           p_mode=0.25, freeze_cw=freeze_cw)
