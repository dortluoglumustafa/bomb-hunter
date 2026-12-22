"""Card 4 (stage 1, cycle 1): reference only, not a candidate.

The Card 1 Gibbs chain (gibbs_da.py) run about 10x longer, as a near-exact
posterior sample. It fails the 1.0 s speed rule by design.
Source: own (standard practice of checking against a long reference run).
"""

import os
import sys

# bench.py loads this file by path, so make its neighbour gibbs_da.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_da  # noqa: E402

counts = gibbs_da.counts        # shared fallback counters


def sample(pts, rng, start=None, freeze_cw=False):
    """Returns an array (40000, 2) of bomb positions drawn from P(b | x), by a long Card 1 run"""
    return gibbs_da.sample(pts, rng, start=start, n_samples=40000, burn_in=1000,
                           p_mode=0.25, freeze_cw=freeze_cw)
