"""Fix round diagnostic: times one round on one core for a few sampler files, with their fill and fallback counts (Implementer).

Run from the project folder (timing only, no calibration scoring):
    .venv/bin/python experiments/stage1/time_round.py <seed> <sampler.py> [<sampler.py> ...]

The round is built as in bench.py (rng = default_rng(seed); world.new_round(rng)), and the
time covers the sampler plus ellipse.min_area_ellipse(samples, 0.9), as bench.py times it.
The shared counters are reset before each run.
"""

import os
import sys
import time

import numpy as np

# The game files live two folders up; smoke.py's loader loads a sampler by path, as bench.py does
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import ellipse  # noqa: E402
import world  # noqa: E402
from smoke import load  # noqa: E402


def main(seed, paths):
    """Times each sampler once on the round of this seed and prints seconds and counts"""
    for path in paths:
        module = load(path)

        # Reset the shared counters, so the counts belong to this run only
        for k in module.counts:
            module.counts[k] = 0

        # Same round recipe and timing span as bench.py
        rng = np.random.default_rng(seed)
        r = world.new_round(rng)
        t0 = time.perf_counter()
        samples = module.sample(r["particles"], rng)
        ellipse.min_area_ellipse(samples, 0.9)
        seconds = time.perf_counter() - t0
        print(f"{os.path.basename(path)}: seed {seed}, {seconds:.3f} s, rows {len(samples)}, counts {dict(module.counts)}")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
