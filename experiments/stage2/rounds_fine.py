"""Same rounds as rounds.py, but with a fine grid p = 0.70, 0.71, ..., 0.95, to place R4's best p precisely.
Run:  .venv/bin/python experiments/stage2/rounds_fine.py"""

import os
import sys
import time
from multiprocessing import Pool

import numpy as np

# The game files live two folders up and the sampler in stage1/samplers, make both importable
# (the pool workers import this file again, so this runs for them too)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1", "samplers"))

import ellipse  # noqa: E402
import gibbs_rb_strat_max_v2  # noqa: E402
import world  # noqa: E402

SEEDS = range(0, 300)                         # screening seeds only (TEAM.md section 5)
PS = np.round(np.arange(70, 96) * 0.01, 2)    # 0.70, 0.71, ..., 0.95 (26 values)
REF_DIR = os.path.join(ROOT, "experiments", "stage1", "reference_v2")
OUT = os.path.join(HERE, "rounds_fine.npz")


# Example output for 26 p's:
# (area[26], hit[26], m[26])  e.g. area[15] = 4.1 m², hit[15] = True, m[15] = 0.851
def play_round(seed):
    """Samples one round once, then fits every fine p-ellipse and scores it against the bomb and the reference"""
    # Same recipe as rounds.py and stage1/bench.py, so the rounds match seed by seed
    rng = np.random.default_rng(seed)
    r = world.new_round(rng)
    samples = gibbs_rb_strat_max_v2.sample(r["particles"], rng)

    # The reference rows give the true probability of any ellipse (Stage 1, reference v2)
    ref = np.load(os.path.join(REF_DIR, f"{seed}.npy")).astype(float)

    area, hit, m = [], [], []
    for p in PS:
        ell = ellipse.min_area_ellipse(samples, p)
        area.append(ellipse.area(ell))
        hit.append(bool(ellipse.contains(ell, [r["bomb"]])[0]))
        m.append(ellipse.contains(ell, ref).mean())
    return np.array(area), np.array(hit), np.array(m)


# Each worker process imports this file again, so the main part must stay under this check
if __name__ == "__main__":
    t0 = time.time()
    # 6 of 8 cores, so the machine stays usable (TEAM.md section 4)
    with Pool(6) as pool:
        rows = pool.map(play_round, SEEDS)

    # Stack into tables of shape (seeds, p's)
    area = np.array([row[0] for row in rows])
    hit = np.array([row[1] for row in rows])
    m = np.array([row[2] for row in rows])
    np.savez(OUT, seeds=np.array(SEEDS), p=PS, area=area, hit=hit, m=m)
    print(f"saved {OUT}: {area.shape} in {time.time() - t0:.0f} s")
