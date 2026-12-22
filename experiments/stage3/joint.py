"""Stage 3 step 1: for every screening round and every p, the bot's ellipse and whether it holds the bomb,
for the real bomb and for K virtual bombs drawn from the reference posterior.

Run in chunks (each well under 10 min), then merge:
  .venv/bin/python experiments/stage3/joint.py run 0 150
  .venv/bin/python experiments/stage3/joint.py run 150 300
  .venv/bin/python experiments/stage3/joint.py merge
Confirmation seeds (Stage 3 step 3, used once), the same recipe into results/joint_confirm.npz:
  .venv/bin/python experiments/stage3/joint.py confirm-run 10000 10250   (and 10250 10500, 10500 10750, 10750 11000)
  .venv/bin/python experiments/stage3/joint.py confirm-merge
"""

import os
import sys
import time
from multiprocessing import Pool

import numpy as np

# The game files live two folders up, the sampler in stage1/samplers and the rule in stage2, make them importable
# (the pool workers import this file again, so this runs for them too)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1", "samplers"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage2"))

import ellipse  # noqa: E402
import gibbs_rb_strat_max_v2  # noqa: E402
import rules  # noqa: E402
import world  # noqa: E402

SEEDS = range(0, 300)                         # screening seeds (TEAM.md section 5)
CONFIRM_SEEDS = range(10_000, 11_000)         # confirmation seeds, used only in step 3
PS = np.round(np.arange(1, 20) * 0.05, 2)     # 0.05, 0.10, ..., 0.95, the same grid as stage2/rounds.npz
K = 400                                       # virtual bombs per round
REF_DIR = os.path.join(ROOT, "experiments", "stage1", "reference_v2")
# mode -> (seeds, chunk folder, output file)
MODES = {
    "screening": (SEEDS, os.path.join(HERE, "results", "chunks"), os.path.join(HERE, "results", "joint.npz")),
    "confirm": (CONFIRM_SEEDS, os.path.join(HERE, "results", "chunks_confirm"), os.path.join(HERE, "results", "joint_confirm.npz")),
}


# Example output for one seed (19 p's, K = 400):
# (area[19], params[19, 5], hit_virtual[400, 19], hit_real[19], m[19])
# e.g. area[17] = 4.1 m², params[17] = (40.2, 37.3, 1.4, 0.93, 0.61), hit_real[17] = True
def play_round(seed):
    """Samples one round once, fits every p-ellipse and checks it against the real and the virtual bombs"""
    # Same recipe as stage1/bench.py and stage2/rounds.py, so the ellipses match seed by seed
    rng = np.random.default_rng(seed)
    r = world.new_round(rng)
    samples = gibbs_rb_strat_max_v2.sample(r["particles"], rng)

    # Virtual bombs: K reference rows drawn with replacement, from their own random stream
    # The stream [seed, 3001] is separate, so it can't change the round or the sampler's draws
    ref = np.load(os.path.join(REF_DIR, f"{seed}.npy")).astype(float)
    vrng = np.random.default_rng([seed, 3001])
    bombs = ref[vrng.integers(0, len(ref), size=K)]

    # One ellipse per p; both players dig from this same list, so each virtual bomb keeps its whole hit vector
    area = np.empty(len(PS))
    params = np.empty((len(PS), 5))
    hit_virtual = np.empty((K, len(PS)), dtype=bool)
    hit_real = np.empty(len(PS), dtype=bool)
    m = np.empty(len(PS))
    for j, p in enumerate(PS):
        ell = ellipse.min_area_ellipse(samples, p)
        params[j] = ell
        area[j] = ellipse.area(ell)
        hit_virtual[:, j] = ellipse.contains(ell, bombs)
        hit_real[j] = ellipse.contains(ell, [r["bomb"]])[0]
        m[j] = ellipse.contains(ell, ref).mean()      # true probability of the ellipse, as in stage2/rounds.py
    return area, params, hit_virtual, hit_real, m


def run(start, stop, mode):
    """Plays seeds start..stop-1 of the mode's seed list on 6 cores and saves them as one chunk file"""
    t0 = time.time()
    all_seeds, chunk_dir, _ = MODES[mode]
    os.makedirs(chunk_dir, exist_ok=True)
    seeds = [s for s in all_seeds if start <= s < stop]
    # 6 of 8 cores, so the machine stays usable (TEAM.md section 4)
    with Pool(6) as pool:
        rows = pool.map(play_round, seeds)

    # Stack each output into a table with the seed first
    out = os.path.join(chunk_dir, f"joint_{start}_{stop}.npz")
    np.savez(out, seeds=np.array(seeds),
             area=np.array([row[0] for row in rows]),
             params=np.array([row[1] for row in rows]),
             hit_virtual=np.array([row[2] for row in rows]),
             hit_real=np.array([row[3] for row in rows]),
             m=np.array([row[4] for row in rows]))
    print(f"saved {out}: {len(seeds)} seeds in {time.time() - t0:.0f} s")


def merge(mode):
    """Joins the chunk files in seed order, adds the points under the final rule and saves the mode's output file"""
    all_seeds, chunk_dir, out = MODES[mode]
    # Read every chunk and sort the rows by seed
    files = sorted(f for f in os.listdir(chunk_dir) if f.startswith("joint_"))
    parts = [np.load(os.path.join(chunk_dir, f)) for f in files]
    seeds = np.concatenate([d["seeds"] for d in parts])
    order = np.argsort(seeds)
    seeds = seeds[order]
    assert np.array_equal(seeds, np.array(all_seeds)), "some seeds are missing or doubled"
    area, params, hit_virtual, hit_real = (np.concatenate([d[k] for d in parts])[order]
                                           for k in ("area", "params", "hit_virtual", "hit_real"))

    # Final Stage 2 rule: S / (A + 6 m²) on a hit, 0 on a miss (implemented in stage2/rules.py)
    on_hit, _ = rules.FINAL["R4 final S/(A + 6 m²)"](area)
    points_virtual = hit_virtual * on_hit[:, None, :]      # same ellipse for all K bombs of a round
    points_real = hit_real * on_hit

    extra = {}
    # The screening chunks were made before m was recorded (it is in stage2/rounds.npz), so m is kept only if every chunk has it
    if all("m" in d.files for d in parts):
        extra["m"] = np.concatenate([d["m"] for d in parts])[order]
    np.savez(out, seeds=seeds, p=PS, K=K, c=rules.C_FINAL, S=rules.S,
             area=area, params=params, hit_virtual=hit_virtual, hit_real=hit_real,
             points_virtual=points_virtual, points_real=points_real, **extra)
    print(f"saved {out}: hit_virtual {hit_virtual.shape}")


# Each worker process imports this file again, so the main part must stay under this check
if __name__ == "__main__":
    command = sys.argv[1]
    mode = "confirm" if command.startswith("confirm") else "screening"
    if command.endswith("run"):
        run(int(sys.argv[2]), int(sys.argv[3]), mode)
    else:
        merge(mode)
