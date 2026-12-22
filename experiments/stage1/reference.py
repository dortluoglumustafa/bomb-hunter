"""Stage 1 reference posterior: two long runs per round, checked against each other, then pooled.

Run from the project folder:
    .venv/bin/python experiments/stage1/reference.py run 0 150      # seeds 0..149, 6 cores
    .venv/bin/python experiments/stage1/reference.py run 150 300
    .venv/bin/python experiments/stage1/reference.py summary        # writes reference/agreement.json

For each seed s (screening seeds only):
    r = world.new_round(default_rng(s))                  # same particles as bench.py
    A = inference.metropolis_hastings(pts, default_rng([s, 1001]), n_samples=40000)
        (default burn-in 3000 and thin 3)
    B = samplers/reference_long.sample(pts, default_rng([s, 1002]))   (Gibbs, 40000 rows)
    The two rng streams are separate from each other and from bench.py's default_rng(s).

Agreement check, for p in 0.5, 0.7, 0.9:
    mA = share of A's rows inside ellipse.min_area_ellipse(B, p)
    mB = share of B's rows inside ellipse.min_area_ellipse(A, p)
    If both runs sample the same posterior, mA and mB are close to p.

Pool: 10000 evenly spaced rows of A plus 10000 of B, saved as float32
reference/<s>.npy with shape (20000, 2). The per-seed agreement numbers go to
reference/agreement_rows/<s>.json, and `summary` collects them into reference/agreement.json.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

# The game files live two folders up, the samplers one folder down
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, "samplers"))

import ellipse  # noqa: E402
import inference  # noqa: E402
import reference_long  # noqa: E402
import world  # noqa: E402

OUT = os.path.join(HERE, "reference")
ROWS = os.path.join(OUT, "agreement_rows")
PS = (0.5, 0.7, 0.9)
N_LONG = 40000        # rows of each long run
N_KEEP = 10000        # rows of each run kept in the pool
SCREENING = range(0, 300)


def build_seed(seed):
    """Runs both long chains on one round, checks agreement and saves the pooled reference"""
    # Same particles as bench.py: the round comes from default_rng(seed)
    r = world.new_round(np.random.default_rng(seed))
    pts = r["particles"]

    # Two long runs with two algorithms and their own random streams
    a = inference.metropolis_hastings(pts, np.random.default_rng([seed, 1001]), n_samples=N_LONG)
    b = reference_long.sample(pts, np.random.default_rng([seed, 1002]))

    # Agreement: each run's p-ellipse should hold a share p of the other run's rows
    row = {"seed": int(seed)}
    for p in PS:
        row[f"mA_{p}"] = float(ellipse.contains(ellipse.min_area_ellipse(b, p), a).mean())
        row[f"mB_{p}"] = float(ellipse.contains(ellipse.min_area_ellipse(a, p), b).mean())

    # Pool 10000 evenly spaced rows of each run (every 4th row)
    pool = np.concatenate([a[:: N_LONG // N_KEEP][:N_KEEP], b[:: N_LONG // N_KEEP][:N_KEEP]])
    np.save(os.path.join(OUT, f"{seed}.npy"), pool.astype(np.float32))
    with open(os.path.join(ROWS, f"{seed}.json"), "w") as f:
        json.dump(row, f)
    return row


def summary():
    """Collects the per-seed agreement rows into reference/agreement.json and prints a table"""
    rows = []
    for seed in SCREENING:
        with open(os.path.join(ROWS, f"{seed}.json")) as f:
            rows.append(json.load(f))
    n = len(rows)

    # Per p and per direction: mean of (m - p) with a 95% interval, and rounds off by more than 0.03
    table = {}
    for p in PS:
        for side in ("mA", "mB"):
            d = np.array([r[f"{side}_{p}"] - p for r in rows])
            table[f"{side}_{p}"] = {
                "mean_diff": float(d.mean()),
                "ci": float(1.96 * d.std(ddof=1) / np.sqrt(n)),
                "mean_abs_diff": float(np.abs(d).mean()),
                "rounds_off_by_more_than_0.03": int((np.abs(d) > 0.03).sum()),
                "max_abs_diff": float(np.abs(d).max()),
            }
            t = table[f"{side}_{p}"]
            print(f"{side} p={p}: mean(m-p) {t['mean_diff']:+.4f} ± {t['ci']:.4f}, "
                  f"mean|m-p| {t['mean_abs_diff']:.4f}, "
                  f"|m-p|>0.03 in {t['rounds_off_by_more_than_0.03']}/{n}, max {t['max_abs_diff']:.3f}")

    with open(os.path.join(OUT, "agreement.json"), "w") as f:
        json.dump({"rounds": n, "summary": table, "per_round": rows}, f, indent=1)


if __name__ == "__main__":
    os.makedirs(ROWS, exist_ok=True)
    if sys.argv[1] == "summary":
        summary()
    else:
        # Only screening seeds are allowed, never the confirmation seeds
        lo, hi = int(sys.argv[2]), int(sys.argv[3])
        seeds = [s for s in range(lo, hi) if s in SCREENING]
        with Pool(6) as pool:
            for row in pool.imap_unordered(build_seed, seeds):
                print(row["seed"], flush=True)
