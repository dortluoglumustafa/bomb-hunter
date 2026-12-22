"""Floor of the calibration error: what a near-perfect sampler scores against the cached reference.

Run from the project folder:
    .venv/bin/python experiments/stage1/floor.py                  # v1, writes results/floor.json
    .venv/bin/python experiments/stage1/floor.py v2 0 150         # v2, seeds in chunks
    .venv/bin/python experiments/stage1/floor.py v2 150 300
    .venv/bin/python experiments/stage1/floor.py v2-summary       # writes results/floor_v2.json

v1 (after reference.py). For each screening seed s, a third long Gibbs run
(reference_long) with its own stream default_rng([s, 1003]) is drawn on the same
particles. It is independent of both reference runs (streams 1001 and 1002). Its
40000 rows have ESS ~31000, so thinning to n evenly spaced rows gives nearly
independent posterior draws:
    n = 4000  (every 10th row, the size of the baseline's output)
    n = 8000  (every 5th row, the size of gibbs_rb's output)

v2 (after reference_v2.py). The third run is gibbs_rb with default_rng([s, 2003]),
80000 sweeps, m = 1 (one row per sweep, burn-in 1000), independent of G (2001)
and M (2002). From its 80000 rows, n evenly spaced rows are kept, spread over the
whole run (rows [::80000 // n][:n]):
    n = 4000 (every 20th), 8000 (every 10th), 24000 (every 3rd), 40000 (every 2nd)
They are scored against reference v2 (reference_v2/<s>.npy).

Each set is scored exactly as bench.py scores a sampler (m_p, calibration error),
so the result is the error left by finite samples, the ellipse fit and reference noise.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402  (also makes the game files and samplers importable)
import ellipse  # noqa: E402
import world  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "samplers"))
import gibbs_rb  # noqa: E402
import reference_long  # noqa: E402

SIZES = {4000: 10, 8000: 5}       # v1: rows kept -> thinning step
SIZES_V2 = (4000, 8000, 24000, 40000)
N_THIRD_V2 = 80000                # rows of the v2 third run
ROWS_V2 = os.path.join(bench.RESULTS, "floor_v2_rows")   # one json per seed, collected by v2-summary


def floor_round(seed):
    """Scores near-independent draws of size 4000 and 8000 against the reference for one seed"""
    r = world.new_round(np.random.default_rng(seed))
    long_run = reference_long.sample(r["particles"], np.random.default_rng([seed, 1003]))
    ref = bench.load_reference(seed, "v1")
    row = {"seed": int(seed)}
    for n, step in SIZES.items():
        samples = long_run[::step][:n]
        for p in bench.PS:
            row[f"m_{p}_n{n}"] = float(ellipse.contains(ellipse.min_area_ellipse(samples, p), ref).mean())
    return row


def floor_round_v2(seed):
    """Scores evenly spaced rows of a third gibbs_rb run against reference v2, at 4 sizes, for one seed"""
    r = world.new_round(np.random.default_rng(seed))
    third = gibbs_rb.sample(r["particles"], np.random.default_rng([seed, 2003]),
                            n_sweeps=N_THIRD_V2, m=1, burn_in=1000)
    ref = bench.load_reference(seed, "v2")
    row = {"seed": int(seed)}
    for n in SIZES_V2:
        samples = third[:: N_THIRD_V2 // n][:n]
        for p in bench.PS:
            row[f"m_{p}_n{n}"] = float(ellipse.contains(ellipse.min_area_ellipse(samples, p), ref).mean())
    with open(os.path.join(ROWS_V2, f"{seed}.json"), "w") as f:
        json.dump(row, f)
    return row


def summarise(rows, sizes):
    """Same summary numbers as bench.py, once per sample size"""
    summary = {}
    for n in sizes:
        errors = [np.mean([abs(r[f"m_{p}_n{n}"] - p) for p in bench.PS]) for r in rows]
        summary[f"calibration_error_n{n}"], summary[f"calibration_error_n{n}_ci"] = bench.mean_ci(errors)
        for p in bench.PS:
            summary[f"bias_{p}_n{n}"], summary[f"bias_{p}_n{n}_ci"] = bench.mean_ci(
                [r[f"m_{p}_n{n}"] - p for r in rows])
        print(f"n={n}: calibration error {summary[f'calibration_error_n{n}']:.4f} "
              f"± {summary[f'calibration_error_n{n}_ci']:.4f}, bias "
              + ", ".join(f"{p}: {summary[f'bias_{p}_n{n}']:+.4f}" for p in bench.PS))
    return summary


if __name__ == "__main__":
    seeds = list(bench.SEED_SETS["screening"])
    mode = sys.argv[1] if len(sys.argv) > 1 else "v1"

    if mode == "v1":
        with Pool(6) as pool:
            rows = pool.map(floor_round, seeds)
        with open(os.path.join(bench.RESULTS, "floor.json"), "w") as f:
            json.dump({"summary": summarise(rows, SIZES), "rounds": rows}, f, indent=1)

    elif mode == "v2":
        # One chunk of seeds; each seed's row is saved as soon as it is done
        os.makedirs(ROWS_V2, exist_ok=True)
        chunk = [s for s in range(int(sys.argv[2]), int(sys.argv[3])) if s in seeds]
        with Pool(6) as pool:
            for row in pool.imap_unordered(floor_round_v2, chunk):
                print(row["seed"], flush=True)

    elif mode == "v2-summary":
        rows = []
        for seed in seeds:
            with open(os.path.join(ROWS_V2, f"{seed}.json")) as f:
                rows.append(json.load(f))
        with open(os.path.join(bench.RESULTS, "floor_v2.json"), "w") as f:
            json.dump({"summary": summarise(rows, SIZES_V2), "rounds": rows}, f, indent=1)
