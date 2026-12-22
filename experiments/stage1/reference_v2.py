"""Stage 1 reference posterior, version 2: a large Gibbs scoring set G, checked against a long MH run M.

Run from the project folder:
    .venv/bin/python experiments/stage1/reference_v2.py gibbs 0 300     # G for seeds 0..299, 6 cores
    .venv/bin/python experiments/stage1/reference_v2.py mh 0 100        # M in chunks (about 20 s per round)
    .venv/bin/python experiments/stage1/reference_v2.py summary         # writes reference_v2/agreement.json
    .venv/bin/python experiments/stage1/reference_v2.py gibbs-confirm 10000 10300   # G only, for Gate 1

Confirmation seeds 10000..10999 (Gate 1, approved by the Lead): only G is built, with the
same recipe and file layout (reference_v2/<s>.npy). The MH check run is skipped for them,
since agreement was already established on the 300 screening seeds.

For each seed s (screening seeds only), the round is world.new_round(default_rng(s)), as in bench.py:
    G = gibbs_rb.sample(pts, default_rng([s, 2001]), n_sweeps=25000, m=4, burn_in=1000)
        100000 rows, saved as float32 reference_v2/<s>.npy. This is what bench.py scores against.
    M = inference.metropolis_hastings(pts, default_rng([s, 2002]), n_samples=200000)
        (default burn-in 3000 and thin 3). Every 2nd row is kept, 100000 rows as float32
        in reference_v2/check/<s>.npy. Used only for the agreement check.

Agreement check v2 (`summary`), for p in 0.5, 0.7, 0.9:
    ellipses are fitted on G only (near-independent rows, so the fit doesn't overfit)
    mM = share of M's rows inside min_area_ellipse(G, p)
    mA = share of the v1 MH rows (reference/<s>.npy rows 0..9999) inside the same ellipse (continuity)

G's own noise (`summary`), for p in 0.5, 0.7, 0.9:
    region = min_area_ellipse(M, p), which does not depend on G
    h1, h2 = share of G's first and second 50000 rows inside that region
    The halves are nearly independent, so the standard error of G's full share is
    about sd(h1 - h2) / 2 (var(h) = 2 var(full), var(h1 - h2) = 2 var(h) = 4 var(full)).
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
import gibbs_rb  # noqa: E402
import inference  # noqa: E402
import world  # noqa: E402

OUT = os.path.join(HERE, "reference_v2")
CHECK = os.path.join(OUT, "check")
ROWS = os.path.join(OUT, "agreement_rows")
V1 = os.path.join(HERE, "reference")
PS = (0.5, 0.7, 0.9)
SCREENING = range(0, 300)
CONFIRMATION = range(10_000, 11_000)


def particles(seed):
    """Rebuilds one round's particles exactly as bench.py does"""
    return world.new_round(np.random.default_rng(seed))["particles"]


def build_gibbs(seed):
    """Draws and saves the scoring set G (100000 rows) for one seed"""
    g = gibbs_rb.sample(particles(seed), np.random.default_rng([seed, 2001]),
                        n_sweeps=25000, m=4, burn_in=1000)
    np.save(os.path.join(OUT, f"{seed}.npy"), g.astype(np.float32))
    return seed


def build_mh(seed):
    """Draws the long MH check run M and saves every 2nd row (100000 rows) for one seed"""
    a = inference.metropolis_hastings(particles(seed), np.random.default_rng([seed, 2002]),
                                      n_samples=200000)
    np.save(os.path.join(CHECK, f"{seed}.npy"), a[::2].astype(np.float32))
    return seed


def check_seed(seed):
    """Agreement numbers (mM, mA) and G's half-split numbers for one seed"""
    g = np.load(os.path.join(OUT, f"{seed}.npy")).astype(float)
    m = np.load(os.path.join(CHECK, f"{seed}.npy")).astype(float)
    a = np.load(os.path.join(V1, f"{seed}.npy")).astype(float)[:10000]   # v1 run A rows
    row = {"seed": int(seed)}
    for p in PS:
        # Ellipse fitted on G only, its mass measured with the MH rows
        eg = ellipse.min_area_ellipse(g, p)
        row[f"mM_{p}"] = float(ellipse.contains(eg, m).mean())
        row[f"mA_{p}"] = float(ellipse.contains(eg, a).mean())

        # G's noise: a region that doesn't depend on G, measured with each half of G
        em = ellipse.min_area_ellipse(m, p)
        inside = ellipse.contains(em, g)
        row[f"h1_{p}"] = float(inside[:50000].mean())
        row[f"h2_{p}"] = float(inside[50000:].mean())
    with open(os.path.join(ROWS, f"{seed}.json"), "w") as f:
        json.dump(row, f)
    return row


def mean_ci(d):
    """Returns (mean, 95% half-width)"""
    d = np.asarray(d, dtype=float)
    return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def summary():
    """Runs the per-seed checks on 6 cores, then prints and saves the agreement and noise tables"""
    with Pool(6) as pool:
        rows = pool.map(check_seed, SCREENING)
    n = len(rows)

    table = {}
    for p in PS:
        # Agreement: mean of (m - p), its interval, and rounds off by more than 0.02
        for side in ("mM", "mA"):
            d = np.array([r[f"{side}_{p}"] - p for r in rows])
            mean, ci = mean_ci(d)
            table[f"{side}_{p}"] = {"mean_diff": mean, "ci": ci,
                                    "beyond_0.002_after_ci": bool(abs(mean) - ci > 0.002),
                                    "rounds_off_by_more_than_0.02": int((np.abs(d) > 0.02).sum()),
                                    "max_abs_diff": float(np.abs(d).max())}
            t = table[f"{side}_{p}"]
            print(f"{side} p={p}: mean(m-p) {mean:+.4f} ± {ci:.4f}, |m-p|>0.02 in "
                  f"{t['rounds_off_by_more_than_0.02']}/{n}, max {t['max_abs_diff']:.4f}")

        # G's noise per round, from the two halves
        diff = np.array([r[f"h1_{p}"] - r[f"h2_{p}"] for r in rows])
        table[f"G_noise_{p}"] = {"mean_abs_half_diff": float(np.abs(diff).mean()),
                                 "se_full_G": float(diff.std(ddof=1) / 2)}
        print(f"G noise p={p}: mean|h1-h2| {np.abs(diff).mean():.4f}, "
              f"SE of G's share about {diff.std(ddof=1) / 2:.4f}")

    with open(os.path.join(OUT, "agreement.json"), "w") as f:
        json.dump({"rounds": n, "summary": table, "per_round": rows}, f, indent=1)


if __name__ == "__main__":
    for d in (OUT, CHECK, ROWS):
        os.makedirs(d, exist_ok=True)
    if sys.argv[1] == "summary":
        summary()
    else:
        # "gibbs" and "mh" take screening seeds only; "gibbs-confirm" builds G for confirmation seeds only
        job = {"gibbs": build_gibbs, "mh": build_mh, "gibbs-confirm": build_gibbs}[sys.argv[1]]
        allowed = CONFIRMATION if sys.argv[1] == "gibbs-confirm" else SCREENING
        seeds = [s for s in range(int(sys.argv[2]), int(sys.argv[3])) if s in allowed]
        with Pool(6) as pool:
            for seed in pool.imap_unordered(job, seeds):
                print(seed, flush=True)
