"""Fix round, Fix B: how many sweeps the strat chain needs to reach the right mode (Implementer).

Run from the project folder, in chunks (each well under 10 min):
    .venv/bin/python experiments/stage1/warmup.py run 0 100
    .venv/bin/python experiments/stage1/warmup.py run 100 200
    .venv/bin/python experiments/stage1/warmup.py run 200 300
    .venv/bin/python experiments/stage1/warmup.py summary

Screening seeds only (0-299); confirmation seeds are refused.
For each seed s the round is built as in bench.py (rng = default_rng(s); world.new_round(rng)).
Then 10 chains, with rng = default_rng([s, 500 + k]) for k = 0..9, start from default_start
and run 3000 sweeps of the gibbs_rb chain (steps Z, W, B, C, M, p_mode 0.25). The chain's b
at the end of each sweep is traced. This is the same loop as gibbs_rb.sample during its
burn-in (no recorded draws there), copied here with a trace; gibbs_rb.py is not changed.

Settle sweep of a chain = the number of sweeps done when b is first within
max(3 m, 4 sd_ref) of the median of the seed's reference_v2 rows (sd_ref = the largest
per-axis sd of those rows). Seeds where less than 99% of the reference rows lie within
3 m of their median (spread posteriors) are skipped.
Results go to experiments/stage1/warmup/settle_<lo>_<hi>.json.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

# The game files live two folders up, the samplers in samplers/
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(HERE, "samplers"))

import gibbs_da  # noqa: E402
import world  # noqa: E402

N_SWEEPS = 3000
N_CHAINS = 10
P_MODE = 0.25
OUT_DIR = os.path.join(HERE, "warmup")
REF_DIR = os.path.join(HERE, "reference_v2")


def trace_chain(pts, rng):
    """Runs N_SWEEPS sweeps of the gibbs_rb chain from default_start; returns b after each sweep, shape (N_SWEEPS, 2)"""
    # Same start and same steps as gibbs_rb.sample in its burn-in (copied, with a trace added)
    b, c, w = gibbs_da.get_start(pts, rng, None)
    out = np.empty((N_SWEEPS, 2))
    for sweep in range(N_SWEEPS):
        n, m0, m1 = gibbs_da.draw_labels(pts, b, c, w, rng)
        w = gibbs_da.draw_w(n, w, rng)
        b = gibbs_da.draw_b(n, m0, b, rng)
        c = gibbs_da.draw_c(n, m1, c, rng)
        if rng.random() < P_MODE:
            b, c, w = gibbs_da.mode_move(pts, b, c, w, rng)
        out[sweep] = b
    return out


# Example output:
# {"seed": 7, "skipped": false, "share_3m": 0.9998, "threshold": 3.0,
#  "settle": [1, 1, 3, ...], "out_after": [0, 2, 0, ...], "last_out": [0, 140, 2, ...]}
def run_seed(seed):
    """Traces the 10 chains of one seed and returns their settle sweeps (or a skip note)"""
    # Reference centre and spread
    ref = np.load(os.path.join(REF_DIR, f"{seed}.npy")).astype(float)
    centre = np.median(ref, axis=0)
    share_3m = float((np.hypot(*(ref - centre).T) <= 3.0).mean())
    sd_ref = float(ref.std(axis=0).max())
    threshold = max(3.0, 4 * sd_ref)
    row = {"seed": seed, "share_3m": share_3m, "sd_ref": sd_ref, "threshold": threshold,
           "skipped": share_3m < 0.99}
    if row["skipped"]:
        return row

    # The round exactly as bench.py builds it
    r = world.new_round(np.random.default_rng(seed))
    pts = r["particles"]

    # Settle sweep = sweeps done when b first comes within the threshold (-1 = never in 3000)
    # out_after and last_out show whether the chain left the mode again after settling
    row["settle"], row["out_after"], row["last_out"] = [], [], []
    for k in range(N_CHAINS):
        b = trace_chain(pts, np.random.default_rng([seed, 500 + k]))
        far = np.hypot(*(b - centre).T) > threshold
        near = np.flatnonzero(~far)
        settle = int(near[0]) + 1 if len(near) else -1
        row["settle"].append(settle)
        row["out_after"].append(int(far[settle:].sum()) if settle > 0 else N_SWEEPS)
        row["last_out"].append(int(np.flatnonzero(far)[-1]) + 1 if far.any() else 0)
    return row


def run(lo, hi):
    """Runs seeds lo..hi-1 on 6 cores at most and saves one JSON file"""
    # Never touch the confirmation seeds
    if not (0 <= lo < hi <= 300):
        sys.exit("screening seeds 0-299 only")
    os.makedirs(OUT_DIR, exist_ok=True)
    with Pool(6) as pool:
        rows = pool.map(run_seed, range(lo, hi))
    with open(os.path.join(OUT_DIR, f"settle_{lo}_{hi}.json"), "w") as f:
        json.dump(rows, f)
    print(f"seeds {lo}-{hi - 1}: {sum(r['skipped'] for r in rows)} skipped")


def summary():
    """Reads all chunk files and prints the settle-sweep distribution"""
    rows = []
    for name in sorted(os.listdir(OUT_DIR)):
        if name.startswith("settle_"):
            with open(os.path.join(OUT_DIR, name)) as f:
                rows += json.load(f)
    rows.sort(key=lambda r: r["seed"])
    used = [r for r in rows if not r["skipped"]]
    skipped = [r["seed"] for r in rows if r["skipped"]]
    print(f"seeds read: {len(rows)}, used: {len(used)}, skipped (< 99% within 3 m): {len(skipped)} {skipped}")

    # Settle sweeps of all chains, and which seeds never settle
    settle = np.array([s for r in used for s in r["settle"]])
    never = sorted({r["seed"] for r in used if -1 in r["settle"]})
    print(f"chains: {len(settle)}, never settled in {N_SWEEPS}: {(settle < 0).sum()} (seeds {never})")
    ok = settle[settle > 0]
    print(f"settle sweep: median {np.median(ok):.0f}, p99 {np.percentile(ok, 99):.0f}, "
          f"p99.9 {np.percentile(ok, 99.9):.0f}, max {ok.max()}")
    for limit in (200, 500, 1000, 2000):
        seeds = sorted({r["seed"] for r in used for s in r["settle"] if s > limit or s < 0})
        n = int(((settle > limit) | (settle < 0)).sum())
        print(f"  settle after {limit}: {n} chains, seeds {seeds}")

    # Largest settle sweeps, with their seed and chain
    top = sorted(((s, r["seed"], k) for r in used for k, s in enumerate(r["settle"])), reverse=True)[:10]
    print("10 largest (settle, seed, chain k):", top)

    # Information: did any chain leave the mode again after settling?
    out_after = np.array([o for r in used for o in r["out_after"]])
    print(f"chains with any sweep beyond the threshold after settling: {(out_after > 0).sum()}; "
          f"largest count {out_after.max()}")
    worst = sorted(((o, r["seed"], k, r["last_out"][k]) for r in used for k, o in enumerate(r["out_after"])),
                   reverse=True)[:10]
    print("10 largest (sweeps out after settling, seed, chain k, last sweep out):", worst)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        summary()
