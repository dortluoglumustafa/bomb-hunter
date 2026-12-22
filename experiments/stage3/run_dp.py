"""Stage 3 step 2 (Strategist): DP tables, policy evaluation, Monte Carlo check, plot and outputs.
Run:  .venv/bin/python experiments/stage3/run_dp.py   (about 1 min)

Writes strategy.json, policy.png and results/policy_eval.json (all in experiments/stage3).
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dp  # noqa: E402

H = 1.0                           # gap grid step of the final table (points)
MC_MATCHES = 200_000              # Monte Carlo matches per opponent type
MC_SEED = 3302                    # fixed seed of the Monte Carlo check
Z = 1.96                          # 95% intervals (TEAM.md section 5)
TYPES = [str(t) for t in dp.OPPONENTS]
out = {"note": "P(win) and P(tie) over a 10-round match from gap 0, exact backward recursion on joint.npz rows (screening seeds), gap step 1 point"}

# 1. Grid check: optimal values at steps 1, 0.5 and 0.25 (per type, and the robust mix re-drawn every round)
mixes = {t: (float(t),) for t in TYPES}
mixes["mix"] = dp.OPPONENTS
grid_check = {}
for h in (1.0, 0.5, 0.25):
    grid_check[str(h)] = {name: dp.Grid(h, mix).optimise()[2][dp.ROUNDS][1] for name, mix in mixes.items()}
print("grid check (optimal P(win) from gap 0):", json.dumps(grid_check, indent=1))

# 2. The DP tables at step H: one per type, and the robust one
grids = {name: dp.Grid(H, mix) for name, mix in mixes.items()}
tables = {name: g.optimise() for name, g in grids.items()}
N = grids["mix"].N
policies = {f"DP vs {t} only": dp.table_policy(*tables[t][:2], H, N) for t in TYPES}
policies["robust DP (mix)"] = dp.table_policy(*tables["mix"][:2], H, N)

# Robust policy evaluated on the halved grid too (same table, finer evaluation grid)
robust_h05 = [dp.Grid(0.5, (float(t),)).evaluate(policies["robust DP (mix)"])[0] for t in TYPES]

# 3. Write the robust table, then load strategy.py so the simple rule and the MC use the real functions
table = [[float(dp.PS[j]) for j in tables["mix"][0][n]] for n in range(1, dp.ROUNDS + 1)]
zero_gap = [float(dp.PS[tables["mix"][1][n]]) for n in range(1, dp.ROUNDS + 1)]
strategy = {
    "about": "Robust DP table (opponent = equal mix of p_o 0.5/0.7/0.9, re-drawn each round), rule S/(A+6), sampler gibbs_rb_strat_max_v2, joint.npz screening rows",
    "h": H, "N": N,
    "how_to_read": "table[rounds_left-1][i+N] = p for gaps in [i*h, (i+1)*h), i = -N..N-1; zero_gap[rounds_left-1] = p for a gap of exactly 0",
    "zero_gap": zero_gap, "table": table,
}
with open(os.path.join(HERE, "strategy.json"), "w") as f:
    json.dump(strategy, f)
import strategy as S  # noqa: E402

simple_vec = np.vectorize(S.choose_p_simple)
policies["simple rule"] = lambda n, gaps: np.array([dp.COL[round(float(p), 2)] for p in simple_vec(gaps, n)])
for p in dp.PS:
    policies[f"fixed p = {p:.2f}"] = dp.fixed_policy(float(p))

# 4. Exact evaluation of every policy under each fixed type, plus under the re-drawn mix (the robust DP's own model)
rows = {}
for name, pol in policies.items():
    r = {t: grids[t].evaluate(pol) for t in TYPES}
    rows[name] = {
        "win": {t: r[t][0] for t in TYPES}, "tie": {t: r[t][1] for t in TYPES},
        "win_avg": float(np.mean([r[t][0] for t in TYPES])), "tie_avg": float(np.mean([r[t][1] for t in TYPES])),
        "win_redrawn_mix": grids["mix"].evaluate(pol)[0],
    }
fixed = [f"fixed p = {p:.2f}" for p in dp.PS]
best_fixed = {t: max(fixed, key=lambda k: rows[k]["win"][t]) for t in TYPES}
best_fixed["avg"] = max(fixed, key=lambda k: rows[k]["win_avg"])
out["best_fixed"] = best_fixed
out["rows"] = rows

# 5. Monte Carlo check of the robust and simple policies: random rows of joint.npz, real float gaps
def mc(choose, p_o, rng):
    """P(win), P(tie) and 95% half-widths over MC_MATCHES matches against type p_o"""
    gap = np.zeros(MC_MATCHES)
    for n in range(dp.ROUNDS, 0, -1):
        j = choose(gap, n)
        r = rng.integers(0, len(dp.X), MC_MATCHES)
        gap += dp.X[r, j] - dp.X[r, dp.COL[p_o]]
    win, tie = (gap > 0).mean(), (gap == 0).mean()
    return {"win": win, "win_ci": Z * np.sqrt(win * (1 - win) / MC_MATCHES), "tie": tie}


def robust_lookup(gap, n):
    """Vectorised choose_p, read straight from strategy.json"""
    cell = np.clip(np.floor(gap / S.H).astype(int), -S.N, S.N - 1) + S.N
    p = np.array(S._S["table"][n - 1])[cell]
    p[gap == 0] = S._S["zero_gap"][n - 1]
    return np.array([dp.COL[round(float(q), 2)] for q in p])


# Spot check: the vectorised lookup equals the scalar choose_p, on random and edge gaps
check_rng = np.random.default_rng(1)
test_gaps = np.concatenate([check_rng.uniform(-3000, 3000, 3000), [0.0, 1e-9, -1e-9, 3000.0, -3000.0]])
lookup_ok = all(dp.PS[robust_lookup(test_gaps, n)][k] == S.choose_p(test_gaps[k], n)
                for n in range(1, 11) for k in range(len(test_gaps)))
rng = np.random.default_rng(MC_SEED)
out["monte_carlo"] = {
    "matches_per_type": MC_MATCHES, "seed": MC_SEED, "lookup_matches_choose_p": bool(lookup_ok),
    "robust DP (mix)": {t: mc(robust_lookup, float(t), rng) for t in TYPES},
    "simple rule": {t: mc(lambda g, n: policies["simple rule"](n, g), float(t), rng) for t in TYPES},
}
out["grid_check"] = grid_check
out["robust_eval_on_half_step_grid"] = dict(zip(TYPES, robust_h05))
with open(os.path.join(HERE, "results", "policy_eval.json"), "w") as f:
    json.dump(out, f, indent=1, default=float)

# 6. Plot: robust p* against gap for rounds_left = 10, 5, 3, 2, 1
show = (10, 5, 3, 2, 1)
fig, axes = plt.subplots(len(show), 1, figsize=(9, 11), sharex=True)
centres = grids["mix"].centres
keep = np.abs(centres) <= 700
for ax, n in zip(axes, show):
    ax.step(centres[keep], dp.PS[tables["mix"][0][n]][keep], where="mid", lw=1.2)
    ax.plot([0], [zero_gap[n - 1]], "o", color="C3", label="gap exactly 0")
    ax.axhline(0.85, color="grey", lw=0.6, ls="--")
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("p*")
    ax.set_title(f"rounds left = {n}", fontsize=10, loc="left")
axes[0].legend(loc="lower left", fontsize=8)
axes[-1].set_xlabel("gap = bot score - opponent score before the round (points)")
fig.suptitle("Robust strategy (opponent p_o 0.5 / 0.7 / 0.9 mixed), rule S/(A+6); dashed = 0.85")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "policy.png"), dpi=120)

# Short printout of the matrix
print(f"{'policy':22s}" + "".join(f"  vs {t}: win / tie   " for t in TYPES) + "  avg win  redrawn-mix")
for name in list(policies)[:5] + sorted(set(best_fixed.values()) | {"fixed p = 0.85", "fixed p = 0.45"}):
    r = rows[name]
    print(f"{name:22s}" + "".join(f"  {r['win'][t]:.4f} / {r['tie'][t]:.4f}  " for t in TYPES) + f"  {r['win_avg']:.4f}   {r['win_redrawn_mix']:.4f}")
print("best fixed:", best_fixed)
print("robust on half-step grid:", robust_h05)
print("MC:", json.dumps(out["monte_carlo"], indent=1, default=float))
