"""Stage 3 cycle 2 (Strategist): robustness to the opponent model.
Run:  .venv/bin/python experiments/stage3/run_robust.py   (about 4 min)

Two models of how the opponent's hits relate to the bot's (see dp.atoms):
  nested       same virtual bomb for both (joint.npz rows), the opponent's ellipse is nested with the bot's
  independent  same seed and ellipses, but the opponent's hit comes from an independent virtual bomb
Writes strategy_c2.json, policy_c2.png and results/policy_eval_c2.json.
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

H = 1.0
LOCK = (0.5, 0.7, 0.9)            # the opponent types' p's, banned for the lock-free candidates
MC_MATCHES = 200_000
MC_SEED = 3303
Z = 1.96
TYPES = dp.OPPONENTS
out = {"note": "P(win) / P(tie) over 10 rounds from gap 0, exact backward recursion, screening rows of joint.npz, gap step 1"}

# 1. Grid check for the new models: optimal values at steps 1 and 0.5
grid_check = {}
for h in (1.0, 0.5):
    grid_check[str(h)] = {f"independent {t}": dp.Grid(h, (t,), "independent").optimise()[2][dp.ROUNDS][1] for t in TYPES}
    grid_check[str(h)]["independent mix"] = dp.Grid(h, TYPES, "independent").optimise()[2][dp.ROUNDS][1]
    grid_check[str(h)]["independent mix, lock-free"] = dp.Grid(h, TYPES, "independent").optimise(LOCK)[2][dp.ROUNDS][1]
    grid_check[str(h)]["both mix, lock-free"] = dp.Grid(h, TYPES, "both").optimise(LOCK)[2][dp.ROUNDS][1]
out["grid_check"] = grid_check
print("grid check:", json.dumps(grid_check, indent=1))

# 2. Evaluation grids (one per model and type) and the DP tables
G = {(m, t): dp.Grid(H, (t,), m) for m in dp.MODELS for t in TYPES}
g_ind = dp.Grid(H, TYPES, "independent")
g_both = dp.Grid(H, TYPES, "both")
N = g_both.N
ind_types = {t: G[("independent", t)].optimise() for t in TYPES}
ind_mix = g_ind.optimise()
ind_free = g_ind.optimise(LOCK)            # candidate A: independent-hit mix, opponent types' p's banned
both_free = g_both.optimise(LOCK)          # reference: mix of both models, lock-free
both_all = g_both.optimise()               # reference: mix of both models, lock-in allowed

# 3. Write candidate A's table, then load strategy.py for the real choose_p functions
table = [[float(dp.PS[j]) for j in ind_free[0][n]] for n in range(1, dp.ROUNDS + 1)]
zero_gap = [float(dp.PS[ind_free[1][n]]) for n in range(1, dp.ROUNDS + 1)]
with open(os.path.join(HERE, "strategy_c2.json"), "w") as f:
    json.dump({
        "about": "Candidate A: DP against an equal mix of the 3 opponent types under the independent-hit model, re-drawn each round; "
                 "p = 0.5, 0.7, 0.9 banned (no lock-in). Rule S/(A+6), joint.npz screening rows",
        "h": H, "N": N,
        "how_to_read": "table[rounds_left-1][i+N] = p for gaps in [i*h, (i+1)*h), i = -N..N-1; zero_gap[rounds_left-1] = p for a gap of exactly 0",
        "zero_gap": zero_gap, "table": table}, f)
import strategy as S  # noqa: E402


def from_function(choose):
    """Vectorised policy(n, gaps) -> p index from a scalar choose_p(gap, rounds_left)"""
    return lambda n, gaps: np.array([dp.COL[round(float(choose(g, n)), 2)] for g in gaps])


policies = {
    "robust table (nested mix, choose_p)": from_function(S.choose_p),
    "simple rule (choose_p_simple)": from_function(S.choose_p_simple),
    "independent mix table": dp.table_policy(*ind_mix[:2], H, N),
    "A: independent mix table, lock-free (choose_p_lockfree)": from_function(S.choose_p_lockfree),
    "B: lock-free simple rule (choose_p_simple_both)": from_function(S.choose_p_simple_both),
    "both-model mix table, lock-free (reference)": dp.table_policy(*both_free[:2], H, N),
    "both-model mix table, lock-in allowed (reference)": dp.table_policy(*both_all[:2], H, N),
}
for t in TYPES:
    policies[f"independent DP vs {t} only"] = dp.table_policy(*ind_types[t][:2], H, N)
for p in (0.80, 0.85, 0.90, 0.45):
    policies[f"fixed p = {p:.2f}"] = dp.fixed_policy(p)

# Lock-in check: the same policy with every 0.5 / 0.7 / 0.9 replaced by 0.55 / 0.75 / 0.95
SHIFT = {dp.COL[p]: dp.COL[round(p + 0.05, 2)] for p in LOCK}


def shifted(policy):
    """The policy with the opponent types' p's moved up by 0.05, so it can't copy the opponent"""
    return lambda n, gaps: np.array([SHIFT.get(j, j) for j in policy(n, gaps)])


# 4. Exact evaluation under both models and every type
rows = {}
for name, pol in policies.items():
    r = {m: {t: G[(m, t)].evaluate(pol) for t in TYPES} for m in dp.MODELS}
    row = {m: {"win": {str(t): r[m][t][0] for t in TYPES}, "tie": {str(t): r[m][t][1] for t in TYPES},
               "win_avg": float(np.mean([r[m][t][0] for t in TYPES])),
               "tie_avg": float(np.mean([r[m][t][1] for t in TYPES]))} for m in dp.MODELS}
    row["worse_model_avg"] = min(row[m]["win_avg"] for m in dp.MODELS)
    row["nested_avg_if_type_p_shifted"] = float(np.mean([G[("nested", t)].evaluate(shifted(pol))[0] for t in TYPES]))
    rows[name] = row
    print(f"{name:48s} nested {row['nested']['win_avg']:.4f}  indep {row['independent']['win_avg']:.4f}  "
          f"worse {row['worse_model_avg']:.4f}  shifted-nested {row['nested_avg_if_type_p_shifted']:.4f}")
out["rows"] = rows

# Check: the scalar choose_p_lockfree reads the same table as the DP policy, on random and edge gaps
rng_check = np.random.default_rng(2)
test_gaps = np.concatenate([rng_check.uniform(-3000, 3000, 2000), [0.0, 1e-9, -1e-9, 3000.0, -3000.0]])
direct = dp.table_policy(*ind_free[:2], H, N)
out["choose_p_lockfree_matches_table"] = bool(all(
    np.array_equal(direct(n, test_gaps.copy()), policies["A: independent mix table, lock-free (choose_p_lockfree)"](n, test_gaps)) for n in range(1, 11)))


# 5. Monte Carlo under the independent model: seed s, bot bomb k and opponent bomb k' drawn independently
PV = dp._d["points_virtual"]                 # [300, 400, 19]


def mc_independent(policy, p_o, rng):
    """P(win), its 95% half-width and P(tie) over MC_MATCHES matches; policy gets the real float gaps"""
    gap = np.zeros(MC_MATCHES)
    for n in range(dp.ROUNDS, 0, -1):
        j = policy(n, gap)
        s = rng.integers(0, PV.shape[0], MC_MATCHES)
        k = rng.integers(0, PV.shape[1], MC_MATCHES)
        k2 = rng.integers(0, PV.shape[1], MC_MATCHES)
        gap += PV[s, k, j] - PV[s, k2, dp.COL[p_o]]
    win, tie = (gap > 0).mean(), (gap == 0).mean()
    return {"win": win, "win_ci": Z * np.sqrt(win * (1 - win) / MC_MATCHES), "tie": tie,
            "exact": rows_now[str(p_o)], "inside_ci": bool(abs(win - rows_now[str(p_o)]) <= Z * np.sqrt(win * (1 - win) / MC_MATCHES))}


# The function-based policies are slow per gap, so the MC uses table / rule lookups that equal them
fast = {
    "robust table (nested mix, choose_p)": dp.table_policy(*dp.Grid(H, TYPES).optimise()[:2], H, N),
    "simple rule (choose_p_simple)": lambda n, g: np.array([dp.COL[round(float(S.choose_p_simple(x, n)), 2)] for x in g]),
    "independent mix table": policies["independent mix table"],
    "A: independent mix table, lock-free (choose_p_lockfree)": direct,
    "B: lock-free simple rule (choose_p_simple_both)": lambda n, g: np.array([dp.COL[round(float(S.choose_p_simple_both(x, n)), 2)] for x in g]),
    "fixed p = 0.85": policies["fixed p = 0.85"],
}
rng = np.random.default_rng(MC_SEED)
out["monte_carlo_independent"] = {"matches_per_type": MC_MATCHES, "seed": MC_SEED}
for name, pol in fast.items():
    rows_now = rows[name]["independent"]["win"]
    out["monte_carlo_independent"][name] = {str(t): mc_independent(pol, t, rng) for t in TYPES}
    print("MC", name, {t: (round(v["win"], 4), v["inside_ci"]) for t, v in out["monte_carlo_independent"][name].items()})
with open(os.path.join(HERE, "results", "policy_eval_c2.json"), "w") as f:
    json.dump(out, f, indent=1, default=float)

# 6. Plot: candidate A and the independent-model mix table, p* against gap
show = (10, 5, 3, 2, 1)
fig, axes = plt.subplots(len(show), 1, figsize=(9, 11), sharex=True)
keep = np.abs(g_both.centres) <= 700
for ax, n in zip(axes, show):
    ax.step(g_both.centres[keep], dp.PS[ind_free[0][n]][keep], where="mid", lw=1.2, label="A: independent mix, lock-free")
    ax.step(g_both.centres[keep], dp.PS[both_free[0][n]][keep], where="mid", lw=0.9, alpha=0.7, label="both-model mix, lock-free (reference)")
    ax.plot([0], [zero_gap[n - 1]], "o", color="C3", label="A at gap exactly 0")
    ax.axhline(0.85, color="grey", lw=0.6, ls="--")
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("p*")
    ax.set_title(f"rounds left = {n}", fontsize=10, loc="left")
axes[0].legend(loc="lower left", fontsize=8)
axes[-1].set_xlabel("gap = bot score - opponent score before the round (points)")
fig.suptitle("Cycle 2: strategies for both opponent models, rule S/(A+6); dashed = 0.85")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "policy_c2.png"), dpi=120)
