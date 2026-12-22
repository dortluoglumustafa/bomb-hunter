"""Stage 3 step 3 (Reporter): one evaluation of the Strategist's policies on the confirmation seeds 10000-10999.
Run after `joint.py confirm-run ... / confirm-merge`:  .venv/bin/python experiments/stage3/confirm_eval.py

Three models of how the opponent's hit relates to the bot's, all from results/joint_confirm.npz:
  nested       the same virtual bomb for both players (as dp.py "nested")
  independent  the opponent's hit comes from an independent virtual bomb of the same seed (as dp.py "independent")
  real         both players hit or miss with the seed's real bomb, the 1000 real rows equally weighted
Exact P(win) / P(tie) by dp.py's backward recursion (Grid.evaluate), a bootstrap over seeds for the paired
differences, a grid step check, and 100 disjoint real 10-round matches. Writes results/confirm_eval.json.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dp  # noqa: E402
import strategy as S  # noqa: E402

TYPES = dp.OPPONENTS              # opponent types p_o
MODELS = ("nested", "independent", "real")
H = 1.0                           # gap grid step (the 0.5 check is below)
N_BOOT = 400                      # bootstrap reps over seeds
BOOT_SEED = 3401
Z = 1.96

# Policies under test: name -> scalar choose(gap, rounds_left)
POLICIES = {
    "A: choose_p_lockfree": S.choose_p_lockfree,
    "B: choose_p_simple_both": S.choose_p_simple_both,
    "fixed 0.85": lambda gap, n: 0.85,
    "fixed 0.45": lambda gap, n: 0.45,
    "ref: choose_p (robust nested table)": S.choose_p,
    "ref: choose_p_simple": S.choose_p_simple,
}
# Their names in the Strategist's results/policy_eval_c2.json (screening values)
SCREEN_NAMES = {
    "A: choose_p_lockfree": "A: independent mix table, lock-free (choose_p_lockfree)",
    "B: choose_p_simple_both": "B: lock-free simple rule (choose_p_simple_both)",
    "fixed 0.85": "fixed p = 0.85",
    "fixed 0.45": "fixed p = 0.45",
    "ref: choose_p (robust nested table)": "robust table (nested mix, choose_p)",
    "ref: choose_p_simple": "simple rule (choose_p_simple)",
}


def load_table(path):
    """Per-seed numbers the models need: hit rates, joint hit rates with each opponent type, hit points, real hits"""
    d = np.load(path)
    hv = d["hit_virtual"]                                      # [seeds, K, 19]
    cols = [dp.COL[t] for t in TYPES]
    return {
        "seeds": d["seeds"],
        "hit_rate": hv.mean(axis=1),                           # [seeds, 19]
        # Share of virtual bombs inside both the bot's p-ellipse and the opponent's p_o-ellipse, [seeds, 19, 3]
        "both_rate": np.stack([(hv & hv[:, :, [o]]).mean(axis=1) for o in cols], axis=2),
        "hit_points": d["S"] / (d["area"] + d["c"]),           # [seeds, 19]
        "hit_real": d["hit_real"].astype(float),               # [seeds, 19]
        "points_real": d["points_real"],
        "area": d["area"], "m": d["m"] if "m" in d.files else None,
        "hit_virtual_mean_points": d["points_virtual"].mean(axis=1),
    }


# The table and the seed weights the patched atoms read (set before building a Grid)
CURRENT = {"table": None, "w": None}


def seed_atoms(p_o, j, model):
    """Replaces dp.atoms: per seed, d takes 4 values (both miss 0, bot only +vb, opponent only -vo, both vb - vo)

    The ellipses are fixed per seed, so this is exact for the nested model too (it equals dp's row-by-row version),
    and the seed weights w make the bootstrap a simple reweighting.
    """
    T, w = CURRENT["table"], CURRENT["w"]
    o, t = dp.COL[p_o], TYPES.index(p_o)
    vb, vo = T["hit_points"][:, j], T["hit_points"][:, o]
    if model == "nested":
        qb, qo, q11 = T["hit_rate"][:, j], T["hit_rate"][:, o], T["both_rate"][:, j, t]
    elif model == "independent":
        qb, qo = T["hit_rate"][:, j], T["hit_rate"][:, o]
        q11 = qb * qo
    else:  # real: one real bomb per seed, so the rates are 0 or 1
        qb, qo = T["hit_real"][:, j], T["hit_real"][:, o]
        q11 = qb * qo
    d = np.concatenate([np.zeros_like(vb), vb, -vo, vb - vo])
    p = np.concatenate([1 - qb - qo + q11, qb - q11, qo - q11, q11])
    return d, p * np.tile(w, 4)


dp.atoms = seed_atoms             # Grid.__init__ looks atoms up in dp at call time


def cached(choose, h):
    """policy(n, gaps) for dp.Grid.evaluate, with choose() called once per grid cell and rounds_left"""
    centres = (np.arange(-int(np.ceil(dp.ROUNDS * dp.MAX_ROUND / h)) - 2, int(np.ceil(dp.ROUNDS * dp.MAX_ROUND / h)) + 2) + 0.5) * h
    table = {n: np.array([dp.COL[round(float(choose(g, n)), 2)] for g in centres]) for n in range(1, dp.ROUNDS + 1)}
    zero = {n: dp.COL[round(float(choose(0.0, n)), 2)] for n in range(1, dp.ROUNDS + 1)}

    def policy(n, gaps):
        # Grid.evaluate asks for either all cell centres or the single gap 0.0 (the Z state)
        if len(gaps) == 1 and gaps[0] == 0.0:
            return np.array([zero[n]])
        assert len(gaps) == len(centres)
        return table[n]
    return policy


def evaluate_all(table, w, h, policies):
    """{model: {type: {policy: (win, tie)}}} for one table and seed weights"""
    CURRENT["table"], CURRENT["w"] = table, w
    out = {}
    for m in MODELS:
        out[m] = {}
        for t in TYPES:
            g = dp.Grid(h, (t,), m)
            out[m][t] = {name: g.evaluate(pol) for name, pol in policies.items()}
    return out


# Loaded in every process (Pool workers import this file again)
CONF = load_table(os.path.join(HERE, "results", "joint_confirm.npz"))
POL_H1 = {name: cached(f, 1.0) for name, f in POLICIES.items()}


def boot_rep(rep):
    """One bootstrap rep: resample the 1000 seeds with replacement and re-evaluate every policy"""
    rng = np.random.default_rng([BOOT_SEED, rep])
    n = len(CONF["seeds"])
    w = np.bincount(rng.integers(0, n, n), minlength=n) / n
    return evaluate_all(CONF, w, H, POL_H1)


def summarise(res):
    """Adds per-model averages over the 3 types: {model: {policy: {...}}}"""
    out = {}
    for m in MODELS:
        out[m] = {}
        for name in POLICIES:
            win = {str(t): res[m][t][name][0] for t in TYPES}
            tie = {str(t): res[m][t][name][1] for t in TYPES}
            out[m][name] = {"win": win, "tie": tie, "win_avg": float(np.mean(list(win.values()))),
                            "tie_avg": float(np.mean(list(tie.values())))}
    return out


def real_matches(choose, p_o):
    """100 disjoint real 10-round matches (seeds 10000-10009, 10010-10019, ...): (wins, ties)"""
    pr, o = CONF["points_real"], dp.COL[p_o]
    seed_index = {int(s): i for i, s in enumerate(CONF["seeds"])}
    wins = ties = 0
    for match in range(100):
        gap = 0.0
        # Round i of the match uses seed 10000 + 10 * match + i; rounds_left runs 10 -> 1 as in game.py
        for i in range(dp.ROUNDS):
            row = seed_index[10_000 + 10 * match + i]
            j = dp.COL[round(float(choose(gap, dp.ROUNDS - i)), 2)]
            gap += pr[row, j] - pr[row, o]
        wins += gap > 0
        ties += gap == 0
    return int(wins), int(ties)


if __name__ == "__main__":
    out = {"note": "Confirmation seeds 10000-10999, exact backward recursion (dp.py), gap step 1. One evaluation per policy."}
    T, n_seeds = CONF, len(CONF["seeds"])
    w_eq = np.full(n_seeds, 1 / n_seeds)

    # 1. Step-1 checks on the confirmation table
    PS, K = dp.PS, 400
    hv_seed, m = T["hit_rate"], T["m"]
    chk = []
    for j, p in enumerate(PS):
        diff = hv_seed[:, j] - m[:, j]
        binom = Z * np.sqrt((m[:, j] * (1 - m[:, j]) / K).sum()) / n_seeds
        band = Z * hv_seed[:, j].std(ddof=1) / np.sqrt(n_seeds)
        real = T["hit_real"][:, j].mean()
        chk.append({"p": float(p), "virtual": float(hv_seed[:, j].mean()), "mean_m_p": float(m[:, j].mean()),
                    "virtual_minus_m": float(diff.mean()), "binomial_ci": float(binom), "ok_m": bool(abs(diff.mean()) <= binom),
                    "virtual_minus_p": float(hv_seed[:, j].mean() - p), "band": float(band), "ok_p": bool(abs(hv_seed[:, j].mean() - p) <= band),
                    "real_hit": float(real), "real_ci": float(Z * np.sqrt(real * (1 - real) / n_seeds))})
    j85 = dp.COL[0.85]
    virt = T["hit_virtual_mean_points"][:, j85]
    expected = m[:, j85] * T["hit_points"][:, j85]
    paired = virt - expected
    out["checks"] = {
        "virtual_hit_rate": chk,
        "area_strictly_rising_in_p": bool((np.diff(T["area"], axis=1) > 0).all()),
        "points_0.85": {"virtual_mean": float(virt.mean()), "virtual_ci": float(Z * virt.std(ddof=1) / np.sqrt(n_seeds)),
                        "m_p_expected": float(expected.mean()), "paired_diff": float(paired.mean()),
                        "paired_ci": float(Z * paired.std(ddof=1) / np.sqrt(n_seeds)),
                        "screening_value": 154.58283938421883,
                        "real_mean": float(T["points_real"][:, j85].mean()),
                        "real_ci": float(Z * T["points_real"][:, j85].std(ddof=1) / np.sqrt(n_seeds))},
    }
    print(json.dumps({k: v for k, v in out["checks"].items() if k != "virtual_hit_rate"}, indent=1))
    for c in chk:
        print(f"{c['p']:.2f} virt {c['virtual']:.4f} m {c['mean_m_p']:.4f} v-m {c['virtual_minus_m']:+.4f} ±{c['binomial_ci']:.4f} {c['ok_m']}  "
              f"v-p {c['virtual_minus_p']:+.4f} ±{c['band']:.4f} {c['ok_p']}  real {c['real_hit']:.3f} ±{c['real_ci']:.3f}")

    # 2. The patched atoms must reproduce the Strategist's screening numbers (nested and independent)
    SCR = load_table(os.path.join(HERE, "results", "joint.npz"))
    scr = summarise(evaluate_all(SCR, np.full(len(SCR["seeds"]), 1 / len(SCR["seeds"])), H,
                                 {name: cached(f, H) for name, f in POLICIES.items()}))
    c2 = json.load(open(os.path.join(HERE, "results", "policy_eval_c2.json")))["rows"]
    repro = max(abs(scr[m][name]["win"][str(t)] - c2[SCREEN_NAMES[name]][m]["win"][str(t)])
                for m in ("nested", "independent") for name in POLICIES for t in TYPES)
    out["screening"] = scr
    out["screening_reproduction_max_abs_diff"] = repro
    print("screening reproduction, max |diff| in P(win):", repro)

    # 3. Confirmation, exact, step 1 and step 0.5
    conf = summarise(evaluate_all(T, w_eq, 1.0, POL_H1))
    half = summarise(evaluate_all(T, w_eq, 0.5, {name: cached(f, 0.5) for name, f in POLICIES.items()}))
    grid_diff = max(abs(conf[m][name][k][str(t)] - half[m][name][k][str(t)])
                    for m in MODELS for name in POLICIES for k in ("win", "tie") for t in TYPES)
    out["confirm"] = conf
    out["confirm_step_0.5"] = half
    out["grid_step_max_abs_diff"] = grid_diff
    print("grid step 1 vs 0.5, max |diff|:", grid_diff)

    # 4. Bootstrap over seeds for the paired differences A - fixed 0.85 and B - fixed 0.85
    with Pool(6) as pool:
        reps = pool.map(boot_rep, range(N_BOOT))
    boot = {}
    for cand in ("A: choose_p_lockfree", "B: choose_p_simple_both"):
        boot[cand] = {}
        for m in MODELS:
            per = {str(t): np.array([r[m][t][cand][0] - r[m][t]["fixed 0.85"][0] for r in reps]) for t in TYPES}
            per["avg"] = np.mean([per[str(t)] for t in TYPES], axis=0)
            point = {str(t): conf[m][cand]["win"][str(t)] - conf[m]["fixed 0.85"]["win"][str(t)] for t in TYPES}
            point["avg"] = conf[m][cand]["win_avg"] - conf[m]["fixed 0.85"]["win_avg"]
            boot[cand][m] = {k: {"diff": float(point[k]), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
                                 "se": float(v.std(ddof=1))} for k, v in per.items()}
        # Worse-model average of (a) and (b), paired the same way
        worse = np.array([min(np.mean([r[m][t][cand][0] for t in TYPES]) for m in ("nested", "independent"))
                          - min(np.mean([r[m][t]["fixed 0.85"][0] for t in TYPES]) for m in ("nested", "independent")) for r in reps])
        point = (min(conf[m][cand]["win_avg"] for m in ("nested", "independent"))
                 - min(conf[m]["fixed 0.85"]["win_avg"] for m in ("nested", "independent")))
        boot[cand]["worse_model_avg"] = {"diff": float(point), "lo": float(np.percentile(worse, 2.5)), "hi": float(np.percentile(worse, 97.5))}
    out["bootstrap"] = {"reps": N_BOOT, "seed": BOOT_SEED, "paired_vs_fixed_0.85": boot}
    print(json.dumps(boot, indent=1))

    # 5. 100 disjoint real matches per policy and type (model c)
    out["real_matches"] = {name: {str(t): real_matches(f, t) for t in TYPES} for name, f in POLICIES.items()}
    print(json.dumps(out["real_matches"]))

    with open(os.path.join(HERE, "results", "confirm_eval.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("saved results/confirm_eval.json")
