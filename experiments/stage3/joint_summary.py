"""Checks results/joint.npz against Stage 2 and writes the per-p summary table to results/summary.json.
Run after joint.py:  .venv/bin/python experiments/stage3/joint_summary.py"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE2 = os.path.join(os.path.dirname(HERE), "stage2")
OPPONENTS = (0.5, 0.7, 0.9)       # the agreed opponent types (fixed p_o)
Z = 1.96                          # 95% intervals (TEAM.md section 5)

# Load the joint table and the Stage 2 rounds it must reproduce
d = np.load(os.path.join(HERE, "results", "joint.npz"))
s2 = np.load(os.path.join(STAGE2, "rounds.npz"))
fr = json.load(open(os.path.join(STAGE2, "final_rule.json")))
PS = d["p"]
n_seeds, K, n_p = d["hit_virtual"].shape
pv = d["points_virtual"]          # [seed, bomb, p]
col = {round(float(p), 2): j for j, p in enumerate(PS)}


def ci_seed(x):
    """95% half-width of a mean over seeds, from one value per seed (the K bombs of a seed are not independent)"""
    return Z * x.std(ddof=1) / np.sqrt(len(x))


# Check 1: same ellipses and real hits as stage2/rounds.npz (all 19 p's, so 0.5, 0.7 and 0.9 too)
checks = {
    "seeds_match": bool(np.array_equal(d["seeds"], s2["seeds"])),
    "p_match": bool(np.array_equal(PS, s2["p"])),
    "area_identical_all_p": bool(np.array_equal(d["area"], s2["area"])),
    "area_identical_p_0.5_0.7_0.9": bool(all(np.array_equal(d["area"][:, col[q]], s2["area"][:, col[q]]) for q in OPPONENTS)),
    "hit_real_identical": bool(np.array_equal(d["hit_real"], s2["hit"])),
}

# Check 2: virtual hit rate per p against p and against the mean true probability m_p
# Each virtual bomb is a reference row, so a seed's virtual hit rate has expected value m_p exactly
# The noise of (virtual - m_p) is then only the binomial noise of K draws per seed
hv_seed = d["hit_virtual"].mean(axis=1)                  # [seed, p]
m = s2["m"]
checks["virtual_hit_rate"] = []
for j, p in enumerate(PS):
    diff = hv_seed[:, j] - m[:, j]
    binom_ci = Z * np.sqrt((m[:, j] * (1 - m[:, j]) / K).sum()) / n_seeds
    checks["virtual_hit_rate"].append({
        "p": float(p),
        "virtual": float(hv_seed[:, j].mean()), "virtual_ci": float(ci_seed(hv_seed[:, j])),
        "mean_m_p": float(m[:, j].mean()),
        "virtual_minus_m": float(diff.mean()), "binomial_ci": float(binom_ci),
        "within_noise_of_m": bool(abs(diff.mean()) <= binom_ci),
        "virtual_minus_p": float(hv_seed[:, j].mean() - p),
        "within_noise_of_p": bool(abs(hv_seed[:, j].mean() - p) <= ci_seed(hv_seed[:, j])),
    })

# Check 3: mean virtual points at p = 0.85 against Stage 2's expected value (m_p x points on a hit)
j85 = col[0.85]
on_hit = d["S"] / (d["area"] + d["c"])
expected_s2 = m[:, j85] * on_hit[:, j85]                 # Stage 2's per-seed expected points
virt_seed = pv[:, :, j85].mean(axis=1)
paired = virt_seed - expected_s2
checks["points_0.85"] = {
    "virtual_mean": float(virt_seed.mean()), "virtual_ci_over_seeds": float(ci_seed(virt_seed)),
    "stage2_recomputed": float(expected_s2.mean()),
    "stage2_final_rule_json": fr["best"]["expected_at_best"],
    "paired_diff": float(paired.mean()), "paired_ci": float(ci_seed(paired)),
    "within_noise": bool(abs(paired.mean()) <= ci_seed(paired)),
}

# Summary per p: the points distribution of one round, pooled over all (seed, virtual bomb) pairs
per_p = []
for j, p in enumerate(PS):
    x = pv[:, :, j].ravel()
    per_p.append({
        "p": float(p),
        "mean": float(x.mean()), "mean_ci": float(ci_seed(pv[:, :, j].mean(axis=1))),
        "sd": float(x.std()),
        "p_zero": float((x == 0).mean()),
        "p10": float(np.percentile(x, 10)), "median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
        "real_mean": float(d["points_real"][:, j].mean()), "real_ci": float(ci_seed(d["points_real"][:, j])),
        "real_hit_rate": float(d["hit_real"][:, j].mean()),
    })

# Bot against each opponent type: both dig in the same round against the same (virtual) bomb
# The opponent's ellipse is the bot's ellipse at p_o, so its points are column p_o of the same table
vs = {}
for q in OPPONENTS:
    opp = pv[:, :, col[q]].ravel()
    rows = []
    for j, p in enumerate(PS):
        bot = pv[:, :, j].ravel()
        # Correlation is undefined only if a column is constant, which can't happen here (hits and misses both occur)
        rows.append({
            "p": float(p),
            "corr": float(np.corrcoef(bot, opp)[0, 1]),
            "p_bot_more": float((bot > opp).mean()),
            "p_tie": float((bot == opp).mean()),
            "p_bot_less": float((bot < opp).mean()),
            "mean_gap": float((bot - opp).mean()),
            "sd_gap": float((bot - opp).std()),
        })
    vs[f"{q:.1f}"] = rows

# Opponent's own distribution, repeated from the per-p table for easy reading
opponents = {f"{q:.1f}": per_p[col[q]] for q in OPPONENTS}

out = {"rule": "S / (A + 6 m²) on a hit, 0 on a miss", "seeds": "0-299 (screening)", "K": int(K),
       "checks": checks, "per_p": per_p, "opponents": opponents, "bot_vs_opponent": vs}
with open(os.path.join(HERE, "results", "summary.json"), "w") as f:
    json.dump(out, f, indent=1)

# Print the checks and the tables
print(json.dumps({k: v for k, v in checks.items() if k != "virtual_hit_rate"}, indent=1))
print("p     virt   ±      m_p    v-m      binCI   ok_m  v-p     ok_p")
for c in checks["virtual_hit_rate"]:
    print(f"{c['p']:.2f}  {c['virtual']:.3f}  {c['virtual_ci']:.3f}  {c['mean_m_p']:.3f}  {c['virtual_minus_m']:+.4f}  {c['binomial_ci']:.4f}  "
          f"{c['within_noise_of_m']!s:5} {c['virtual_minus_p']:+.3f}  {c['within_noise_of_p']}")
print("p     mean   ±     sd     P0     p10    med    p90    real   ±")
for r in per_p:
    print(f"{r['p']:.2f}  {r['mean']:6.1f} {r['mean_ci']:4.1f}  {r['sd']:5.1f}  {r['p_zero']:.3f}  {r['p10']:5.1f}  {r['median']:5.1f}  {r['p90']:5.1f}  {r['real_mean']:5.1f} {r['real_ci']:4.1f}")
for q, rows in vs.items():
    print(f"vs opponent p_o = {q}:  p  corr  P(>)  P(=)  P(<)  gap")
    for r in rows:
        print(f"  {r['p']:.2f}  {r['corr']:.3f}  {r['p_bot_more']:.3f}  {r['p_tie']:.3f}  {r['p_bot_less']:.3f}  {r['mean_gap']:+6.1f}")
