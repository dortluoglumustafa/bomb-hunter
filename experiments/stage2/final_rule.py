"""Finds the overhead c in R4 = S/(A + c) that puts the bot's best p near 0.85, from the saved rounds (no sampling).
Writes final_rule.json and final_rule.png. Run:  .venv/bin/python experiments/stage2/final_rule.py"""

import json
import os

import matplotlib
matplotlib.use("Agg")   # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rules import C_FINAL, FINAL, S, r4_overhead  # noqa: E402  (rules.py, same folder)

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 0.85
CS = np.round(np.arange(4.0, 9.0001, 0.25), 2)    # 4, 4.25, ..., 9

# Coarse grid (0.05 steps) from rounds.py, fine grid (0.01 steps from 0.70) from rounds_fine.py
coarse = np.load(os.path.join(HERE, "rounds.npz"))
fine = np.load(os.path.join(HERE, "rounds_fine.npz"))
N = fine["area"].shape[0]                         # 300 rounds

# Check: the p's both grids share (0.70, 0.75, ..., 0.95) must be the very same ellipses
shared = [(i, int(np.argmin(abs(fine["p"] - p)))) for i, p in enumerate(coarse["p"]) if p >= 0.70 - 1e-9]
for key in ("area", "hit", "m"):
    for i, j in shared:
        assert np.array_equal(coarse[key][:, i], fine[key][:, j]), f"{key} differs at p = {coarse['p'][i]}"
assert np.array_equal(coarse["seeds"], fine["seeds"])

# One combined grid: coarse 0.05-0.65, then fine 0.70-0.95 (used for the band range and per-round best p)
keep = coarse["p"] < 0.70 - 1e-9
P = np.concatenate([coarse["p"][keep], fine["p"]])
AREA = np.concatenate([coarse["area"][:, keep], fine["area"]], axis=1)
HIT = np.concatenate([coarse["hit"][:, keep], fine["hit"]], axis=1)
M = np.concatenate([coarse["m"][:, keep], fine["m"]], axis=1)
FINE = P >= 0.70 - 1e-9                           # the 0.01 part of the grid


def band(x):
    """95% margin of a mean over the rounds (axis 0): 1.96 * sd / sqrt(n)"""
    return 1.96 * x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])


def smooth_best(mean):
    """Argmax on the fine grid, and the top of a parabola fitted through the fine points within 0.05 of it"""
    pf, ef = P[FINE], mean[FINE]
    j = int(np.argmax(ef))
    near = abs(pf - pf[j]) <= 0.05 + 1e-9
    a, b, _ = np.polyfit(pf[near], ef[near], 2)
    # A parabola that opens downwards has its top at -b / 2a
    return float(pf[j]), float(-b / (2 * a)), bool(j == 0 or j == len(pf) - 1)


# Example output for one c:
# {"c": 6.0, "argmax_p": 0.85, "smooth_best_p": 0.848, "edge": false, "band_range": [0.77, 0.92], "expected_at_best": 162.3}
def scan(c):
    """Expected curve of S/(A + c) on the combined grid, with its best p summaries"""
    on_hit, _ = r4_overhead(AREA, c)
    expected = M * on_hit                     # nothing on a miss
    mean, ci = expected.mean(axis=0), band(expected)
    arg_p, smooth_p, edge = smooth_best(mean)
    j = int(np.argmax(mean))
    in_band = P[mean >= mean[j] - ci[j]]
    return {"c": float(c), "argmax_p": arg_p, "smooth_best_p": smooth_p, "edge": edge,
            "band_range": [float(in_band.min()), float(in_band.max())],
            "expected_at_best": float(mean[j]), "expected_at_best_ci": float(ci[j])}, expected


if __name__ == "__main__":
    # Scan every c and pick the one whose smooth best p is closest to the target
    table = [scan(c)[0] for c in CS]
    smooth = np.array([row["smooth_best_p"] for row in table])
    chosen = float(CS[int(np.argmin(abs(smooth - TARGET)))])
    in_target = CS[(smooth >= 0.84) & (smooth <= 0.86)]
    # rules.py holds the constant by hand, so make sure it is the one the scan picked
    assert C_FINAL == chosen, f"rules.py C_FINAL = {C_FINAL}, scan picked {chosen}"

    # Full summary for the chosen rule, through the rule as written in rules.py
    rule = next(iter(FINAL.values()))
    on_hit, _ = rule(AREA)
    expected = M * on_hit
    realised = np.where(HIT, on_hit, 0.0)
    mean, ci = expected.mean(axis=0), band(expected)
    best = scan(chosen)[0]
    j = int(np.argmax(mean))

    # Each round's own best p on the combined grid
    per_round = P[np.argmax(expected, axis=1)]

    # How much the smooth best p moves if the 300 rounds were drawn again (bootstrap over seeds)
    rng = np.random.default_rng(0)
    boot = [smooth_best(expected[rng.integers(0, N, N)].mean(axis=0))[1] for _ in range(2000)]

    # Flatness of the top: E at a few p's as a share of the best
    flat = {f"{p:.2f}": float(mean[int(np.argmin(abs(P - p)))] / mean[j]) for p in (0.75, 0.80, 0.85, 0.90, 0.95)}

    pts = realised[:, j]
    result = {
        "rule": "R4 final: points = S / (A + c) on a hit, 0 on a miss", "c": chosen, "S": float(S),
        "rounds": N, "seeds": "0-299 (screening)", "target_best_p": TARGET,
        "check_shared_p_identical": True,
        "scan": table, "c_range_smooth_best_in_0.84_0.86": [float(in_target.min()), float(in_target.max())] if len(in_target) else None,
        "best": best,
        "smooth_best_p_bootstrap_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "per_round_best_p": {"median": float(np.median(per_round)), "p10": float(np.percentile(per_round, 10)),
                             "p90": float(np.percentile(per_round, 90)),
                             "share_at_0.95_edge": float(np.mean(per_round >= 0.95 - 1e-9))},
        "realised_at_best": {"p": float(P[j]), "mean": float(pts.mean()), "sd": float(pts.std(ddof=1)),
                             "p10": float(np.percentile(pts, 10)), "p90": float(np.percentile(pts, 90)),
                             "hit_rate": float(HIT[:, j].mean()), "max": float(pts.max())},
        "flatness_vs_best": flat,
        "curve": {"p": P.tolist(), "expected": mean.tolist(), "expected_ci": ci.tolist(),
                  "realised": realised.mean(axis=0).tolist()},
    }
    with open(os.path.join(HERE, "final_rule.json"), "w") as f:
        json.dump(result, f, indent=1)

    # Plot: left the chosen curve with its band and the two grids, right the smooth best p against c
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5))
    ax.plot(P, mean, color="C0", label=f"expected, S/(A + {chosen:g} m²)")
    ax.fill_between(P, mean - ci, mean + ci, color="C0", alpha=0.2, label="95% band")
    # All 19 coarse points straight from rounds.npz (at 0.70-0.95 they sit on the fine ones)
    coarse_mean = (coarse["m"] * rule(coarse["area"])[0]).mean(axis=0)
    ax.plot(coarse["p"], coarse_mean, "s", color="C1", ms=6, mfc="none", label="coarse grid points (rounds.npz)")
    ax.plot(P[FINE], mean[FINE], "o", color="C2", ms=3, label="fine grid points (rounds_fine.npz)")
    ax.axvline(best["smooth_best_p"], color="k", ls=":", lw=1, label=f"smooth best p {best['smooth_best_p']:.3f}")
    ax.axvspan(*best["band_range"], color="grey", alpha=0.1, label=f"band range {best['band_range'][0]:.2f}-{best['band_range'][1]:.2f}")
    ax.set_xlabel("bot's goal probability p")
    ax.set_ylabel("expected points per round")
    ax.set_title(f"R4 final, c = {chosen:g} m², {N} screening rounds", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower center")

    bx.plot(CS, smooth, "o-", ms=4, label="smooth best p")
    bx.plot(CS, [row["argmax_p"] for row in table], "x", color="C3", label="argmax on the 0.01 grid")
    bx.axhspan(0.84, 0.86, color="grey", alpha=0.15, label="0.84-0.86")
    bx.axvline(chosen, color="k", ls=":", lw=1)
    bx.set_xlabel("overhead c (m²)")
    bx.set_ylabel("best p")
    bx.set_title("Best p against c", fontsize=10)
    bx.grid(alpha=0.3)
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "final_rule.png"), dpi=130)

    # Short summary on screen
    for row in table:
        print(f"c {row['c']:5.2f}  argmax {row['argmax_p']:.2f}  smooth {row['smooth_best_p']:.3f}  "
              f"band {row['band_range']}  E {row['expected_at_best']:.1f} ± {row['expected_at_best_ci']:.1f}"
              f"{'  EDGE' if row['edge'] else ''}")
    print("chosen c", chosen, "| c with smooth best in 0.84-0.86:", result["c_range_smooth_best_in_0.84_0.86"])
    print("bootstrap 95% of smooth best p:", result["smooth_best_p_bootstrap_95"])
    print("per-round best p:", result["per_round_best_p"])
    print("realised at best:", result["realised_at_best"])
    print("flatness:", flat)
