"""Expected points against p for every scoring rule, from the saved rounds (no sampling here).
Writes curves.json, curves.png and sensitivity.png. Run:  .venv/bin/python experiments/stage2/curves.py"""

import json
import os

import matplotlib
matplotlib.use("Agg")   # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rules import RULES, VARIANTS  # noqa: E402  (rules.py, same folder)

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, "rounds.npz"))
P, AREA, HIT, M = data["p"], data["area"], data["hit"], data["m"]
N = AREA.shape[0]                 # 300 rounds
I90 = int(np.argmin(abs(P - 0.9)))


def band(x):
    """95% margin of a mean over the rounds (axis 0): 1.96 * sd / sqrt(n)"""
    return 1.96 * x.std(axis=0, ddof=1) / np.sqrt(N)


def predicted(rule):
    """The Gaussian prediction from rules.md: A(p) = k * (-ln(1-p)), k from each round's 90% area"""
    # Same method as rules.md: each round's k from its own 90% area
    # Then the bot's p is taken as the true hit chance
    k = AREA[:, I90] / -np.log(0.1)
    A = k[:, None] * -np.log(1 - P)[None, :]
    on_hit, on_miss = rule(A)
    return (P * on_hit + (1 - P) * on_miss).mean(axis=0)


# Example output (numbers shortened):
# {"p": [0.05, ...], "expected": [1101, ...], "expected_ci": [60, ...], "realised": [...],
#  "best_p": 0.05, "best_p_range": [0.05, 0.15], "per_round_best_p": {"median": 0.05, ...}, ...}
def analyse(rule):
    """Expected and realised curves of one rule, plus the best-p summary"""
    on_hit, on_miss = rule(AREA)

    # Main estimate: true chance m_p of a hit times the hit points, plus the miss part
    expected = M * on_hit + (1 - M) * on_miss
    # Check: what the bot actually scored with the real bomb
    realised = np.where(HIT, on_hit, on_miss)
    mean, ci = expected.mean(axis=0), band(expected)

    # Best p of the mean curve
    # Range 1 (as asked): every p whose mean is inside the best p's band
    # Range 2 (paired, TEAM.md section 5): every p not worse than the best beyond the margin, seed by seed
    j = int(np.argmax(mean))
    in_band = P[mean >= mean[j] - ci[j]]
    diff = expected - expected[:, [j]]
    in_paired = P[diff.mean(axis=0) + band(diff) >= 0]

    # Each round's own best p (from its expected points)
    per_round = P[np.argmax(expected, axis=1)]

    # Spread of what the bot really scores in one round at the best p
    pts = realised[:, j]
    pred = predicted(rule)
    return {
        "p": P.tolist(),
        "expected": mean.tolist(), "expected_ci": ci.tolist(),
        "realised": realised.mean(axis=0).tolist(), "realised_ci": band(realised).tolist(),
        "hit_rate": HIT.mean(axis=0).tolist(), "mean_m": M.mean(axis=0).tolist(),
        "best_p": float(P[j]),
        "best_p_range_band": [float(in_band.min()), float(in_band.max())],
        "best_p_range_paired": [float(in_paired.min()), float(in_paired.max())],
        "per_round_best_p": {"median": float(np.median(per_round)),
                             "p10": float(np.percentile(per_round, 10)),
                             "p90": float(np.percentile(per_round, 90))},
        "expected_at_best": float(mean[j]), "expected_at_best_ci": float(ci[j]),
        "realised_at_best": {"mean": float(pts.mean()), "sd": float(pts.std(ddof=1)),
                             "p10": float(np.percentile(pts, 10)), "p90": float(np.percentile(pts, 90))},
        "predicted": pred.tolist(),
        "predicted_best_p": float(P[np.argmax(pred)]),
    }


def draw_curve(ax, res, label, color, dots=True):
    """One expected curve with its 95% band, and the realised averages as dots"""
    mean, ci = np.array(res["expected"]), np.array(res["expected_ci"])
    ax.plot(P, mean, color=color, label=f"{label}: expected (m_p)")
    ax.fill_between(P, mean - ci, mean + ci, color=color, alpha=0.2)
    if dots:
        ax.plot(P, res["realised"], "o", color=color, ms=4, alpha=0.7, label="realised (actual hits)")
    ax.axvline(res["best_p"], color=color, ls=":", lw=1)


if __name__ == "__main__":
    results = {name: analyse(rule) for name, rule in RULES.items()}
    sensitivity = {name: analyse(rule) for name, rule in VARIANTS.items()}

    # Main plot: one panel per rule, since their units differ
    fig, axes = plt.subplots(5, 1, figsize=(8, 15), sharex=True)
    for ax, (name, res) in zip(axes, results.items()):
        draw_curve(ax, res, name, "C0")
        ax.set_title(f"{name}   (best p {res['best_p']:.2f}, dotted)", fontsize=10)
        ax.set_ylabel("points per round")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    # R5 drops to about -20000 at small p, which would flatten the rest
    r5 = results["R5 ±S/A"]
    axes[4].set_ylim(-500, 1.15 * max(r5["realised"] + [r5["expected_at_best"]]))
    axes[4].text(0.02, 0.05, f"y axis cut at -500 (expected at p=0.05: {r5['expected'][0]:.0f})",
                 transform=axes[4].transAxes, fontsize=8)
    axes[-1].set_xlabel("bot's goal probability p")
    axes[-1].set_xticks(np.arange(0.05, 1.0, 0.1))
    fig.suptitle(f"Bot's expected points per round, {N} screening rounds, 95% bands", y=0.995)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "curves.png"), dpi=130)

    # Sensitivity plot: R3 caps and R4 overheads, expected curves only
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for ax, prefix in zip(axes, ["R3", "R4"]):
        for c, (name, res) in enumerate((n, r) for n, r in sensitivity.items() if n.startswith(prefix)):
            draw_curve(ax, res, f"{name} (best p {res['best_p']:.2f})", f"C{c}", dots=False)
        ax.set_ylabel("points per round")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title("R3 min(S/A, cap)", fontsize=10)
    axes[1].set_title("R4 S/(A + A0)", fontsize=10)
    axes[-1].set_xlabel("bot's goal probability p")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "sensitivity.png"), dpi=130)

    # Save the numbers
    with open(os.path.join(HERE, "curves.json"), "w") as f:
        json.dump({"rounds": N, "seeds": "0-299 (screening)",
                   "sampler": "stage1/samplers/gibbs_rb_strat_max_v2.py",
                   "estimator": "expected = m_p * hit points + (1 - m_p) * miss points; band 1.96 sd / sqrt(n)",
                   "rules": results, "sensitivity": sensitivity}, f, indent=1)

    # Short summary table on screen
    for name, res in {**results, **sensitivity}.items():
        rb, pr = res["realised_at_best"], res["per_round_best_p"]
        gap = np.max(np.abs(np.array(res["predicted"]) - res["expected"]) / np.abs(res["expected_at_best"]))
        print(f"{name:20s} best p {res['best_p']:.2f} band {res['best_p_range_band']} "
              f"paired {res['best_p_range_paired']} | per-round {pr['median']:.2f} "
              f"({pr['p10']:.2f}-{pr['p90']:.2f}) | E {res['expected_at_best']:.1f} ± {res['expected_at_best_ci']:.1f} "
              f"| realised {rb['mean']:.1f} sd {rb['sd']:.1f} p10 {rb['p10']:.1f} p90 {rb['p90']:.1f} "
              f"| pred best {res['predicted_best_p']:.2f} max|pred-meas|/E_best {gap:.2f}")
