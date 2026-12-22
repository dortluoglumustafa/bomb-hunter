"""Draws the Stage 1 report plot: calibration error and seconds per round for each sampler"""
import json
import os

import matplotlib
matplotlib.use("Agg")  # no window, just the file
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["baseline", "mh_tuned", "gibbs_da", "gibbs_rb", "gibbs_rb_wide", "gibbs_rb_strat",
         "gibbs_rb_strat_lean", "gibbs_rb_strat_max", "gibbs_rb_strat_xl"]


def round_errors(path):
    """Returns the per-round calibration error mean |m_p - p| over p = 0.5, 0.7, 0.9"""
    rounds = json.load(open(path))["rounds"]
    return np.array([np.mean([abs(r[f"m_{p}"] - p) for p in (0.5, 0.7, 0.9)]) for r in rounds])


# Mean error with its 95% interval, and the single-core timing, per sampler (screening seeds, reference v2)
err, ci, sec = [], [], []
for name in NAMES:
    e = round_errors(os.path.join(HERE, "results", f"{name}.json"))
    err.append(e.mean())
    ci.append(1.96 * e.std(ddof=1) / np.sqrt(len(e)))
    sec.append(np.mean(json.load(open(os.path.join(HERE, "results", f"{name}.json")))["timing_seconds"]))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
y = np.arange(len(NAMES))

# Left: calibration error on a log scale, since the baseline is 20x the best
ax1.barh(y, err, xerr=ci, color="#4a7bb7")
ax1.set_xscale("log")
# Few plain tick labels, so the log axis stays readable
ticks = [0.002, 0.005, 0.01, 0.02, 0.04]
ax1.set_xticks(ticks, [str(t) for t in ticks])
ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax1.set_yticks(y, NAMES)
ax1.set_xlabel("calibration error, mean |m_p - p| (log scale, lower is better)")
ax1.set_title("Screening seeds 0-299, reference v2")

# Right: seconds per round against the 1.0 s limit
ax2.barh(y, sec, color="#999999")
ax2.axvline(1.0, color="#c0392b", linestyle="--", label="1.0 s limit")
ax2.set_xlabel("seconds per round (one core)")
ax2.legend(loc="lower right")

fig.tight_layout()
fig.savefig(os.path.join(HERE, "report.png"), dpi=120)
print("saved", os.path.join(HERE, "report.png"))
