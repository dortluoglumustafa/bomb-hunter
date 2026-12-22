ROLE / TASK:   Scoring analyst, Stage 2 after Gate 2: find the overhead c in R4 (points = S/(A + c) on a hit, 0 on a miss) that puts the bot's best p at about 0.85.

DONE:
- stage2/rounds_fine.py: same screening rounds as rounds.py (seeds 0-299, same recipe, one gibbs_rb_strat_max_v2 sample per round), ellipses at p = 0.70, 0.71, ..., 0.95 (26 values). Saves area, hit and m to stage2/rounds_fine.npz (300 x 26). One run, Pool(6), 318 s.
- stage2/final_rule.py: the c scan, the summary for the chosen c, the plot. Writes stage2/final_rule.json and stage2/final_rule.png.
- stage2/rules.py: added C_FINAL = 6.0 and FINAL = {"R4 final S/(A + 6 m²)": ...}. The existing rules are unchanged (curves.py re-run gives a byte-identical curves.json).

RESULT:
**Chosen c = 6 m².** Smooth best p 0.849. Every c from 5.5 to 6.75 m² gives a smooth best p in 0.84-0.86.

Scan (E = mean over seeds of m_p · S/(A + c); smooth best p = top of a parabola fitted over the 0.01 points within ±0.05 of the argmax; band range = p's whose mean is within the best p's 95% band):

| c (m²) | Argmax (0.01 grid) | Smooth best p | Band range | E at best |
|---|---|---|---|---|
| 4.00 | 0.81 | 0.810 | 0.72-0.89 | 200.6 ± 4.8 |
| 5.00 | 0.84 | 0.833 | 0.75-0.90 | 174.3 ± 3.9 |
| 5.50 | 0.84 | 0.842 | 0.76-0.91 | 163.8 ± 3.5 |
| 5.75 | 0.85 | 0.846 | 0.77-0.91 | 159.0 ± 3.4 |
| **6.00** | **0.85** | **0.849** | **0.78-0.91** | **154.6 ± 3.2** |
| 6.25 | 0.85 | 0.853 | 0.78-0.91 | 150.4 ± 3.0 |
| 6.50 | 0.86 | 0.856 | 0.78-0.92 | 146.4 ± 3.0 |
| 6.75 | 0.86 | 0.860 | 0.79-0.92 | 142.7 ± 2.8 |
| 7.00 | 0.87 | 0.863 | 0.79-0.92 | 139.2 ± 2.8 |
| 8.00 | 0.88 | 0.873 | 0.81-0.93 | 126.8 ± 2.4 |
| 9.00 | 0.89 | 0.882 | 0.82-0.93 | 116.5 ± 2.1 |

(All 21 values of c are in final_rule.json. The best p rises smoothly with c. No argmax sits at a grid edge.)

For c = 6 m²:

| Quantity | Value |
|---|---|
| Expected points at the best p (0.85) | 154.6 ± 3.2 |
| Highest possible score in one round | S/6 = 280 (largest seen: 251) |
| Smooth best p, bootstrap 95% over seeds | 0.844-0.855 |
| Per-round best p, median (10th-90th percentile) | 0.85 (0.76-0.90); no round at the 0.95 edge |
| Realised at p = 0.85: mean / sd | 158.9 / 68.3 (sd / mean 0.43) |
| Realised at p = 0.85: p10 / p90 | 0 / 219 |
| Hit rate at p = 0.85 (mean m_p) | 0.873 (0.849) |

How flat the top is (E as a share of the best):

| p | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---|---|---|---|---|
| E | 149.8 | 153.2 | 154.6 | 152.9 | 145.3 |
| Share of best | 0.969 | 0.991 | 1.000 | 0.989 | 0.940 |

CONFIDENCE:
- The shared p's (0.70, 0.75, ..., 0.95) reproduce rounds.npz exactly: area, hit and m are identical for all 300 seeds. The script asserts this on every run.
- The Lead's coarse scan agrees: 0.833 at c = 5, 0.848 → 0.849 at c = 6, 0.875 at c = 8 (fine 0.873).
- I checked the scan twice, with a separate one-off script and with final_rule.py: same argmax and smooth best p at every c.
- final_rule.py asserts that rules.py's C_FINAL equals the c the scan picks, and computes the summary through the FINAL rule itself.
- I looked at the plot: the coarse and fine points lie on one curve.
- Not tested: confirmation seeds (by instruction); any sampler other than gibbs_rb_strat_max_v2.

PROBLEMS:
- **The top is flat.** p = 0.80-0.90 are within about 1% of the best, and the band range is 0.78-0.91. So "best p ≈ 0.85" is sharp for the mean curve (bootstrap 0.844-0.855), but the bot loses almost nothing at 0.80 or 0.90. That gives Stage 3 room to vary p with the score gap.
- **The realised hit rate at 0.85 (0.873) is above m_p (0.849).** This is the same small excess noted in s2-c2. If it is real, the realised optimum sits slightly lower than 0.85 (the realised mean is noisy and flat, 159-161 from 0.77 to 0.84; its peak is at 0.79, 161.3). I fitted c on the m_p estimator, as asked.
- **The scores get smaller.** At c = 6, a round pays at most 280 and about 155 on average (R4 with 1 m² gave 411). This only changes the scale, not the order of play. Check that it reads well in the game display.
- The 0.25 step in c moves the smooth best p by about 0.004, so c = 6 is about as close to 0.85 as that grid allows (0.849).

NEXT:
- For Stage 3: rule = S/(A + 6 m²) on a hit, 0 on a miss (rules.py FINAL, C_FINAL = 6.0). It applies to both players (bot.points).
- rounds.npz (0.05 grid) and rounds_fine.npz (0.01 grid from 0.70) together give per-round area, hit and m_p for any p strategy, without re-sampling.
- The decision space near the top is flat, so the Stage 3 strategy can trade expected points for variance at little cost.
