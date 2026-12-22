ROLE / TASK:   Scoring analyst, Stage 2 step 2: expected points against p for the 5 approved rules (R1-R5) and the sensitivity variants (R3 cap 500/1000/2000; R4 A0 0.5/1/2 m²). No winner is picked.

DONE:
- stage2/rounds.py: sampler once per screening seed 0-299 (bench.py recipe), 19 ellipses p = 0.05-0.95. Saves area, hit and m_p to stage2/rounds.npz (300 x 19). Run time 237 s on Pool(6).
- stage2/rules.py: the rules and the variants (rule(A) -> points on a hit, points on a miss).
- stage2/curves.py: estimator, best-p summaries, plots. Writes stage2/curves.json, stage2/curves.png (5 panels, own y axes, R5 cut at −500) and stage2/sensitivity.png.

RESULT:
- Expected = mean over seeds of m_p·(hit points) + (1 − m_p)·(miss points), with band 1.96·sd/√300.
- "Band range" = every p whose mean is inside the best p's band.
- "Paired range" = every p not worse than the best beyond the margin, compared seed by seed (TEAM.md section 5).
- The points spread is that of the realised points at the best p.

| Rule | Best p | Band range | Paired range | Per-round best p, median (10-90%) | Expected at best | Realised sd | Realised p10 / p90 |
|---|---|---|---|---|---|---|---|
| R1 S/A | 0.05 (grid edge) | 0.05-0.15 | 0.05 | 0.05 (0.05-0.05) | 1133 ± 67 | 4795 | 0 / 0 |
| R2 log2(S/A) | 0.95 (grid edge) | 0.90-0.95 | 0.95 | 0.95 (0.95-0.95) | 8.0 ± 0.1 | 2.1 | 7.0 / 9.3 |
| R3 min(S/A, 1000) | 0.70 | 0.65-0.80 | 0.70-0.75 | 0.65 (0.40-0.85) | 549 ± 19 | 399 | 0 / 1000 |
| R4 S/(A + 1 m²) | 0.65 | 0.55-0.75 | 0.65 | 0.60 (0.50-0.70) | 411 ± 14 | 335 | 0 / 844 |
| R5 ±S/A | 0.80 | 0.75-0.85 | 0.80 | 0.80 (0.80-0.80) | 437 ± 26 | 663 | −515 / 1159 |
| R3 cap 500 | 0.85 | 0.80-0.90 | 0.85 | 0.85 (0.65-0.95) | 368 ± 10 | 173 | 0 / 500 |
| R3 cap 2000 | 0.55 | 0.45-0.65 | 0.55 | 0.40 (0.25-0.65) | 739 ± 33 | 761 | 0 / 2000 |
| R4 A0 0.5 m² | 0.55 | 0.40-0.65 | 0.55 | 0.50 (0.40-0.60) | 534 ± 21 | 542 | 0 / 1294 |
| R4 A0 2 m² | 0.75 | 0.65-0.80 | 0.70-0.75 | 0.70 (0.60-0.80) | 297 ± 9 | 186 | 0 / 517 |

Spread relative to the mean, at the best p (realised sd / realised mean):

| R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|
| 5.2 | 0.27 | 0.69 | 0.79 | 1.36 |

Shape of each curve:
- R1 falls steadily from 1133 (p = 0.05) to 371 (p = 0.95). It rewards gambling.
- R2 rises to a flat top: 7.4 at p = 0.8, 8.0 at 0.95.
- R3 and R4 peak in the middle.
- R5 is −21143 at p = 0.05, about 0 at 0.5, peaks at 437 at p = 0.8, and is 351 at 0.95.
- In the sensitivity variants, a larger cap or a smaller overhead moves the peak to a lower p: R3 0.85 / 0.70 / 0.55, R4 0.55 / 0.65 / 0.75.

Predicted (rules.md) against measured:
- Every best p matches.
- Every curve point is within 3.4% (the largest gaps are at p = 0.05, where the true m_p is 0.048, not 0.05).
- One exception: R5 at p = 0.5, measured −3.8 against predicted 0.0. That is 100% relatively, only because the value is near 0.
- So A(p)/A(0.9) follows the Gaussian ratio −ln(1−p)/−ln(0.1) closely.

CONFIDENCE:
- Rounds verified: A at p = 0.9 and m at 0.5, 0.7 and 0.9 match stage1/results/gibbs_rb_strat_max_v2.json exactly for all 300 seeds (max diff 0.0). Areas rise with p in every round.
- The mean m_p is within 0.002 of p at all 19 levels (the small "too small" bias known from Stage 1).
- I looked at both plots.
- The prediction check is not fully independent: it uses the measured 90% areas.
- Not tested: confirmation seeds (by instruction); p outside 0.05-0.95.

PROBLEMS:
- **Realised dots sit above the expected curve for p ≈ 0.1-0.8 in every rule.**
  - Realised hit − m_p is +0.01 to +0.06. It is beyond its band at only 2 of 19 p's (0.45: +0.058 ± 0.057; 0.80: +0.044 ± 0.041), and borderline at both.
  - Errors at different p's are strongly correlated, because they come from the same 300 bombs.
  - 17 of 300 bombs fall outside the 95% ellipse (expected 15).
  - I read it as chance in these 300 bombs, not a bias, but untested. The confirmation seeds could settle it if the Lead wants.
- **R1's realised mean at p = 0.05 is 914 ± 543**, as noisy as foreseen. The m_p estimator (1133 ± 67) is the reliable one.
- **R1 and R2 peak at the edge of the grid**, so their true best p lies at or beyond it (R1 below 0.05; R2 predicted 0.94, measured at the 0.95 edge).
- **The paired ranges are often a single p.** The paired test is very sharp because neighbouring p's are highly correlated. The band ranges are the honest "flat region".
- Matplotlib warned that ~/.matplotlib is not writable (sandbox). This is harmless, and the plots were written.

NEXT:
- The Lead writes stage2/REPORT.md, and the human picks a rule at Gate 2.
- Any other constant can be recomputed from stage2/rounds.npz without re-running the sampler: add it to rules.py and run curves.py, which takes seconds.
- For Stage 3: the realised point distributions per p are recoverable from rounds.npz (hit and area) for any rule.
