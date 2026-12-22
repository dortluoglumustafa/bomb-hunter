ROLE / TASK:   Scoring analyst, Stage 2 step 1: propose 3 to 5 scoring rules for the human to approve. Nothing was simulated or plotted.

DONE:          experiments/stage2/rules.md (5 rules: formula, sentence for the player, expected curve, problems in play, plus the paper proof)

RESULT:        The curves below are predicted by the Gaussian formula A(p) = k·(−ln(1−p)), with k taken from each screening round's recorded 90% area (stage1/results/gibbs_rb_strat_max_v2.json). S = 1679.3 m².

| Rule | Formula | E at p=0.05 / 0.5 / 0.9 | Best p (mean) | What it rewards |
|---|---|---|---|---|
| R1 current | found·S/A | 1144 / 847 / 459 | → 0 | gambling; unbounded |
| R2 log | found·max(0, log2(S/A)) | 0.7 / 5.3 / 7.9 | 0.94 | safe digs; forgiving of large ellipses |
| R3 cap | found·min(S/A, 1000) | 50 / 469 / 451 | 0.72 (rounds 0.33-0.89) | middle p; kink, ~fixed 1.68 m² dig |
| R4 overhead | found·S/(A + 1 m²) | 77 / 396 / 336 | 0.64 (rounds 0.46-0.72) | middle p, smooth, bounded ≤ 1679 |
| R5 stake | ±S/A (hit/miss) | −20591 / 0 / 408 | 0.81 (every round) | calibration; negative, unbounded losses |

- Gambling claim checked on paper and confirmed. For a Gaussian, E = (S/k)·p/(−ln(1−p)). This is decreasing in p, with limit S/k as p → 0, and f(0.05)/f(0.9) = 2.5.
- Stronger result: for any posterior and exact highest-density regions, d/dp(p/A) = (A − p/h)/A² ≤ 0 (since p ≥ h·A). So S/A never rewards a higher p.

CONFIDENCE:    Verified: the algebra (χ²(2) radius, monotonicity, R5 optimum 2g = (2p−1)/(1−p) → p ≈ 0.815) by hand, and the table by evaluating the formulas over the 300 recorded areas. The R1 prediction at p=0.9 (459) matches the bench's measured 456 ± 34.
               Not verified: real non-Gaussian effects (school wall, decoy on 6/300 rounds, ellipse fit bias at small p). No sampler run.

PROBLEMS:      None blocking.
               - R5's low-p values dwarf the other curves, so the plot will need a cut y-axis.
               - Under R1, the realised-hit average at p=0.05 over 300 seeds has a band of about ±50%.

NEXT:          The human picks which rules to plot. Default suggestion: all 5 (same samples, no extra cost).
               For step 2 I propose the expected points per seed = m_p·(hit points) + (1−m_p)·(miss points), with m_p from stage1/reference_v2, and the realised average as a check. The human or Lead should confirm this estimator and the constants (cap 1000, A0 = 1 m²).
