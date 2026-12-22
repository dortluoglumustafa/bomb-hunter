ROLE / TASK:   Strategist, Stage 3 step 2. Backward DP over (gap, rounds_left) for P(bot wins a 10-round match), on the screening rows of stage3/results/joint.npz (300 seeds x 400 virtual bombs). Sampler gibbs_rb_strat_max_v2, rule S/(A + 6 m²), opponent = min-area p_o-ellipse, p_o in {0.5, 0.7, 0.9}. No confirmation matches played.

DONE:
- experiments/stage3/dp.py: the DP. States: "gap exactly 0" (start, or every round level so far) plus 1-point cells; one round moves the gap by d = bot − opp from the same row. Expectations via FFT. If several p's are exactly equal (match already decided), it picks the one nearest 0.85.
- experiments/stage3/run_dp.py (about 1 min): grid check, the tables, exact evaluation of every policy, Monte Carlo check, plot, outputs.
- experiments/stage3/strategy.py: choose_p(gap, rounds_left) (robust table) and choose_p_simple(gap, rounds_left). Gaps beyond ±2802 clamp to the edge. A gap of exactly 0 has its own entry.
- experiments/stage3/strategy.json: robust table (h = 1 point, N = 2802 cells each side, 10 rounds_left) + zero_gap row.
- experiments/stage3/results/policy_eval.json: the full matrix (all 19 fixed p's, per-type DPs, robust, simple), the grid check and the MC.
- experiments/stage3/policy.png: robust p* against gap for rounds_left 10, 5, 3, 2, 1.

RESULT:

P(win) over 10 rounds from gap 0, exact recursion (P(tie) in brackets wherever it is not ~0)
| Policy | vs 0.5 | vs 0.7 | vs 0.9 | average | redrawn-mix model |
|---|---|---|---|---|---|
| DP vs 0.5 only | 0.967 | 0.648 | 0.335 | 0.650 | 0.591 |
| DP vs 0.7 only | 0.713 | 0.957 | 0.491 | 0.720 | 0.684 |
| DP vs 0.9 only | 0.770 | 0.385 | 0.967 | 0.708 | 0.651 |
| **Robust DP (mix)** | **0.894** | **0.758** | **0.587** | **0.747** | 0.782 |
| Simple rule | 0.842 | 0.748 (tie 0.0001) | 0.739 | 0.776 | 0.750 |
| Fixed 0.85 = best fixed vs 0.5, vs 0.9 and on average (= Stage 2 best) | 0.875 | 0.615 | 0.612 | 0.701 | 0.732 |
| Fixed 0.80 = best fixed vs 0.7 | 0.869 | 0.643 | 0.546 | 0.686 | 0.713 |
| Fixed 0.45 (current BOT_P) | 0.593 (tie 0.001) | 0.093 | 0.103 | 0.263 | 0.148 |
Ties: about 1e-7 for the robust policy. A tie needs every round level (both miss, or the same ellipse). Fixed p = p_o always ties (d = 0 in every round).

Checks
| Check | Result |
|---|---|
| Grid step 1 → 0.5 → 0.25, optimal P(win) (3 types + mix) | largest change 1.0e-5 (step 1 → 0.5), 1.6e-5 (0.5 → 0.25) |
| Robust policy evaluated on the step-0.5 grid | 0.8944 / 0.7581 / 0.5873, changes ≤ 1.6e-4 |
| Monte Carlo, robust, 200000 matches per type, seed 3302 | 0.8952 ± 0.0013 / 0.7595 ± 0.0019 / 0.5864 ± 0.0022, exact value within the interval for all 3 types; ties 0 |
| Monte Carlo, simple rule | 0.8423 / 0.7486 / 0.7381 (± 0.002), agree with the exact values |
| Vectorised table lookup = scalar choose_p (30,000 gaps incl. 0, ±1e-9, ±3000) | identical |

The robust policy in words (policy.png)
- **Early (rounds_left 6-10):** almost always 0.85, the points-best p. Two exceptions: 0.80 with a small lead (about +20 to +130) and 0.90 with a big lead (above about +200 to +340).
- **Late (rounds_left ≤ 5), it plays safe when ahead:** 0.90 with a lead of about +80 to +250 or more.
- **Late, bold when behind means a wider ellipse here, not a smaller one:** 0.90-0.95 when behind by about 30-150 (1 round left) or 30-320 (2-3 left).
  - The opponent's ellipse is nested with the bot's. A smaller ellipse only hits when the opponent hits too, and then it gains just the area difference.
  - The only big swing comes from hitting when the opponent misses, and that needs p > p_o.
- **Near gap 0, late:** a smaller ellipse. At exactly 0 it plays 0.65 with 1-3 rounds left and 0.80 with 4-5 left. A 1-60 point lead in the last round gives 0.50-0.70, so a hit gains points while both players hit.
- **Hopeless or locked gaps:** every p gives the same P(win) (0 or 1), so the tie-break shows 0.85. Examples: behind by more than about 280 in the last round, or 550 with 2 left. The jagged bits at the edge of what is still reachable (for example −270 to −200 with 1 round left) chase very small probabilities.

Simple rule (choose_p_simple)
- 0.85, except with rounds_left ≤ 5:
  - |gap| < 40 → 0.70
  - −100 < gap ≤ −40 → 0.95
  - gap ≥ 60 → 0.90
- The thresholds are round numbers. They were picked by a coarse grid search for the best average P(win) over the 3 types on the screening rows.

| Compared with the robust table | vs 0.5 | vs 0.7 | vs 0.9 | average | redrawn-mix |
|---|---|---|---|---|---|
| Simple − robust | −0.053 | −0.010 | **+0.152** | +0.030 | −0.032 |

CONFIDENCE:
- Verified: the grid doesn't matter (changes below 2e-4, far under 0.001). Exact recursion and an independent Monte Carlo agree within noise. choose_p reproduces the table it was built from. The fixed-p rows match the Reporter's one-round picture: 0.85 is best for points and best fixed for winning. A fixed p = p_o gives tie = 1, and fixed 0.05 vs 0.5 gives tie = 0.503^10 = 0.001.
- All numbers come from screening rows. The simple rule's thresholds were tuned on them, so its numbers are slightly optimistic. Confirmation seeds were not touched (the Reporter's job).
- Not tested: other opponent models (a human, an opponent with a different posterior, mixed or adaptive opponents); a bot that infers the opponent's type from the scores.

PROBLEMS:
1. **The redrawn-mix model is a poor stand-in for an unknown but fixed type.** The robust table is optimal for its own model (0.782), but on the real criterion it averages 0.747. A plain threshold rule gets 0.776, and the gap is almost all against p_o = 0.9 (0.587 vs 0.739). Why:
   - Playing p = p_o gives the same ellipse as the opponent, so d = 0 and the lead is frozen.
   - The per-type DPs win 0.96-0.97 mostly by this lock-in. Once ahead, they copy p_o.
   - With the type redrawn every round, the robust DP can't lock in. The simple rule's "ahead late → 0.90" does lock in against type 0.9.
2. **That lock-in is an artefact of the opponent model.** The model opponent is a deterministic player using the same posterior. A human will not dig the bot's exact ellipse. So the simple rule's +0.15 against 0.9 (and the 0.97 of the per-type DPs) should not be expected against a person. Further tuning of the simple rule (L = 6, a = 30, c = 40 → average 0.790) adds gains only through the same lock-in, so I did not adopt it.
3. Against p_o = 0.9, the robust table (0.587) is slightly worse than fixed 0.85 (0.612). Against 0.5 and 0.7 it is much better (+0.020, +0.143).

NEXT:
- Reporter: check on confirmation seeds:
  - strategy.choose_p and strategy.choose_p_simple, against fixed 0.85, fixed 0.80 and fixed 0.45, for each opponent type
  - P(win) and P(tie) per type
  - also the per-type DP tables if wanted (rebuild them with dp.Grid(1.0, (p_o,)).optimise())
  - Expected screening values are in results/policy_eval.json.
- Lead / human at Gate 3:
  - The robust table is the asked-for main strategy (+0.046 on average over fixed 0.85).
  - The simple rule scores higher on average, but part of that comes from the lock-in artefact.
  - Fixed 0.85 is the safe, model-light choice. Every adaptive gain here depends on the opponent model.
  - In game.py, call choose_p(bot_score − player_score, rounds_left) with the same rounds_left convention (10 → 1). A gap of exactly 0.0 hits the zero_gap entry.
- If the opponent model is kept, a better robust strategy would be a DP over (gap, rounds_left, belief about the type). The opponent's round points reveal its ellipse area, and so its type. Not done here.
