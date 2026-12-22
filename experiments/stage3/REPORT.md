# Stage 3 report: the bot's strategy (Gate 3)

Lead, 2026-12-22. Fixed inputs:
- **Sampler:** gibbs_rb_strat_max_v2 (Stage 1).
- **Rule for both players:** S/(A + 6 m²) on a hit (Stage 2).
- **Match:** 10 rounds; the bot sees only the scores.
- **Goal:** the highest chance that the bot's final total beats the player's.

All headline numbers were re-checked by the Lead with independent Monte Carlo runs, and the 100 real confirmation matches were recounted. Every check matched.

## Opponent model and its limit
The opponent is a simulated player who always digs the minimum-area 50%, 70% or 90% ellipse. The bot can't tell which type it faces, so strategies are built against an equal mix of the three.

How tightly the opponent's hits are tied to the bot's matters a lot, so every strategy was judged under two extremes:
- **(a) Nested:** the opponent digs from the same posterior samples, so its ellipse sits exactly inside or around the bot's.
- **(b) Independent:** same round and ellipse sizes, but the opponent's hit is drawn separately.
- **(c) Real bombs:** the nested model with the real bomb positions, a check of calibration.

A real human lies somewhere between (a) and (b). Strategies are ranked by the worse of (a) and (b).

Cycle 1 found a lock-in trick: by copying the opponent's p, the bot digs the identical ellipse and freezes the score gap. It works only against a simulated clone. Policies that gained mainly from it were dropped, and both finalists never play p = 0.5, 0.7 or 0.9.

## Results on the 1000 fresh confirmation rounds (one evaluation each)

P(win) averaged over the three opponent types. Ties are below 1e-7 for every policy here except fixed 0.45, whose ties reach 1e-3.

| Policy | (a) nested | (b) independent | Worse of (a), (b) | (c) real bombs | Screening, worse model |
|---|---|---|---|---|---|
| **A: score-aware table** (`choose_p_lockfree`) | 0.735 | 0.677 | **0.677** | 0.729 | 0.679 |
| **B: 5-line rule** (`choose_p_simple_both`) | 0.741 | 0.663 | **0.663** | 0.734 | 0.666 |
| Fixed p = 0.85 | 0.697 | 0.642 | 0.642 | 0.687 | 0.644 |
| Fixed p = 0.45 (current game) | 0.265 | 0.264 | 0.264 | 0.278 | 0.263 |

Gain over fixed 0.85, with 95% bootstrap CIs over seeds:

| Policy | (a) nested | (b) independent | (c) real bombs |
|---|---|---|---|
| A | +0.039 [0.036, 0.041] | +0.035 [0.034, 0.036] | +0.041 [0.033, 0.050] |
| B | +0.044 [0.042, 0.046] | +0.021 [0.020, 0.022] | +0.046 [0.039, 0.053] |

- **By opponent type:** both candidates beat fixed 0.85 against the 70% and 90% opponents in every model. Against the 50% opponent, fixed 0.85 is slightly better, by 0.01-0.045, except for A under (b).
- **No overfitting:** the confirmation numbers repeat screening to within 0.004.
- **100 real matches (10 fresh rounds each):**

  | Policy | Wins vs 50% | vs 70% | vs 90% |
  |---|---|---|---|
  | A | 82 | 62 | 66 |
  | B | 80 | 72 | 73 |
  | Fixed 0.85 | 86 | 58 | 65 |
  | Fixed 0.45 | 55 | 7 | 12 |

## The strategies in words

![policy](policy_c2.png)

**B, the 5-line rule:** dig the 85% ellipse, except in the last 3 rounds:

| Score gap (bot − player) | p |
|---|---|
| \|gap\| < 30 (level) | 0.65: a smaller ellipse, so a hit gives a lead |
| −100 < gap ≤ −30 (a little behind) | 0.95: it scores in the rounds where the opponent misses |
| gap ≥ 60 (ahead) | 0.95: it rarely misses |
| otherwise | 0.85 |

**A, the score-aware table:** the same idea, finer-grained.
- 0.85 early, rising to 0.95 with a big lead.
- 0.60-0.80 when level late, and 0.95 when a little behind late.
- A smaller ellipse when far behind late, down to 0.05 at hopeless gaps.
- The table has about 56,000 entries, a 330 KB JSON file.

## Caveats
- **Every gain over fixed 0.85 assumes the opponent is a fixed-p player** working from a correct posterior. A real human isn't. The per-type gains (up to +0.13) should be read as an upper range, and the worse-model gain (+0.02 to +0.035) as the safer expectation.
- **Fixed 0.85 is the plain choice that depends least on the opponent model.** It also maximises expected points per round.
- **B was tuned on the screening rounds.** Its confirmation numbers held up (−0.003).

## Decision for the human (Gate 3)
1. **Which strategy goes into the game?**
   - **A:** the highest worse-model win rate (+0.035 over fixed 0.85), but it needs a 330 KB table shipped with the game.
   - **B:** +0.021 in the worse model and +0.046 with real bombs, in 5 readable lines.
   - **Fixed 0.85:** the simplest.
   - **My recommendation: B.** Its gap to A (0.014 in the worse model, and B is ahead with real bombs) is smaller than the uncertainty about how a human plays, and it can be read and changed in `config.py`.
2. **The Gate 3 change plan** (no commit unless asked):
   - `inference.py`: add the Stage 1 sampler as a new function, with its helpers from gibbs_da / gibbs_rb / gibbs_rb_strat_max_v2, keeping the project's comment style. Keep `metropolis_hastings` unless you want it removed.
   - `bot.py`: `points` becomes `school.area() / (ellipse.area(ell) + C.SCORE_OVERHEAD)`. `decide` samples with the new sampler, picks p with the chosen strategy from (bot_score − player_score, rounds_left), and fits that ellipse.
   - `config.py`: `SCORE_OVERHEAD = 6.0`, plus the strategy constants (B: the base p, last-rounds count and gap thresholds), and the sampler settings (4000 sweeps, m = 10, burn-in 1500). `BOT_P` / `BOT_P_LEVELS` would no longer be used.
   - `checks.py`: point the grid and calibration checks at the new sampler, then run `checks.py` and show the diff.
   - `simulate.py` still sweeps a fixed p with the old sampler and scoring. Update it or leave it? It isn't part of the game.

Files: joint.py, joint.npz, joint_confirm.npz, dp.py, run_dp.py, run_robust.py, strategy.py, strategy.json, strategy_c2.json, confirm_eval.py, results/*.json, policy.png, policy_c2.png; board/reports/s3-c*.md.
