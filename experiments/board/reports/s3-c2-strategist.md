ROLE / TASK:   Strategist, Stage 3 cycle 2. Robustness check against a second opponent model, the independent-hit opponent. Its ellipse areas come from the same seed, but its hit comes from an independent virtual bomb. DPs and exact evaluation under both models, then up to 2 candidates ranked by the worse of the two models' average P(win). Screening rows only; confirmation seeds not touched.

DONE:
- experiments/stage3/dp.py, extended:
  - `atoms(p_o, j, model)` gives the distribution of d. The independent model is exact: per seed, d has 4 values (both miss 0, bot only +vb, opponent only −vo, both vb − vo), with the seed's hit rates over its 400 bombs. That equals the per-seed convolution of the 400 x 400 values.
  - `Grid(h, types, model="nested" | "independent" | "both")` and `optimise(banned=...)`.
  - Nested results are reproduced (mix optimum 0.78154, same as cycle 1 to 2e-12).
- experiments/stage3/run_robust.py (about 4 min): grid check, DPs, the exact matrix under both models, the lock-in diagnostic, the independent-model Monte Carlo and the plot.
- experiments/stage3/strategy.py: added `choose_p_lockfree` (candidate A, table in experiments/stage3/strategy_c2.json) and `choose_p_simple_both` (candidate B). `choose_p` and `choose_p_simple` are unchanged.
- experiments/stage3/strategy_c2.json: candidate A's table (same layout as strategy.json).
- experiments/stage3/results/policy_eval_c2.json: full matrix (win and tie per model and type), grid check, MC.
- experiments/stage3/policy_c2.png: candidate A and the both-model reference table, p* against gap for rounds_left 10, 5, 3, 2, 1.

RESULT:

**1. Optimal policy under the independent model** (optimum P(win): 0.852 / 0.669 / 0.665 per type, 0.714 for the redrawn mix; cycle-1 nested optima were 0.967 / 0.957 / 0.967)
- **No lock-in.** Copying p_o no longer freezes the gap, which is why the per-type optima fall from about 0.96 to 0.67-0.85.
- **Early (rounds_left ≥ 5):** 0.85, going to 0.90-0.95 with a big lead (about +150 to +200 or more).
- **Late and ahead:** safe, 0.90-0.95 with a lead of about 70-100 or more.
  - With a small lead in the last round it plays smaller ellipses, 0.50-0.85, rising with the lead.
- **Late and a little behind (about 30-100):** still wider, 0.90-0.95. A hit (about 150-200 points) in a round the opponent misses closes the gap, and a wide ellipse hits most often.
- **Late and far behind (about 150-250):** now the classic bold play, a smaller ellipse (0.6-0.8, down to 0.3 at −250 in the last round), because it needs the bigger points.
- **Near gap 0, late:** 0.65-0.80.
- So "behind → wider" holds in both models for small deficits. Only for large deficits do the models disagree: the nested model stays wide, the independent model goes small.

**2. Exact P(win), each type and average, under both models** (ties are 0.000 unless shown)
| Policy | Nested 0.5 / 0.7 / 0.9 | Nested avg | Indep 0.5 / 0.7 / 0.9 | Indep avg | Worse model avg | Nested avg with 0.5/0.7/0.9 → +0.05 |
|---|---|---|---|---|---|---|
| Robust table, nested mix (`choose_p`) | 0.894 / 0.758 / 0.587 | 0.747 | 0.827 / 0.625 / 0.510 | 0.654 | 0.654 | 0.740 |
| Simple rule (`choose_p_simple`) | 0.842 / 0.748 (tie .0001) / 0.739 | 0.776 | 0.812 / 0.619 / 0.550 | 0.660 | 0.660 | 0.719 |
| Independent mix table | 0.861 / 0.685 / 0.675 | 0.740 | 0.835 / 0.650 / 0.557 | 0.681 | 0.681 | 0.714 |
| **A: indep. mix table, lock-free (`choose_p_lockfree`)** | 0.864 / 0.690 / 0.663 | 0.739 | 0.833 / 0.647 / 0.557 | 0.679 | **0.679** | 0.739 |
| **B: lock-free simple rule (`choose_p_simple_both`)** | 0.833 / 0.721 / 0.680 | 0.745 | 0.809 / 0.634 / 0.554 | 0.666 | **0.666** | 0.745 |
| Both-model mix table, lock-free (reference) | 0.883 / 0.720 / 0.639 | 0.747 | 0.837 / 0.643 / 0.538 | 0.673 | 0.673 | 0.747 |
| Fixed 0.80 | 0.869 / 0.643 / 0.546 | 0.686 | 0.797 / 0.592 / 0.520 | 0.636 | 0.636 | 0.686 |
| **Fixed 0.85** | 0.875 / 0.615 / 0.612 | 0.701 | 0.821 / 0.592 / 0.520 | 0.644 | **0.644** | 0.701 |
| Fixed 0.90 | 0.849 / 0.595 / 0.000 (tie 1) | 0.481 | 0.817 / 0.589 / 0.433 (tie 0.133) | 0.613 | 0.481 | 0.512 |
| Fixed 0.45 (current) | 0.593 (tie .001) / 0.093 / 0.103 | 0.263 | 0.451 / 0.204 / 0.133 | 0.263 | 0.263 | 0.263 |

- The independent model is the worse model for every policy, so the max-min ranking equals the ranking on the independent-model average.
- The last column shows how much of each nested result comes from lock-in: every 0.5 / 0.7 / 0.9 in the policy is replaced by 0.55 / 0.75 / 0.95.
  - Cycle 1's simple rule loses 0.057 (0.776 → 0.719), so most of its nested edge was lock-in.
  - The robust table loses 0.007. A and B lose nothing.

**3. Candidates (ranked by worse-model average)**
| Rank | Candidate | Worse-model avg | vs fixed 0.85 |
|---|---|---|---|
| 1 | A: DP against the independent-hit mix (types redrawn each round), p = 0.5 / 0.7 / 0.9 banned | 0.679 | +0.035 (nested +0.038, indep +0.035) |
| 2 | B: simple rule, 0.85 except with rounds_left ≤ 3: \|gap\| < 30 → 0.65; −100 < gap ≤ −30 or gap ≥ 60 → 0.95 | 0.666 | +0.021 (nested +0.044, indep +0.021) |

- **Why the ban:**
  - The bot cannot copy the opponent's exact ellipse anyway when the opponent is a human, so lock-in can't be a source of gain.
  - The unbanned independent-mix table is only +0.002 higher (0.681), and its nested result partly relies on lock-in (0.740 → 0.714 when shifted).
  - The table that mixes both models is lower on the worse model (0.673), because it gives up some independent-model wins for nested ones.
- **B's thresholds** came from a grid search on the average over both models (162 lock-free combinations; L 3-5, tie band 30-50, behind band 100-150, lead 40-100, tie p 0.65-0.80). It is **tuned in-sample**, so its numbers are slightly optimistic. B ties for the best of these by the max-min measure (0.6656).
- **Per type, neither candidate is better everywhere.**
  - Against p_o = 0.5, fixed 0.85 is a little better: A −0.011 nested, +0.012 indep; B −0.042 nested, −0.012 indep.
  - Against 0.7 and 0.9, both candidates beat 0.85 in both models (+0.03 to +0.11).

CONFIDENCE:
- **Grid:** step 1 → 0.5 changes every independent-model optimum by ≤ 3.1e-5. Candidate A evaluated at steps 1 / 0.5 / 0.25 / 0.125 differs by ≤ 1.3e-4.
- **Monte Carlo, independent model** (200,000 matches per type, seed 3303; seed s, bot bomb k and opponent bomb k' drawn independently):
  - 16 of 18 exact values (6 policies x 3 types) lie inside the 95% interval.
  - The 2 outside, which is about what 18 checks at 95% predict:
    - indep-mix table vs 0.5: MC 0.8374 vs exact 0.8348 ± 0.0016. Re-run with 3 x 400,000 on new seeds: 0.8339 / 0.8346 / 0.8354, all fine.
    - A vs 0.9: 0.5594 vs 0.5570 ± 0.0022. Re-run with 4,000,000 matches: 0.55702 ± 0.00049, fine; fixed 0.85 in the same run: 0.51993 vs exact 0.51981.
- **Code:** `choose_p_lockfree` returns the same p as the DP table on 2005 gaps (random, 0, ±1e-9, ±3000) for every rounds_left. The independent model has the same mean d per round as the nested one (39.1 / 9.6 / 1.7), as it must.
- **Not tested:** confirmation seeds; a correlation strength between the two extremes; a real human; a bot that infers the opponent's type.

PROBLEMS:
- Every gain over fixed 0.85 still depends on the opponent being one of the 3 fixed-p types. In the worse model it is +0.02 to +0.035. That is small, but it is a 3-5% relative rise in wins.
- Cycle 1's simple rule should be dropped: most of its nested advantage is lock-in, and it is below both candidates in the independent model.
- Tables have jagged bits where the gap is near hopeless (for example p ≈ 0.05-0.3 when behind by about 250-280 in the last round). These states are rare and their probabilities are tiny.

NEXT:
- **Reporter, confirmation seeds:**
  - Policies: `choose_p_lockfree` (A), `choose_p_simple_both` (B), fixed 0.85, fixed 0.45; also `choose_p` / `choose_p_simple` if wanted.
  - Run each under both models: nested = same virtual bomb for both players; independent = the opponent's hit from an independent bomb of the same seed.
  - Expected screening values are in results/policy_eval_c2.json.
- **Gate 3:**
  - A is the best max-min candidate. B is nearly as good and fits in 5 lines.
  - Fixed 0.85 is the plain fallback.
  - All three keep the game's rounds_left convention (10 → 1) and gap = bot − player, and a gap of exactly 0.0 uses the zero_gap entry.
