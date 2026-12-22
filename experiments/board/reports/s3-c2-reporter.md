ROLE / TASK:   Reporter, Stage 3 step 3. The single confirmation check of the Strategist's policies on seeds 10000-10999.
- Policies: A = choose_p_lockfree, B = choose_p_simple_both, fixed 0.85, fixed 0.45, and for reference choose_p and choose_p_simple.
- Opponent types p_o = 0.5, 0.7 and 0.9, under three models:
  - (a) nested-virtual
  - (b) independent-virtual
  - (c) nested-real
- Each policy was evaluated exactly once. No winner is picked here.

DONE:
- experiments/stage3/joint.py: new modes `confirm-run a b` and `confirm-merge`. The screening behaviour is unchanged: seeds 5 and 77 re-run identically. `m` is now recorded per ellipse.
  - Ran 4 chunks of 250 seeds on Pool(6), each 211-249 s.
- experiments/stage3/results/joint_confirm.npz: 1000 seeds x 400 virtual bombs x 19 p, plus the real bomb and m.
- experiments/stage3/confirm_eval.py, which writes experiments/stage3/results/confirm_eval.json:
  - the checks
  - an exact recursion with dp.Grid (dp.atoms replaced by a per-seed, seed-weighted version)
  - the step-0.5 check
  - 400 bootstrap reps
  - the 100 real matches
- experiments/stage3/README.md: two sections added (joint_confirm.npz, confirm_eval.json).

RESULT:

Checks on the confirmation table
| Check | Result | Pass |
|---|---|---|
| Per-seed recursion reproduces the Strategist's screening P(win) (policy_eval_c2.json, models a and b, 6 policies x 3 types) | max diff 9e-12 | PASS |
| Grid step 1 vs 0.5 (all policies, models, types, win and tie) | max diff 0.00032 | PASS (< 0.001) |
| Virtual points at p = 0.85 vs m_p-expected, same seeds | 152.76 vs 152.81, paired −0.05 ± 0.21 | PASS |
| Points at 0.85 vs screening 154.58 (different seeds) | 152.8 ± 1.9 (real bombs: 154.9 ± 4.4) | consistent |
| Virtual hit rate vs mean m_p, each p | −0.0028 to −0.0001; within binomial noise at 12/19 p (fails at 0.15 and 0.30-0.50) | FAIL, explained below |
| Virtual hit rate vs p, each p | −0.004 to −0.001; within the band at 4/19 p | known small bias plus the above |
| Real-bomb hit rate vs p | 0.048 to 0.956; 0.520 at p = 0.5, 0.860 at 0.85, 0.905 at 0.9 (± 0.02-0.03) | within noise, except the familiar small excess at middle p |

Note on the m_p check: this is an unlucky draw of the [s, 3001] stream, not a bias.
- The per-seed z-scores have sd 1.00 and mean −0.11.
- Five other streams on the same ellipses give v − m at p = 0.45 between −0.0013 and +0.0003 (± 0.0015).
- Effect: in models (a) and (b), the virtual bombs hit about 0.1-0.3 percentage points less often than the truth at middle p. This is tiny next to the policy gaps.

Ranked by the worse-model average of (a) and (b), P(win) averaged over the 3 types (screening from policy_eval_c2.json)
| Rank | Policy | Confirmation | Screening | Difference |
|---|---|---|---|---|
| 1 | A: choose_p_lockfree | 0.677 | 0.679 | −0.002 |
| 2 | B: choose_p_simple_both | 0.663 | 0.666 | −0.003 |
| 3 | ref: choose_p_simple | 0.658 | 0.660 | −0.002 |
| 4 | ref: choose_p (robust nested table) | 0.652 | 0.654 | −0.002 |
| 5 | fixed 0.85 | 0.642 | 0.644 | −0.002 |
| 6 | fixed 0.45 | 0.264 | 0.263 | +0.001 |
For every policy, (b) independent is the worse model, as it was on screening.

P(win) per type: 0.5 / 0.7 / 0.9, then the average
| Policy | (a) nested, confirmation | avg | screening avg | (b) independent, confirmation | avg | screening avg | (c) real, confirmation | avg | screening avg* |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.858 / 0.684 / 0.665 | 0.735 | 0.739 | 0.828 / 0.643 / 0.559 | 0.677 | 0.679 | 0.837 / 0.639 / 0.711 | 0.729 | 0.764 |
| B | 0.827 / 0.716 / 0.680 | 0.741 | 0.745 | 0.804 / 0.631 / 0.555 | 0.663 | 0.666 | 0.801 / 0.681 / 0.719 | 0.734 | 0.761 |
| ref choose_p_simple | 0.836 / 0.743 / 0.739 | 0.773 | 0.776 | 0.807 / 0.616 / 0.551 | 0.658 | 0.660 | 0.813 / 0.709 / 0.772 | 0.765 | 0.785 |
| ref choose_p | 0.890 / 0.755 / 0.588 | 0.744 | 0.747 | 0.823 / 0.622 / 0.510 | 0.652 | 0.654 | 0.872 / 0.720 / 0.632 | 0.741 | 0.776 |
| fixed 0.85 | 0.869 / 0.608 / 0.613 | 0.697 | 0.701 | 0.816 / 0.589 / 0.522 | 0.642 | 0.644 | 0.846 / 0.555 / 0.661 | 0.687 | 0.727 |
| fixed 0.45 | 0.589 / 0.098 / 0.107 | 0.265 | 0.263 | 0.448 / 0.207 / 0.137 | 0.264 | 0.263 | 0.595 / 0.106 / 0.134 | 0.278 | 0.324 |

\* The (c) screening values were computed by me with the same code on the 300 screening real rows. They are not in the Strategist's files.

Per type, the screening (a) and (b) values match the confirmation values to within ±0.008, for example A nested 0.864 / 0.690 / 0.663 on screening.

P(tie): at most 1e-7 for A, B, choose_p and fixed 0.85 in every model. choose_p_simple reaches 8e-5 (nested, vs 0.7). Fixed 0.45 reaches 1.0e-3 (nested, vs 0.5).

Paired differences against fixed 0.85, confirmation (95% percentile CI, 400 bootstrap reps over the 1000 seeds)
| Model | A − 0.85: vs 0.5 | vs 0.7 | vs 0.9 | avg | B − 0.85: vs 0.5 | vs 0.7 | vs 0.9 | avg |
|---|---|---|---|---|---|---|---|---|
| (a) nested | −0.011 [−0.012, −0.010] | +0.076 [+0.071, +0.081] | +0.051 [+0.049, +0.055] | +0.039 [+0.036, +0.041] | −0.042 [−0.044, −0.041] | +0.107 [+0.101, +0.114] | +0.067 [+0.065, +0.069] | +0.044 [+0.042, +0.046] |
| (b) independent | +0.012 [+0.012, +0.013] | +0.054 [+0.053, +0.056] | +0.038 [+0.036, +0.039] | +0.035 [+0.034, +0.036] | −0.012 [−0.013, −0.011] | +0.042 [+0.041, +0.043] | +0.033 [+0.031, +0.035] | +0.021 [+0.020, +0.022] |
| (c) real | −0.009 [−0.013, −0.005] | +0.084 [+0.067, +0.101] | +0.050 [+0.035, +0.063] | +0.041 [+0.033, +0.050] | −0.045 [−0.051, −0.038] | +0.125 [+0.107, +0.145] | +0.058 [+0.043, +0.071] | +0.046 [+0.039, +0.053] |
| Worse-model avg of (a), (b) | | | | +0.035 [+0.034, +0.036] | | | | +0.021 [+0.020, +0.022] |
Screening values for comparison (Strategist): A +0.038 nested and +0.035 independent; B +0.044 and +0.021. Both repeat.

Does the screening ranking repeat?
- **Worse-model ranking:** yes, exactly: A > B > choose_p_simple > choose_p > fixed 0.85 > fixed 0.45, and every average is within 0.003 of screening.
- **Within (a) and within (b):** the same order as on screening.
- **Within (c):** the order is choose_p_simple 0.765 > choose_p 0.741 > B 0.734 > A 0.729 > fixed 0.85 0.687 > fixed 0.45. On screening (c), A and B were swapped (0.764 vs 0.761). That gap is within noise.
- **Per type, the same pattern as on screening:**
  - Against p_o = 0.5, fixed 0.85 beats A (except under b) and beats B in every model.
  - Against 0.7 and 0.9, both candidates beat fixed 0.85 in every model, with every CI above 0.

100 disjoint real 10-round matches (model c, seeds 10000-10999 in blocks of 10), wins out of 100 (no ties anywhere; 95% CI about ±8 to ±10)
| Policy | vs 0.5 | vs 0.7 | vs 0.9 | exact (c) for comparison, in % |
|---|---|---|---|---|
| A | 82 | 62 | 66 | 84 / 64 / 71 |
| B | 80 | 72 | 73 | 80 / 68 / 72 |
| ref choose_p_simple | 86 | 76 | 80 | 81 / 71 / 77 |
| ref choose_p | 90 | 76 | 62 | 87 / 72 / 63 |
| fixed 0.85 | 86 | 58 | 65 | 85 / 56 / 66 |
| fixed 0.45 | 55 | 7 | 12 | 60 / 11 / 13 |
Every count is within its CI of the exact (c) value.

CONFIDENCE:
- Verified:
  - The evaluation code reproduces the Strategist's screening numbers to 9e-12.
  - Grid step 0.5 changes nothing beyond 0.00032.
  - The confirmation table is built with the same recipe: same sampler, rng, rule and K. Areas rise strictly with p on all 1000 seeds.
  - The 100 real matches use the scalar strategy functions on the actual float gaps and agree with the exact (c) values.
- What the bootstrap covers:
  - It covers only seed sampling, given the model. That is why the (a) and (b) CIs are so narrow: each seed contributes 400 bombs, and the difference of two policies on the same seeds is very stable.
  - It does not cover whether the opponent model is right.
- Every policy was tuned on screening only, so the confirmation numbers are out of sample. They came out 0.002-0.004 below screening in (a) and (b), which means almost no overfitting.
- Not tested: a human opponent; other opponent models.

PROBLEMS:
- Unlucky virtual-bomb stream on the confirmation seeds. It is a 3.5-sigma low draw at p = 0.35-0.45, checked against 5 other streams. It slightly lowers the virtual hit rates at middle p (≤ 0.003). It doesn't change any ranking.
- (c) real is noisy:
  - Each seed contributes a 0/1 outcome, so the screening (c) values from 300 rows sit 0.02-0.05 above the confirmation values. The biggest gap is vs 0.9, for example fixed 0.85: 0.817 on screening vs 0.661 on confirmation.
  - The paired (c) differences are stable: A − 0.85 is +0.037 on screening and +0.041 on confirmation.
- The confirmation table run took 4 x about 4 min, a bit slower than the estimated 9 min in total. Every command stayed under 10 min.

NEXT (Lead / Gate 3):
- On confirmation, A and B keep their screening gains over fixed 0.85 in every model:
  - worse-model averages: +0.035 and +0.021
  - real-bomb averages: +0.041 and +0.046
  - all with CIs above 0
- Against p_o = 0.5, fixed 0.85 stays slightly better than both candidates (by 0.01-0.045, except A under b).
- These gains still depend on the fixed-p opponent model.
- Fixed 0.45, the current game, wins only 26-28% on average.
- confirm_eval.json holds every number above.
