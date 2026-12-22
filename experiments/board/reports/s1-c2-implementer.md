ROLE / TASK:   Implementer, Stage 1 cycle 2. Code Cards 5, 6 and 7 (gibbs_rb_wide, gibbs_rb_strat, gibbs_rb_strat_max), smoke-test them, and run the extra marginal check for Card 6's stratified draws. split_fit_ellipse is out of scope and was not implemented.

DONE:
- experiments/stage1/samplers/gibbs_rb_wide.py       Card 5: thin wrapper, gibbs_rb.sample(n_sweeps=4000, m=6)
- experiments/stage1/samplers/gibbs_rb_strat.py      Card 6: draw_many_b_strat (steps 2a-2g), passed to the unchanged gibbs_rb chain
- experiments/stage1/samplers/gibbs_rb_strat_max.py  Card 7: gibbs_rb_strat.sample(m=10)
- experiments/stage1/samplers/gibbs_rb.py            small refactor:
  - new `draw_fn` parameter (default: its own draw_many_b)
  - the fill step now fills both kinds of missing row with the chain's b after step B: rows missing at the end (draw_many_b), and NaN rows (stratified version, so a failed slot is filled in place, as in step 2f)
  - gibbs_rb's own output is bit-identical to before: np.array_equal on seeds 0-3 (default settings) and on seed 1 with freeze_cw.
- experiments/stage1/smoke_logs/gibbs_rb_wide.txt, gibbs_rb_strat.txt, gibbs_rb_strat_max.txt
- experiments/board/implemented.md (new "Cycle 2" section)
- bench.py not run; confirmation seeds not touched.

RESULT:

| Sampler | Rows | 1 runs seeds 0-4 | 2 deterministic | 3 grid mass seed 1 / 2 / 3 | 4 s/round mean (median) | ellipse alone | 5 fallbacks per sweep (seeds 0-9) | Over-budget rule (> 0.85 s) | Status |
|---|---|---|---|---|---|---|---|---|---|
| gibbs_rb_strat_max (timed first) | 40000 | PASS | PASS | 0.896 / 0.895 / 0.898 PASS | 0.604 (0.591) | 0.134 s | C 5.7e-3; W, B 0; fill 0 events / 0 rows | not triggered, m stays 10 | PASS |
| gibbs_rb_strat | 24000 | PASS | PASS | 0.895 / 0.898 / 0.897 PASS | 0.547 (0.543) | 0.082 s | C 5.9e-3; W, B 0; fill 0 / 0 | not triggered, m stays 6 | PASS |
| gibbs_rb_wide | 24000 | PASS | PASS | 0.897 / 0.895 / 0.899 PASS | 0.512 (0.514) | 0.083 s | C 5.6e-3; W, B 0; fill 0 / 0 | not triggered, m stays 6 | PASS |

Extra check, Card 6's draw function on its own (seed 0, n0 = 12, so sd = 0.722; 200000 rows; share of rows within R of m0, got - exact):

| m | m0 | R = 0.5 sd | 1 sd | 1.5 sd | 2 sd | 2.5 sd | 3 sd | quadrant shares |
|---|---|---|---|---|---|---|---|---|
| 6 | (50, 37.5), deep inside; exact = 1 - exp(-R²/2sd²) | +0.0000 | +0.0007 | -0.0003 | -0.0003 | -0.0005 | -0.0003 | 0.2503 0.2497 0.2503 0.2497 (exact 0.25) |
| 10 | same | -0.0003 | -0.0001 | +0.0004 | -0.0001 | +0.0002 | +0.0003 | 0.2496 0.2504 0.2496 0.2504 |
| 6 | (35, 44.6), 0.4 m from the edge; exact from 2M iid rejection draws | -0.0004 | +0.0003 | -0.0012 | -0.0003 | -0.0006 | -0.0002 | 0.3508 0.3531 0.1483 0.1478 (exact 0.3518 0.3518 0.1483 0.1482) |
| 10 | same | +0.0004 | +0.0010 | +0.0012 | -0.0001 | -0.0003 | -0.0003 | 0.3514 0.3528 0.1468 0.1490 |

Exact values, deep inside: 0.1175, 0.3935, 0.6753, 0.8647, 0.9561, 0.9889. The iid standard error per cell is 0.0002-0.0011. Every difference is within about 1.2 of these (only a rough guide, because rows from one call are dependent). All rows were finite and inside the school. The edge case exercises step 2f (replace, never drop) and also matches.

CONFIDENCE:
- Verified by running: the 5 smoke checks for each card, the bit-identity of gibbs_rb after the refactor, and the marginal check above.
- Code checked against the cards:
  - angles θ0 + 2πi/m with θ0 uniform
  - u = (permutation + uniform)/m, and r = sqrt(-2 log1p(-u))
  - out-of-school rows are replaced by an independent exact draw (batches of 4, up to 20 batches); a NaN slot is filled with the chain's b and counted
  - the n0 = 0 case uses school.sample_uniform
  - the chain is unchanged: draws are still made right after step Z, and the random numbers are used in the same order as gibbs_rb apart from the draw function itself
- Same limit as cycle 1: the grid check freezes c and w, so it doesn't exercise steps W, C or the swap. The chain code for those steps is unchanged from cycle 1.
- Not verified: calibration error, hit rate, ESS (Reporter's job).

PROBLEMS:
- None blocking. The C fallback still fires in about 0.6% of sweeps (same cause as in cycle 1: rounds with a tiny decoy weight; the step is a valid MH step). The fill fallback never fired.
- Timing: load average was about 2.2-2.5 during my runs (processes I can't see), so the seconds may be slightly high. All cards have at least 0.25 s of margin under the 0.85 s rule.
- I did not count how often step 2f replaces a row in real rounds. It only matters for speed, and the timing already includes it.
- As the Ideator warned, rows within a sweep of the stratified samplers are negatively correlated, so bench ESS may exceed the row count. That is expected, not a bug.

NEXT:
- Reporter: bench gibbs_rb_wide, gibbs_rb_strat and gibbs_rb_strat_max. All accept start and freeze_cw. Card 5 vs Card 6 is the paired test of stratifying (same chain, same sweeps, same m). Card 7 at 0.60 s is the slowest, expect about 2 min of bench wall time per sampler.
- Lead: gibbs_rb.py changed (draw_fn parameter and NaN-row fill). Its output is bit-identical, so the cycle-1 results for gibbs_rb remain valid.
