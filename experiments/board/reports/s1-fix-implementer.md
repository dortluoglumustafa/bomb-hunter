ROLE / TASK:   Implementer, Stage 1 fix round (human-approved extra round). Write gibbs_rb_strat_max_v2 with Fix A (batched cut re-draws, exact) and Fix B (longer burn-in, sized on screening seeds only), and smoke-test it. ellipse.py, the game files and the old sampler files are unchanged.

DONE:
- experiments/stage1/samplers/gibbs_rb_strat_max_v2.py: the new sampler.
  - `sample(pts, rng, start=None, freeze_cw=False)` calls gibbs_rb.sample(n_sweeps=4000, m=10, burn_in=BURN_IN=1500, p_mode=0.25, draw_fn=draw_many_b_strat_batched) and passes start and freeze_cw through.
  - `counts = gibbs_rb.counts`, the same shared dict as the other samplers.
  - draw_many_b_strat_batched makes the stratified rows with exactly the code and random-number order of gibbs_rb_strat.draw_many_b_strat. For the k rows outside the school, it draws iid candidates from N(m0, sd²) in chunks of 4k, 8k, 16k ..., with one contains call per chunk, up to 4·TRIES = 80 candidates per outside row in total. The first k in-school candidates replace the outside rows; rows still missing stay NaN, and gibbs_rb.sample fills them as before.
- experiments/stage1/marginal_check_v2.py: the Fix A test. Log: stage1/smoke_logs/marginal_check_v2.txt.
- experiments/stage1/warmup.py: the Fix B measurement. Screening seeds only; it refuses anything outside 0-299 and uses Pool(6). Results are in stage1/warmup/settle_*.json and summary.txt.
  - It traces the gibbs_rb burn-in loop (Z, W, B, C, M). This is a copy with a trace added; gibbs_rb.py was not changed.
- experiments/stage1/time_round.py: one-round timing diagnostic. Log: stage1/smoke_logs/time_10220.txt.
- experiments/stage1/smoke_logs/gibbs_rb_strat_max_v2.txt (smoke.py output).
- board/implemented.md ("Fix round" section) and one line in board/log.md.
- bench.py not run. Confirmation seeds were used only for the allowed timing of round 10220.

RESULT:

Fix A: marginal check. 3 seeds x 200000 rows per case, n0 = 12 (sd 0.722), m = 10. Exact values come from the half-plane cut Gaussian (verified: within 6 sd of each centre, school.contains equals y ≤ 45). The test radii sit at the exact 10/30/50/70/90% points; quadrants are taken around the exact cut mean. The old function was run on the same seeds as a control.

| Case | exact P_in | new: largest abs. diff (largest z) | old control: largest abs. diff (largest z) | NaN share new / old |
|---|---|---|---|---|
| deep inside (50, 37.5) | 1.000 | 0.0001 (0.25) | same (bit-identical) | 0 / 0 |
| 0.4 m inside a wall (35, 44.6) | 0.710 | 0.0008 (1.37) | 0.0011 (1.81) | 0 / 0 |
| 1.26 m outside (35, 46.26) | 0.040 | 0.0008 (1.25) | 0.0004 (0.71) | 0 / 0.037 |
| 1.63 m outside (35, 46.63) | 0.012 | 0.0007 (1.56) | 0.0009 (1.23) | 0.147 / 0.379 |

- All non-NaN rows are inside the school. The P_in 1.2% case exercises the shared pool and the NaN path.
- With BURN_IN set back to 200, v2 is bit-identical to gibbs_rb_strat_max on seeds 0-4. On seed 5 it differs, because 1903 rows fell outside the school and the re-draw stream is different.

Fix B: settle sweeps. Screening seeds 0-299, 10 chains each (rng [s, 500+k]), start from default_start, 3000 sweeps.

| Item | Value |
|---|---|
| Seeds skipped (< 99% of reference rows within 3 m) | 7: 162, 163, 164, 171, 174, 242, 264 |
| Chains used / never settled | 2930 / 0 |
| Settle sweep: median, p99, p99.9, max | 1, 28, 268, 938 (seed 227, chain 8) |
| Chains settling after 200 / 500 / 1000 / 2000 | 4 (seeds 40, 227) / 2 (seeds 40, 227) / 0 / 0 |
| 10 largest | 938 (227), 660 (40), 305 (227), 265 (227), 167 (40), 163 (227), 123 (227), 123 (53), 103 (53), 88 (40) |
| Left the threshold again after settling | 299 chains, at most 8 sweeps each: tail visits, not a stuck chain |
| **Chosen burn_in** | **1500** (938 x 1.5 = 1407, rounded up to the next 100) |

Smoke tests for v2:

| Check | Result |
|---|---|
| 1 shape, no NaN, in school (seeds 0-4) | PASS, (40000, 2) |
| 2 deterministic | PASS |
| 3 grid mass seed 1 / 2 / 3 | 0.896 / 0.894 / 0.900 PASS |
| 4 s/round, seeds 0-9, one core (sampler + 90% ellipse) | mean 0.701, median 0.692, max 0.756 (load 6-8). Re-time 0.697, with old strat_max 0.605 in the same run (load 3). Within the 0.85 s cap |
| 5 counts, seeds 0-9 | C fallback 321 / 55000 = 5.8e-3; W 0; B 0; fill 0 events / 0 rows |

Round 10220, one core, timing only, counters reset before each run:

| Sampler | Seconds | fill events / rows | B fallback | C fallback |
|---|---|---|---|---|
| gibbs_rb_strat_max (old) | 10.34 | 3529 / 11050 | 2951 | 0 |
| gibbs_rb_strat_max_v2 | 1.32 | 1077 / 2669 | 3885 | 0 |

The sweep counts differ (4200 against 5500, because of the longer burn-in), so the B-fallback counts can't be compared directly.

CONFIDENCE:
- Verified by running:
  - the marginal check, with exact analytic values and the old function as a control
  - bit-identity to the old sampler at burn-in 200 on rounds with no multi-row re-draws
  - the 5 smoke checks
  - the warm-up measurement on all 300 screening seeds
  - the 10220 timing
- Why Fix A is exact: in-school candidates of an iid stream are iid cut-Gaussian draws, whatever the chunk sizes, and the stopping rule only decides how many to make. The marginal check agrees within 1.6 iid standard errors in every cell. (These z's are only a rough guide, because rows from one call are dependent.)
- The warm-up trace loop copies gibbs_rb.sample's burn-in steps in the same order. I checked this by reading the code; I did not compare the two numerically.
- Limits:
  - The grid-mass check starts at the true values with c and w frozen, so it doesn't test the warm-up.
  - The 1.5x margin covers the worst of 2930 screening chains. A rarer start that needs more than 1500 sweeps cannot be ruled out. The Lead's round 10000 (about 1000 sweeps) would fall inside it, but I did not test confirmation seeds.
- Not tested: calibration error, hit rate, ESS (Reporter's job).

PROBLEMS:
- Round 10220 still takes 1.32 s, over 1.0 s for that one round. A profile of that round shows where the time goes:
  - 0.68 s in the re-draws: 4000 calls, about 5 contains calls each, because the budget runs out at P_in of about 1%
  - 0.22 s in step B, which mostly takes its MH fallback there
  - 0.20 s in the ellipse
  Further speed would need a different re-draw scheme or a smaller budget. That is outside this task.
- On 10220, v2 still fills 2669 of 40000 rows (6.7%) with copies of the chain's b, against 11050 (27.6%) before. The Lead judged this harmless.
- My first exact reference for the marginal check, a 2-D grid, was biased by about 0.001 because cell edges cut across the split lines. I replaced it with the analytic half-plane values. The old function then also matches, which confirms that the earlier deviation came from the reference, not from the sampler.
- Load average was 3-8 during the timing runs (processes I can't see), so the seconds may be a little high. The old and v2 timings in the same run differ by 0.09 s for 1300 extra burn-in sweeps (about 0.07 ms per sweep).

NEXT:
- Reporter: bench gibbs_rb_strat_max_v2 on the screening seeds against gibbs_rb_strat_max (paired). Expect about 0.70 s per round. It accepts start and freeze_cw like the others.
- Lead: v2 is new code. gibbs_rb.py, gibbs_rb_strat.py and gibbs_rb_strat_max.py are untouched, so all earlier results remain reproducible.
