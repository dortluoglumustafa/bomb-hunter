ROLE / TASK:   Implementer, Stage 1 cycle 3. Code Cards 8 and 9 (gibbs_rb_strat_xl, gibbs_rb_strat_lean) as thin wrappers around gibbs_rb_strat, and smoke-test them.

DONE:
- experiments/stage1/samplers/gibbs_rb_strat_xl.py    Card 8: gibbs_rb_strat.sample(n_sweeps=4000, m=20), 80000 rows
- experiments/stage1/samplers/gibbs_rb_strat_lean.py  Card 9: gibbs_rb_strat.sample(n_sweeps=2000, m=20), 40000 rows
- burn_in 200 and p_mode 0.25 come from gibbs_rb_strat's fixed values. start and freeze_cw are passed through.
- experiments/stage1/smoke_logs/gibbs_rb_strat_xl.txt, gibbs_rb_strat_lean.txt
- experiments/board/implemented.md, new "Cycle 3" section
- No other file changed. bench.py not run; confirmation seeds not touched.

RESULT:

| Sampler | Rows | 1 runs seeds 0-4, shape, no NaN, in school | 2 deterministic | 3 grid mass seed 1 / 2 / 3 | 4 s/round mean (median) | ellipse alone | 5 fallbacks (seeds 0-9) | 0.85 s rule | Status |
|---|---|---|---|---|---|---|---|---|---|
| gibbs_rb_strat_xl (timed first) | 80000 | PASS | PASS | 0.899 / 0.898 / 0.900 PASS | 0.710 (0.701); re-time 0.716 (0.709), max 0.827 | 0.237 s | C 199/42000 = 4.7e-3; W 0; B 0; fill 0 events / 0 rows | not triggered, m stays 20 | PASS |
| gibbs_rb_strat_lean | 40000 | PASS | PASS | 0.895 / 0.899 / 0.899 PASS | 0.381 (0.375) | 0.133 s | C 104/22000 = 4.7e-3; W 0; B 0; fill 0 events / 0 rows | n/a | PASS |

Fill and fallback events at m = 20: the fill-with-copies step never fired in either sampler, and neither did the W or B fallbacks. The C fallback (a valid MH step) fired in 0.47% of sweeps, as in earlier cycles.

CONFIDENCE:
- Verified by running: the 5 smoke checks on both samplers, plus a second timing run of xl to check that it stays under 0.85 s.
- Both files only call the already-checked gibbs_rb_strat.sample with new n_sweeps and m. The stratified draw function and the chain are unchanged since cycle 2 (whose marginal check passed at m = 6 and 10, though not rerun at m = 20).
- The grid check freezes c and w, so it does not test steps W, C or the swap (same limit as before).
- Not verified: calibration error, hit rate, ESS (Reporter's job).

PROBLEMS:
- xl's margin is thin. Its mean of 0.71 s is 0.14 s under the 0.85 s card rule, and the slowest round was 0.83 s. The load average was 2.5-2.8 during my runs (processes I can't see), and the ellipse alone takes 0.24 s on 80000 rows. Bench timing has run about 2% above mine, which still fits.
- The ellipse cost per row was about 3.0 µs at 80000 rows (0.237 s), in line with the Ideator's estimate of 3.3 µs.

NEXT:
- Reporter: bench gibbs_rb_strat_xl and gibbs_rb_strat_lean.
  - lean vs strat_max is the equal-rows comparison: 2000 label sets x 20 draws vs 4000 x 10.
  - xl vs strat_max tests more rows.
  - xl takes about 0.71 s per round, so expect roughly 2.5 min of bench wall time. Please time while the machine is idle.
