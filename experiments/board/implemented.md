# Implemented samplers (Implementer)

One entry per idea card. Smoke test: `.venv/bin/python experiments/stage1/smoke.py <file>`, full output in `experiments/stage1/smoke_logs/<name>.txt`.
Checks: 1 runs on seeds 0..4 (shape (n, 2), finite, inside the school); 2 deterministic (seed 0 twice); 3 grid check with c, w frozen at the true values (seed 1 official, seeds 2 and 3 extra; pass if |mass - 0.9| < 0.03); 4 seconds per round on seeds 0..9 in one process (sampler + 90% ellipse); 5 fallback counts per sweep over the seeds 0..9 runs.
Timing note: the machine's load average was about 3 during the runs (other processes I can't see), so the seconds can be a little high.

## Cycle 1

| Card | Idea | File | 1 runs | 2 determ. | 3 grid mass (seeds 1 / 2 / 3) | 4 s/round (mean, median; ellipse alone) | 5 fallbacks per sweep | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | gibbs_da: Gibbs with a source label per particle, 4000 sweeps, burn-in 200, p_mode 0.25 | `experiments/stage1/samplers/gibbs_da.py` | PASS (4000, 2) | PASS | 0.894 / 0.899 / 0.887 PASS | 0.348, 0.346; ellipse 0.024 | W 0, B 0, C 264 / 42000 = 6.3e-3 | **PASS, handed on** |
| 2 | gibbs_rb: Card 1 chain, m = 4 exact b draws per label set, 2000 kept sweeps | `experiments/stage1/samplers/gibbs_rb.py` | PASS (8000, 2) | PASS | 0.898 / 0.899 / 0.896 PASS | 0.305, 0.278; ellipse 0.055 | W 0, B 0, C 111 / 22000 = 5.0e-3, fill-with-copies 0 events / 0 rows | **PASS, handed on** |
| 3 | mh_tuned: baseline MH, step shapes learned in 3 burn-in phases then frozen, b_indep + swap, no thinning, 12000 kept | `experiments/stage1/samplers/mh_tuned.py` | PASS (12000, 2) | PASS | 0.888 / 0.892 / 0.895 PASS | 0.516, 0.520; ellipse 0.035 | none (no fallback steps) | **PASS, handed on** |
| 4 | reference_long: Card 1 with burn-in 1000, 40000 sweeps (reference only, not a candidate) | `experiments/stage1/samplers/reference_long.py` | PASS (40000, 2) | PASS | 0.901 / 0.898 / 0.897 PASS | 3.439, 3.411; ellipse 0.136 | W 0, B 0, C 2233 / 410000 = 5.4e-3 | **PASS on correctness, FAILS speed by design; handed on as reference only** |

Freeze option used in check 3: `freeze_cw=True` (cards 1, 2, 4), `moves=("b", "b_indep")` (card 3), always with `start=(true b, true c, true w)`.

## Cycle 2

Same 5 checks as cycle 1 (grid check with `freeze_cw=True`, start at the true values). Load average during the runs was about 2.2-2.5. Card 7 was timed first. No card went over the 0.85 s over-budget rule, so every card keeps its card values (no m lowered).
gibbs_rb.py got a small refactor: a `draw_fn` parameter (default: its own `draw_many_b`), and the fill step now also fills NaN rows. Its output for seeds 0-3 (default settings) and seed 1 (freeze_cw) is bit-identical to before the change (checked with np.array_equal).

| Card | Idea | File | 1 runs | 2 determ. | 3 grid mass (seeds 1 / 2 / 3) | 4 s/round (mean, median; ellipse alone) | 5 fallbacks per sweep | Status |
|---|---|---|---|---|---|---|---|---|
| 5 | gibbs_rb_wide: gibbs_rb with n_sweeps 4000, m 6 (24000 rows) | `experiments/stage1/samplers/gibbs_rb_wide.py` | PASS (24000, 2) | PASS | 0.897 / 0.895 / 0.899 PASS | 0.512, 0.514; ellipse 0.083 | W 0, B 0, C 234 / 42000 = 5.6e-3, fill 0 events / 0 rows | **PASS, handed on** (m = 6, unchanged) |
| 6 | gibbs_rb_strat: gibbs_rb chain, m draws per label set stratified (even angles, one Rayleigh band each), out-of-school rows replaced by exact cut draws; 4000 sweeps, m 6 | `experiments/stage1/samplers/gibbs_rb_strat.py` | PASS (24000, 2) | PASS | 0.895 / 0.898 / 0.897 PASS | 0.547, 0.543; ellipse 0.082 | W 0, B 0, C 246 / 42000 = 5.9e-3, fill 0 events / 0 rows | **PASS, handed on** (m = 6, unchanged) |
| 7 | gibbs_rb_strat_max: Card 6 with m 10 (40000 rows) | `experiments/stage1/samplers/gibbs_rb_strat_max.py` | PASS (40000, 2) | PASS | 0.896 / 0.895 / 0.898 PASS | 0.604, 0.591; ellipse 0.134 | W 0, B 0, C 239 / 42000 = 5.7e-3, fill 0 events / 0 rows | **PASS, handed on** (m = 10, unchanged) |

Extra check, Card 6's draw function alone (200000 rows, n0 = 12, sd = 0.722, seed 0): share of rows within R = 0.5-3 sd of m0 vs exact. With m0 = (50, 37.5), deep inside the school, the exact value is 1 - exp(-R²/2sd²). With m0 = (35, 44.6), 0.4 m from the edge, the exact value comes from 2,000,000 iid rejection draws. Largest |diff|: m 6 deep 0.0007, m 6 edge 0.0012, m 10 deep 0.0004, m 10 edge 0.0012 (iid s.e. 0.0002-0.0011). Quadrant shares match too. PASS.

## Cycle 3

Same 5 checks (check 1 includes "all finite", so no NaN rows; grid check with `freeze_cw=True`, start at the true values). Load average about 2.5-2.8 during the runs. Card 8 was timed first and re-timed once (mean 0.716 s), so the 0.85 s rule was not triggered and m stays 20.

| Card | Idea | File | 1 runs (incl. no NaN) | 2 determ. | 3 grid mass (seeds 1 / 2 / 3) | 4 s/round (mean, median; ellipse alone) | 5 fallbacks per sweep (m = 20) | Status |
|---|---|---|---|---|---|---|---|---|
| 8 | gibbs_rb_strat_xl: Card 6 with n_sweeps 4000, m 20 (80000 rows) | `experiments/stage1/samplers/gibbs_rb_strat_xl.py` | PASS (80000, 2) | PASS | 0.899 / 0.898 / 0.900 PASS | 0.710, 0.701 (re-time 0.716, 0.709); ellipse 0.237 | W 0, B 0, C 199 / 42000 = 4.7e-3, fill 0 events / 0 rows | **PASS, handed on** (m = 20, unchanged) |
| 9 | gibbs_rb_strat_lean: Card 6 with n_sweeps 2000, m 20 (40000 rows) | `experiments/stage1/samplers/gibbs_rb_strat_lean.py` | PASS (40000, 2) | PASS | 0.895 / 0.899 / 0.899 PASS | 0.381, 0.375; ellipse 0.133 | W 0, B 0, C 104 / 22000 = 4.7e-3, fill 0 events / 0 rows | **PASS, handed on** |

## Fix round

Human-approved extra round beyond the 3-cycle limit: two fixes to gibbs_rb_strat_max, found by the Lead on confirmation rounds 10220 and 10000. The old sampler files are unchanged. Load average 3-8 during my runs.

| Fix | Idea | File | 1 runs (incl. no NaN, in school) | 2 determ. | 3 grid mass (seeds 1 / 2 / 3) | 4 s/round (mean, median; ellipse alone) | 5 fallbacks per sweep (seeds 0-9) | Status |
|---|---|---|---|---|---|---|---|---|
| A + B | gibbs_rb_strat_max_v2: gibbs_rb chain, 4000 sweeps, m 10, p_mode 0.25; A: out-of-school stratified rows re-drawn from one shared iid pool in chunks of 4k, 8k, 16k ... (budget 80 candidates per outside row, as before); B: burn_in 1500 (was 200) | `experiments/stage1/samplers/gibbs_rb_strat_max_v2.py` | PASS (40000, 2) | PASS | 0.896 / 0.894 / 0.900 PASS | 0.701, 0.692 (re-time 0.697; old strat_max 0.605 in the same run); ellipse 0.133 | W 0, B 0, C 321 / 55000 = 5.8e-3, fill 0 events / 0 rows | **PASS, handed on** (≤ 0.85 s) |

Extra checks:
- Fix A marginal check (`experiments/stage1/marginal_check_v2.py 3`, log `stage1/smoke_logs/marginal_check_v2.txt`): 600000 rows per case, n0 = 12 (sd 0.722), m = 10, exact half-plane cut-Gaussian values. Largest |diff| (|z|): deep inside 0.0001 (0.25), 0.4 m inside a wall 0.0008 (1.37), centre 1.26 m outside (P_in 4.0%) 0.0008 (1.25), centre 1.63 m outside (P_in 1.2%) 0.0007 (1.56). NaN share at P_in 1.2%: new 0.147, old 0.379; at P_in 4%: new 0, old 0.037. Deep inside: bit-identical to draw_many_b_strat. PASS.
- With BURN_IN set back to 200, v2's output is bit-identical to gibbs_rb_strat_max on seeds 0-4. It differs on seed 5 (1903 out-of-school rows, so the re-draw stream differs, as expected).
- Fix B warm-up measurement (`experiments/stage1/warmup.py`, results `stage1/warmup/`): screening seeds 0-299 with 10 chains each. 7 spread seeds were skipped, leaving 2930 chains. Settle sweep: median 1, p99 28, p99.9 268, max 938 (seed 227). 4 chains settle after 200 (seeds 40, 227), 2 after 500 (40, 227), none after 1000. burn_in = 1500 ≥ 1.5 x 938.
- Round 10220, one core, timing only (`stage1/smoke_logs/time_10220.txt`): old 10.34 s (fill 3529 events / 11050 rows, B fallback 2951), v2 1.32 s (fill 1077 / 2669, B fallback 3885).
