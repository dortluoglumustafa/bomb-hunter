ROLE / TASK:   Reporter, Stage 1 between cycles 1 and 2 (c1b). Build the reference posterior cache, extend bench.py to v2 (calibration error at p = 0.5, 0.7, 0.9, approved by the human), and rescore baseline, gibbs_da, gibbs_rb and mh_tuned on the screening seeds 0-299.

DONE:
- experiments/stage1/reference.py              builds the cache (run A = baseline MH 40000 rows, default burn-in 3000 / thin 3, rng [s,1001]; run B = reference_long Gibbs 40000 rows, rng [s,1002]; round from world.new_round(default_rng(s)) as in bench.py)
- experiments/stage1/reference/<s>.npy         s = 0..299, float32 (20000, 2): rows A[::4] then B[::4]
- experiments/stage1/reference/agreement.json  agreement summary + per-round mA, mB (per-seed rows in reference/agreement_rows/)
- experiments/stage1/bench.py                  v2 (approved change, not a bug fix). Adds m_p and hit_p per round, calibration error, bias and hit rate per p, paired calibration difference vs --compare (default baseline). Stops before any work if a reference file is missing. Docstring has the exact definitions. Everything v1 measured is unchanged.
- experiments/stage1/floor.py, results/floor.json   floor estimate (see below)
- experiments/stage1/results/v1/                copies of all v1 JSONs plus bench_v1.py, made before any rerun
- experiments/stage1/results/{baseline,gibbs_da,gibbs_rb,mh_tuned}.json   v2 results, run one at a time
- reference_long was NOT benched against the reference: it is the same algorithm and length as run B, which makes up half of the reference. results/reference_long.json is still the v1 file.
- Confirmation seeds not touched (bench v2 refuses them, since no reference exists for them).

RESULT:

Table 1. Do the two long runs agree? (300 screening rounds.) mA = share of A's (MH) rows inside B's (Gibbs) p-ellipse; mB = share of B's rows inside A's p-ellipse.

| p | mean(mA − p) ± CI | rounds with abs(mA − p) > 0.03 | mean(mB − p) ± CI | rounds with abs(mB − p) > 0.03 |
|---|---|---|---|---|
| 0.5 | +0.0005 ± 0.0014 | 4 / 300 | −0.0098 ± 0.0013 | 15 / 300 |
| 0.7 | −0.0001 ± 0.0011 | 0 / 300 | −0.0065 ± 0.0012 | 5 / 300 |
| 0.9 | −0.0003 ± 0.0007 | 0 / 300 | −0.0039 ± 0.0007 | 0 / 300 |

Every mean is within ±0.01, but mB at p = 0.5 only just is (its CI reaches −0.011), with 15 of 300 rounds off by more than 0.03. Before going on I checked what causes it, because the two possible causes mean very different things:
- Split test (scratchpad, reads the cache only). Fit A's ellipse on the first 5000 pooled A rows. It holds the same share of A's own held-out rows as of B's rows. Difference B minus A-held-out: −0.0010 ± 0.0020 (p 0.5), −0.0004 ± 0.0017 (0.7), +0.0003 ± 0.0010 (0.9). Doing the same with B's ellipse gives +0.0013, +0.0014, +0.0003 (each ± ≤ 0.0016).
- So the MH rows and the Gibbs rows describe the same posterior, within about 0.002. The mB gap comes from fitting the smallest ellipse to A's strongly autocorrelated rows: it hugs A's clumps and holds less true mass than p. Its own held-out rows show the same shortfall. This is the baseline's own calibration error showing up in the check, not a disagreement between the posteriors, so I went on to step 2. mA (B's near-independent rows fitting the ellipse) shows no bias at any p.
- The pool uses A's rows, not A's ellipses, so this effect doesn't carry into the reference.

Table 2. Bench v2, screening seeds 0-299, ranked by calibration error (lower is better). Rules: hit rate at 0.9 ≥ 0.85, speed ≤ 1.0 s. Paired differences are per-round differences of e_s (the round's mean of abs(m_p − p) over the 3 p's), 95% CI.

| Rank | Sampler | Calibration error ± CI | Paired vs baseline ± CI | Bias 0.5 | Bias 0.7 | Bias 0.9 | Hit 0.5 | Hit 0.7 | Hit 0.9 | Hit rule | s/round | Speed rule | Mean points ± CI (info) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gibbs_rb | 0.0058 ± 0.0004 | −0.0308 ± 0.0025 | −0.0024 ± 0.0010 | −0.0024 ± 0.0008 | −0.0017 ± 0.0006 | 0.540 ± 0.056 | 0.720 ± 0.051 | 0.890 ± 0.035 | PASS | 0.253 | PASS | 453.1 ± 33.7 |
| 2 | gibbs_da | 0.0075 ± 0.0005 | −0.0291 ± 0.0026 | −0.0053 ± 0.0011 | −0.0047 ± 0.0011 | −0.0035 ± 0.0007 | 0.557 ± 0.056 | 0.723 ± 0.051 | 0.900 ± 0.034 | PASS | 0.339 | PASS | 461.2 ± 33.6 |
| 3 | mh_tuned | 0.0176 ± 0.0013 | −0.0189 ± 0.0028 | −0.0176 ± 0.0024 | −0.0132 ± 0.0022 | −0.0085 ± 0.0014 | 0.517 ± 0.057 | 0.717 ± 0.051 | 0.893 ± 0.035 | PASS | 0.506 | PASS | 464.9 ± 34.6 |
| 4 | baseline | 0.0366 ± 0.0025 | 0 (itself) | −0.0429 ± 0.0041 | −0.0348 ± 0.0036 | −0.0216 ± 0.0023 | 0.487 ± 0.057 | 0.707 ± 0.052 | 0.883 ± 0.036 | PASS | 0.610 | PASS | 481.7 ± 38.2 |

Table 3. Other paired differences in calibration error (row minus column, 95% CI).

| | gibbs_da | mh_tuned | baseline |
|---|---|---|---|
| gibbs_rb | −0.0017 ± 0.0006 | −0.0119 ± 0.0012 | −0.0308 ± 0.0025 |
| gibbs_da | | −0.0102 ± 0.0013 | −0.0291 ± 0.0026 |
| mh_tuned | | | −0.0189 ± 0.0028 |

Every pairwise difference is beyond the margin of error, including gibbs_rb vs gibbs_da (−0.0017 ± 0.0006, small but clear of 0). All biases are negative: every sampler's ellipses are slightly too small, the baseline's most (its 50% ellipse truly holds about 46%, its 90% ellipse about 88%).

Table 4. Floor: what a near-perfect sampler would score. Measured, not argued: floor.py draws a third independent reference_long run per seed (rng [s,1003], ESS ~31000 of 40000), keeps n evenly spaced rows (close to independent draws) and scores them exactly as bench.py does against the same cached reference. So the floor includes finite samples, the ellipse fit's slight overfit and the reference's own noise.

| Rows (n) | Floor calibration error ± CI | Bias 0.5 / 0.7 / 0.9 | gibbs_rb minus floor | gibbs_da minus floor | mh_tuned minus floor | baseline minus floor |
|---|---|---|---|---|---|---|
| 4000 (baseline's output size) | 0.0071 ± 0.0005 | −0.0043 / −0.0031 / −0.0029 | −0.0013 ± 0.0005 | +0.0004 ± 0.0006 | +0.0106 ± 0.0013 | +0.0295 ± 0.0026 |
| 8000 (gibbs_rb's output size) | 0.0056 ± 0.0004 | −0.0019 / −0.0017 / −0.0016 | +0.0001 ± 0.0005 | +0.0018 ± 0.0006 | +0.0120 ± 0.0013 | +0.0309 ± 0.0026 |

What the floor says: gibbs_rb (8000 rows) is at the floor for 8000 independent draws, and gibbs_da (4000 rows) is at the floor for 4000. Neither can get better by mixing better at its current output size. They could only get lower by returning more (near-)independent rows, and the floor falls slowly with n (0.0071 → 0.0056 when n doubles). mh_tuned has about 0.011 of room and the baseline about 0.030.

I don't pick a winner.

CONFIDENCE:
- Verified: for all four samplers, every per-round v1 field (seed, hit, points, area, decoy mass) and every diagnostic row (ESS, R-hat, swaps, disagree) in the v2 JSON is identical to results/v1/. In every round hit_0.9 equals hit, so the dug ellipse is the one scored. All paired comparisons use 300 matched seeds.
- Verified: the reference halves agree (Table 1 and the split test). Neutrality check (scratchpad, not part of bench): I scored each sampler against the MH half and the Gibbs half of the reference separately. Signed biases are the same on both halves within about 0.001 (gibbs_rb −0.0019/−0.0021/−0.0017 vs MH half, −0.0029/−0.0027/−0.0017 vs Gibbs half; baseline −0.042/−0.034/−0.022 vs −0.043/−0.036/−0.022). So the reference doesn't favour the Gibbs samplers through a shared bias. Absolute errors are higher against the MH half for everyone near the floor (gibbs_rb 0.0083 vs 0.0054) because that half has fewer effective samples, so it is the noisier yardstick. This is why both halves are pooled.
- Verified: bench v2 exits with a clear message, before doing any work, when reference files are missing (tested with --seeds confirmation: "missing reference files for 1000 seeds").
- Timing: the load average was 4-8 during the bench runs (from the floor run just before, and from processes the sandbox can't see). The baseline timed 0.610 s against 0.543 s in cycle 1; the others are within 1% of cycle 1. All are well under 1.0 s, so the pass/fail results are safe, but absolute seconds may be high by up to about 10%.
- Not tested: confirmation seeds (by rule, and no reference exists for them yet). The difference between gibbs_rb and gibbs_da is clear but within about 0.002 of the size of the noise in the reference (the split-test tolerance). Read it as "both at their floors", not as a large quality gap.

PROBLEMS:
- Agreement check: mB at p = 0.5 is borderline (−0.0098 ± 0.0013, 15/300 rounds off by more than 0.03). I traced it to ellipse overfitting on autocorrelated MH rows (split test above), not to a posterior disagreement. If the Lead or the human read the rule strictly, this is the flag to look at.
- Calibration error has a floor that depends on how many rows a sampler returns. A sampler that returns more near-independent rows gets a lower floor. That is a real accuracy gain (a better-sized ellipse), but it means comparisons between samplers with different output sizes partly measure output size. gibbs_rb returns 8000 rows, the others 4000.
- To run bench v2 on the confirmation seeds at Gate 1, the reference must be built for them (about 25 min on 6 cores for 1000 seeds, at about 8.5 s per round). reference.py accepts only screening seeds as written. Extending it is a one-line change that needs the Lead's OK.
- pkill doesn't work in the sandbox. A scratch script that crashed (missing `if __name__` guard) exited on its own, and no results came from it.

NEXT:
- Ideator: gibbs_rb and gibbs_da already sit at the measured floor for their output sizes (Table 4). There is little left to gain from better mixing. Gains can only come from more effective rows per round within 1.0 s (for example more sweeps, or more Rao-Blackwellised rows per sweep), where the floor drops slowly (0.0071 at 4000 rows, 0.0056 at 8000). Any new sampler must beat gibbs_rb by more than about 0.0006 (the CI of a paired difference at this level) to count.
- Lead: bench v2 command for new samplers: `.venv/bin/python experiments/stage1/bench.py experiments/stage1/samplers/<name>.py --compare gibbs_rb` (or keep the default baseline). For Gate 1, a confirmation-seed reference must be built first (see PROBLEMS).
