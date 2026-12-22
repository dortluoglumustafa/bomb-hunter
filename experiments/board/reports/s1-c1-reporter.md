ROLE / TASK:   Reporter, Stage 1 cycle 1. Benchmark the cycle 1 samplers (gibbs_da, gibbs_rb, mh_tuned, plus reference_long as a reference) with the unchanged bench.py on the screening seeds 0-299, after re-running the baseline in the same session.

DONE:
- experiments/stage1/results/baseline_c0.json      untouched copy of the cycle 0 baseline result
- experiments/stage1/results/baseline.json         baseline re-run (this session)
- experiments/stage1/results/gibbs_da.json
- experiments/stage1/results/gibbs_rb.json
- experiments/stage1/results/mh_tuned.json
- experiments/stage1/results/reference_long.json   reference, not a candidate (fails speed by design)
- bench.py was NOT changed (no bug found). Confirmation seeds were not touched.
- Runs were strictly one after another, each its own command, in the order baseline, gibbs_da, gibbs_rb, mh_tuned, reference_long (the last in the background, about 8 min wall time).

Baseline re-run check: all 300 per-round rows (hit, points, area, decoy mass) and all 30 diagnostic rows (ESS, R-hat, swaps, disagree) are identical to baseline_c0.json. Only timings changed: 0.535 -> 0.543 s per round, ESS/s 407 -> 401.

RESULT:

Table 1. Screening seeds 0-299, bot always digs the 90% ellipse. Rules: hit >= 85%, seconds <= 1.0. "vs baseline" is the paired mean of (points - baseline points) per seed. Diagnostics on seeds 0-29, 4 chains, spread-out starts for all samplers.

| Sampler | Hit rate ± 95% CI | Hit >= 0.85 | s/round (1 core) | <= 1.0 s | Mean points ± CI | vs baseline (paired) ± CI | Median area m² | ESS / round | ESS/s | R-hat median | R-hat > 1.05 | Swaps /1000 | Chains disagree | Decoy mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.883 ± 0.036 | PASS | 0.543 | PASS | 481.7 ± 38.2 | 0 (itself) | 3.566 | 210 (of 4000 rows) | 401 | 1.005 | 0% | 0.11 | 0% | 0.010 |
| gibbs_da | 0.900 ± 0.034 | PASS | 0.340 | PASS | 461.2 ± 33.6 | -20.5 ± 14.8 | 3.611 | 3075 (of 4000) | 9722 | 1.000 | 0% | 0.34 | 0% | 0.009 |
| gibbs_rb | 0.890 ± 0.035 | PASS | 0.256 | PASS | 453.1 ± 33.7 | -28.6 ± 13.9 | 3.707 | 5485 (of 8000 rows, 2000 sweeps) * | 24805 * | 1.000 | 0% | 0.30 ** | 0% | 0.009 |
| mh_tuned | 0.893 ± 0.035 | PASS | 0.488 | PASS | 464.9 ± 34.6 | -16.8 ± 13.1 | 3.612 | 549 (of 12000) | 1211 | 1.003 | 0% | 0.07 | 0% | 0.009 |
| reference_long (reference, not a candidate (fails speed by design)) | 0.897 ± 0.034 | PASS | 3.180 | FAIL | 457.5 ± 33.6 | -24.2 ± 13.5 | 3.665 | 31400 (of 40000) | 10295 | 1.000 | 0% | 0.31 | 0% | 0.009 |

s/round = sampler + ellipse, single process, seeds 0-19 (bench.py timing run). ESS/s = ESS per round / sampler-only seconds.

\* gibbs_rb ESS: it returns 4 rows per label draw (8000 rows from 2000 sweeps), so bench.py's ESS is per row. I checked (outside bench.py, seeds 0-7, one chain each) that the per-row Geyer ESS matches a batch-of-4 estimate that treats each sweep's 4 rows as one block (ESS of the 4-row means, rescaled by var(row)/var(block mean)): 6999 vs 6963, 6878 vs 6927, 5709 vs 5684, 5024 vs 4794, 925 vs 898, ... (within ~5%). So 5485 is a fair estimate of the number of independent b draws per round for estimating the mean of b. Per sweep that is about 2.7 per sweep, against 0.77 for gibbs_da. Read it as "effective draws per round", not as "rows behave like independent rows"; it is not one-to-one comparable with a sampler whose rows are one sweep each, and ESS for the mean says little about the 90% tail that sets the ellipse.
\** gibbs_rb swaps are per 1000 rows (= 250 sweeps), the others per 1000 sweeps/samples.

Table 2. Each sampler vs reference_long, same seeds 0-299, computed from the saved JSONs (bench.py unchanged).

| Sampler | Points vs reference (paired) ± CI | Hit rate vs reference (paired) ± CI | Median per-seed area ratio vs reference |
|---|---|---|---|
| baseline | +24.2 ± 13.5 | -0.013 ± 0.021 | 0.948 |
| gibbs_da | +3.7 ± 9.0 | +0.003 ± 0.015 | 0.992 |
| gibbs_rb | -4.4 ± 8.3 | -0.007 ± 0.013 | 0.997 |
| mh_tuned | +7.4 ± 11.2 | -0.003 ± 0.017 | 0.979 |

What it says: the reference (40000 samples, ESS ~31000) is the best available picture of the true posterior. The three candidates match it within the margin of error on points, hit rate and area, so they reproduce the posterior faithfully. The baseline beats the reference by +24 points because its ellipses are about 5% smaller on the same rounds, with 1.3 points lower coverage (not significant at n=300). That fits the Ideator's concern: the baseline's extra points come from a noisier sample set that gives a slightly too-small ellipse, not from a more precise posterior.

Ranking under the agreed rule (TEAM.md section 7: pass hit >= 85% and speed <= 1.0 s, then highest mean points, paired vs baseline):

| Rank | Sampler | Hit | Speed | Mean points | Paired vs baseline |
|---|---|---|---|---|---|
| 1 | baseline | PASS | PASS | 481.7 | - |
| 2 | mh_tuned | PASS | PASS | 464.9 | -16.8 ± 13.1 (worse, beyond margin) |
| 3 | gibbs_da | PASS | PASS | 461.2 | -20.5 ± 14.8 (worse, beyond margin) |
| 4 | gibbs_rb | PASS | PASS | 453.1 | -28.6 ± 13.9 (worse, beyond margin) |
| - | reference_long | PASS | FAIL | 457.5 | -24.2 ± 13.5 (not ranked: reference) |

No candidate beats the baseline beyond the margin of error. All three score significantly fewer points than the baseline (every paired 95% interval is entirely below 0), even though they are faster, mix far better and have hit rates closer to 90%. I do not choose a winner; that is the Lead's and the human's call, including whether the judging rule should also take the reference comparison into account.

CONFIDENCE:
- Verified: the baseline re-run is bit-identical to cycle 0 on every hit, point, area and diagnostic row, so the harness is deterministic and the paired comparisons are valid. All 300 seeds are paired (paired_rounds = 300 in every JSON); Table 2 checks that seed lists match before differencing.
- Verified: the gibbs_rb ESS reading, by the batch-of-4 check above (8 seeds, one chain each; a spot check, not a full run).
- Timing: the machine was not idle. The sandbox doesn't show other processes, but the load average was 3.8-4.5 just before each timing run (10.8 when I started; I waited for it to drop). The baseline's timing moved by only +1.5% between cycles, and each sampler's 20 timing rows were tight (e.g. gibbs_da 0.34-0.34 s, mh_tuned 0.49-0.50 s), so the speed ranking and pass/fail are safe. Absolute seconds may be a few percent high.
- Not verified: the significance of any hit-rate difference. All hit-rate intervals (±3.4-3.6 points) overlap and all contain 0.90.
- Not tested: confirmation seeds (by rule).

PROBLEMS:
- Main finding: the points metric rewards the baseline's sampling noise. Better samplers line up with the reference (points within ±10, areas within 1-3%) and so lose about 17-29 points per round against the baseline. Under the current rule, no sampler that samples the posterior more accurately can beat the baseline unless it is also noisier. Raising this with the Lead and the human; changing the rule is not my call.
- Mode diagnostics are uninformative again: chains never disagreed and decoy mass is ~0.009 for everyone. The 30-round subset shows no mode problem for any sampler, including the baseline.
- reference_long single-core time 3.18 s (the Implementer measured 3.44 s); speed FAIL, as expected.

NEXT:
- Lead / human: decide whether, for cycle 2 and Gate 1, points should be read together with the reference comparison (Table 2) and closeness of the hit rate to 0.90, as the Ideator suggested. Under the rule as written, the baseline stays first.
- Ideator: all three candidates are at most 0.49 s, with large ESS margins (gibbs_da and gibbs_rb give 15-25x the baseline's ESS/s). Points don't improve on the reference, so making the sampler even more accurate can't raise points; only a change in what is dug could, and that is fixed in Stage 1.
- Reporter files to reuse: results/reference_long.json gives the per-seed reference rows for later comparisons; the Table 2 script is in my scratchpad and is not part of the board (it only reads the JSONs).
