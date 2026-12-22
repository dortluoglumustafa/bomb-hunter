ROLE / TASK:   Reporter, Stage 1 fix round. Bench gibbs_rb_strat_max_v2 (batched cut re-draws + burn-in 1500) on the screening seeds 0-299 against reference v2, paired against the existing screening results of gibbs_rb_strat_max.

DONE:
- experiments/stage1/results/gibbs_rb_strat_max_v2.json, from one run of
  `.venv/bin/python experiments/stage1/bench.py experiments/stage1/samplers/gibbs_rb_strat_max_v2.py --reference v2 --compare gibbs_rb_strat_max`
  (118 s wall time; load average 2.76 when the single-process timing run started, 5.85 at the end).
- Offline analysis of both JSONs (script in the scratchpad, not on the board). Nothing else was changed: no sampler, bench.py, ellipse.py or game file. The gibbs_rb_strat_max.json file was not re-run.
- Confirmation seeds 10000-10999 were not touched.

RESULT:

Table 1. Screening seeds 0-299 (300 rounds), reference v2. Rules: hit at 0.9 >= 0.85, s/round <= 1.0 (single-process timing run, 20 rounds).

| Sampler | Calib. error ± CI | Bias 0.5 | Bias 0.7 | Bias 0.9 | Hit 0.5 | Hit 0.7 | Hit 0.9 | Hit rule | s/round | Speed rule | Mean points ± CI (info) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gibbs_rb_strat_max_v2 | 0.00190 ± 0.00015 | −0.00121 ± 0.00029 | −0.00117 ± 0.00029 | −0.00077 ± 0.00019 | 0.550 ± 0.056 | 0.743 ± 0.049 | 0.893 ± 0.035 | PASS | 0.710 (load 2.8) | PASS | 455.8 ± 33.7 |
| gibbs_rb_strat_max | 0.00187 ± 0.00015 | −0.00110 ± 0.00029 | −0.00103 ± 0.00029 | −0.00067 ± 0.00021 | 0.547 ± 0.056 | 0.740 ± 0.050 | 0.900 ± 0.034 | PASS | 0.613 (load 4.6-10, cycle 2) | PASS | 459.0 ± 33.5 |

Table 2. Paired difference v2 − strat_max on the same 300 rounds (95% CI).

| | Difference ± CI | Beyond margin? |
|---|---|---|
| Overall calibration error | +0.00003 ± 0.00012 | No |
| p = 0.5 | +0.00008 ± 0.00018 | No |
| p = 0.7 | +0.00006 ± 0.00018 | No |
| p = 0.9 | −0.00006 ± 0.00013 | No |

- Bias differences (v2 − strat_max): −0.00011 ± 0.00021, −0.00014 ± 0.00021, −0.00010 ± 0.00016 at p = 0.5 / 0.7 / 0.9. None beyond the margin.
- Median per-round difference +0.00002; v2 is better in 49% of rounds.
- Hit at 0.9: −0.007 ± 0.009; points −3.2 ± 4.5 (information only). Neither beyond the margin.
- The paired value bench.py stored (+0.000029 ± 0.000120) matches my offline calculation.
- So yes: the difference is within the margin overall and at every p, as expected for fixes that should not change accuracy on typical rounds.

Table 3. Outlier rounds (per-round calibration error e_s).

| Sampler | e_s > 0.01 | e_s > 0.03 | Max e_s (seed) |
|---|---|---|---|
| gibbs_rb_strat_max_v2 | 0 | 0 | 0.0087 (174) |
| gibbs_rb_strat_max | 1 (seed 174) | 0 | 0.0135 (174) |

Table 4. Time tail. "Main run" = the per-round seconds bench.py stores from the 6-process pool (rough guide only, see CONFIDENCE).

| Sampler | Main-run median | Share > 2x median | Share > 5x median | Max / median (slowest seed) | Timing run (1 process, 20 rounds): mean / max |
|---|---|---|---|---|---|
| gibbs_rb_strat_max_v2 | 1.108 s | 0.0% | 0.0% | 1.5 (1.68 s, seed 221) | 0.710 / 0.778 s |
| gibbs_rb_strat_max | 1.691 s | 2.0% (6 rounds) | 0.0% | 3.2 (5.44 s, seed 66) | 0.613 / 0.677 s |

- strat_max's 5 slowest main-run rounds: 66 (5.44 s), 221 (4.70), 72 (4.24), 150 (3.79), 166 (3.73). In v2 those same rounds are no longer in the tail; v2's slowest are 221 (1.68), 164 (1.62), 237 (1.59).

Table 5. Diagnostics (30 rounds x 4 chains, spread-out starts).

| Sampler | R-hat > 1.05 | Max R-hat | Median R-hat | ESS/round | ESS/s | Swaps/1000 | Chains disagree |
|---|---|---|---|---|---|---|---|
| gibbs_rb_strat_max_v2 | 0 of 30 | 1.0011 | 1.000 | 15741 | 27162 | 0.30 | 0% |
| gibbs_rb_strat_max | 0 of 30 | 1.0004 | 1.000 | 15749 | 32835 | 0.30 | 0% |

I don't pick a winner.

CONFIDENCE:
- Verified: both JSONs have seed_set = screening, reference = v2, 300 rounds with seeds 0-299 in order; all paired numbers use the same seeds. All table numbers were recomputed from the per-round rows, and they match the bench.py summaries.
- Speed: v2's single-process mean (0.710 s) matches the Implementer's 0.70 s. The +0.10 s against strat_max fits the 1300 extra burn-in sweeps (Implementer: about 0.07 ms per sweep), but the two timings come from different runs at different loads, so the exact gap is uncertain.
- Time tail: the main-run seconds of the two samplers were measured in different runs under different machine load (v2 now, strat_max in cycle 2 at load 4.6-10), so the absolute medians can't be compared. The ratios to the median partly cancel load, and the slow strat_max rounds (66, 221, 72, 150, 166) are no longer slow in v2, which points to Fix A. I did not re-time those rounds on one core.
- Outliers: the screening set has no round like confirmation seed 10000 (no e_s > 0.03 for either sampler), so this bench cannot show whether Fix B (burn-in) removes such outliers. Seed 174, the worst round for both, is one of the 7 seeds the Implementer's warm-up study skipped (reference rows not concentrated within 3 m); I did not investigate it.
- R-hat: no diagnostic round shows a problem for either sampler; on screening this check also cannot separate them.
- Not tested: confirmation seeds (forbidden), single-core timing of round 10220 (the Implementer reports 1.32 s for v2).

PROBLEMS:
- None in the run. Load from processes I can't see rose from 2.8 to 5.9 during the 6-process part.
- The fixes target rare rounds (slow re-draws, wrong-mode starts). Screening has few such rounds, so the calibration bench shows "no change", as expected, but gives little evidence about the outlier fix itself.

NEXT:
- Lead: v2 matches strat_max in calibration (+0.00003 ± 0.00012), passes both rules (hit 0.893, 0.710 s/round) and has a much shorter time tail on screening. Its one-core cost is about 0.1 s per round more than strat_max.
- Evidence for the burn-in fix comes only from the Implementer's warm-up study and the Lead's chain re-runs (seeds 227, 40), not from this bench.
