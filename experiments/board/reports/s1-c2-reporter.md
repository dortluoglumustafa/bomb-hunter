ROLE / TASK:   Reporter, Stage 1 cycle 2. Build a stronger reference (v2), re-measure the floor against it, add `--reference` to bench.py and benchmark all 7 samplers against reference v2 on the screening seeds 0-299.

DONE:
- experiments/stage1/reference_v2.py: builds G and M, runs the agreement check and the noise check.
- experiments/stage1/reference_v2/<s>.npy (s = 0..299): scoring set G, 100000 rows, float32, from gibbs_rb.sample(pts, default_rng([s, 2001]), n_sweeps=25000, m=4, burn_in=1000).
- experiments/stage1/reference_v2/check/<s>.npy: check run M, 100000 rows, float32. It is every 2nd row of inference.metropolis_hastings(pts, default_rng([s, 2002]), n_samples=200000), with the default burn-in 3000 and thin 3.
- experiments/stage1/reference_v2/agreement.json: the summary plus the per-round mM, mA, h1 and h2 (per-seed files in reference_v2/agreement_rows/).
- experiments/stage1/floor.py: extended with modes `v2 <lo> <hi>` and `v2-summary`; v1 mode unchanged. results/floor.json (v1) is untouched. New: results/floor_v2.json, plus per-seed rows in results/floor_v2_rows/.
- experiments/stage1/bench.py: new `--reference v1|v2` option, default v1, so old commands work as before.
  - The summary stores "reference".
  - A paired difference is only computed against a results file scored with the same reference. Old files with no key count as v1.
  - Docstring updated. Metric definitions unchanged.
- experiments/stage1/results/ref_v1/: the four v2-bench-on-reference-v1 JSONs from c1b (baseline, gibbs_da, gibbs_rb, mh_tuned), moved there before rerunning. results/v1/ (the bench v1 files) is untouched.
- experiments/stage1/results/<name>.json, scored against reference v2 for all 7 samplers. Run one at a time in the order given, each with `--reference v2 --compare gibbs_rb`.
- reference/ (v1) is untouched. Confirmation seeds were not touched.

RESULT:

(a) Agreement check v2 (300 rounds). The ellipses are fitted on G only. mM = share of M's rows inside min_area_ellipse(G, p). mA = the same with the v1 MH rows (reference/<s>.npy rows 0-9999), shown for continuity.

| p | mean(mM − p) ± CI | rounds with abs(mM − p) > 0.02 | max abs | mean(mA − p) ± CI (v1 MH half) | rounds with abs(mA − p) > 0.02 |
|---|---|---|---|---|---|
| 0.5 | −0.0005 ± 0.0006 | 1 / 300 | 0.021 | +0.0011 ± 0.0014 | 36 / 300 |
| 0.7 | −0.0004 ± 0.0006 | 0 / 300 | 0.018 | +0.0007 ± 0.0011 | 15 / 300 |
| 0.9 | −0.0002 ± 0.0003 | 0 / 300 | 0.009 | +0.0001 ± 0.0007 | 1 / 300 |

- **Rule** (STOP if any mean is outside ±0.002 beyond its CI): passed with a wide margin. Every mM mean is within ±0.0005, and its CI contains 0.
- An independent 200000-sample MH run sees the same mass in G's ellipses as G does, to within about 0.001. A bias shared by the Gibbs family larger than about 0.001 is ruled out.
- The v1 MH half agrees too. Its many rounds above 0.02 are just its own noise: 10000 autocorrelated rows.

(b) G's own noise per round. Method: region = min_area_ellipse(M, p), which does not depend on G. h1 and h2 are the shares of G's first and second 50000 rows inside that region, and SE(G) ≈ sd(h1 − h2) / 2.

| p | mean abs(h1 − h2) | SE of G's share per round |
|---|---|---|
| 0.5 | 0.0028 | 0.0018 |
| 0.7 | 0.0027 | 0.0017 |
| 0.9 | 0.0017 | 0.0011 |

- Cross-check from ESS: gibbs_rb gives about 2.7 ESS per sweep (cycle 1), so G has about 68000 effective rows. sqrt(0.25 / 68000) = 0.0019 at p = 0.5, which agrees.
- The v1 reference had roughly ±0.004 at p = 0.5, so v2 roughly halves the yardstick noise.
- This noise is shared by every sampler on the same round. It cancels in the signed bias but adds a little to each abs(m − p).

(c) Floor v2. The third run is gibbs_rb with default_rng([s, 2003]), 80000 sweeps, m = 1 (one row per sweep), burn-in 1000. From it, n evenly spaced rows are taken over the whole run (rows [::80000 // n][:n]) and scored against reference v2 exactly as bench.py does. At n = 40000 that is every 2nd sweep, so those rows are close to, but not fully, independent.

| Rows n | Floor calibration error ± CI | Bias 0.5 / 0.7 / 0.9 | Paired vs previous size ± CI |
|---|---|---|---|
| 4000 | 0.0065 ± 0.0004 | −0.0055 / −0.0046 / −0.0031 | n/a |
| 8000 | 0.0046 ± 0.0003 | −0.0034 / −0.0031 / −0.0020 | −0.0019 ± 0.0004 vs 4000 |
| 24000 | 0.0026 ± 0.0002 | −0.0015 / −0.0014 / −0.0008 | −0.0020 ± 0.0003 vs 8000 |
| 40000 | 0.0021 ± 0.0001 | −0.0010 / −0.0010 / −0.0006 | −0.0005 ± 0.0002 vs 24000 |

Against the stronger reference, 24000 rows are measurably better than 8000 (−0.0020 ± 0.0003), and 40000 are a little better than 24000 (−0.0005 ± 0.0002). All differences are beyond the margin of error. The floor is flattening at 40000, where reference noise and the leftover small-ellipse bias take over.

(d) All 7 samplers against reference v2, screening seeds 0-299, ranked by calibration error (lower is better).
- Rules: hit rate at 0.9 ≥ 0.85; seconds per round ≤ 1.0.
- "Paired vs gibbs_rb" and "minus floor" are per-round paired differences of e_s, with 95% CIs.
- "Minus floor" uses floor v2 at the sampler's own row count.

| Rank | Sampler | Rows | Calib. error ± CI | Paired vs gibbs_rb ± CI | Bias 0.5 | Bias 0.7 | Bias 0.9 | Hit 0.5 | Hit 0.7 | Hit 0.9 | Hit rule | s/round | Speed rule | Error minus floor (own rows) ± CI | Mean points ± CI (info) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gibbs_rb_strat_max | 40000 | 0.0019 ± 0.0001 | −0.0028 ± 0.0004 | −0.0011 ± 0.0003 | −0.0010 ± 0.0003 | −0.0007 ± 0.0002 | 0.547 ± 0.056 | 0.740 ± 0.050 | 0.900 ± 0.034 | PASS | 0.613 | PASS | −0.0002 ± 0.0002 | 459.0 ± 33.5 |
| 2 | gibbs_rb_strat | 24000 | 0.0022 ± 0.0002 | −0.0025 ± 0.0003 | −0.0015 ± 0.0003 | −0.0015 ± 0.0003 | −0.0009 ± 0.0002 | 0.550 ± 0.056 | 0.737 ± 0.050 | 0.893 ± 0.035 | PASS | 0.560 | PASS | −0.0004 ± 0.0002 | 454.1 ± 33.6 |
| 3 | gibbs_rb_wide | 24000 | 0.0029 ± 0.0002 | −0.0018 ± 0.0004 | −0.0015 ± 0.0004 | −0.0012 ± 0.0004 | −0.0010 ± 0.0003 | 0.543 ± 0.056 | 0.740 ± 0.050 | 0.907 ± 0.033 | PASS | 0.524 | PASS | +0.0003 ± 0.0002 | 462.1 ± 33.3 |
| 4 | gibbs_rb | 8000 | 0.0047 ± 0.0003 | 0 (itself) | −0.0033 ± 0.0007 | −0.0032 ± 0.0006 | −0.0021 ± 0.0005 | 0.540 ± 0.056 | 0.720 ± 0.051 | 0.890 ± 0.035 | PASS | 0.258 | PASS | +0.0001 ± 0.0004 | 453.1 ± 33.7 |
| 5 | gibbs_da | 4000 | 0.0070 ± 0.0005 | +0.0023 ± 0.0006 | −0.0064 ± 0.0010 | −0.0054 ± 0.0009 | −0.0038 ± 0.0006 | 0.557 ± 0.056 | 0.723 ± 0.051 | 0.900 ± 0.034 | PASS | 0.366 | PASS | +0.0005 ± 0.0007 | 461.2 ± 33.6 |
| 6 | mh_tuned | 4000 | 0.0177 ± 0.0012 | +0.0130 ± 0.0013 | −0.0183 ± 0.0023 | −0.0140 ± 0.0021 | −0.0089 ± 0.0014 | 0.517 ± 0.057 | 0.717 ± 0.051 | 0.893 ± 0.035 | PASS | 0.483 | PASS | +0.0112 ± 0.0013 | 464.9 ± 34.6 |
| 7 | baseline | 4000 | 0.0369 ± 0.0026 | +0.0322 ± 0.0026 | −0.0437 ± 0.0041 | −0.0358 ± 0.0036 | −0.0219 ± 0.0023 | 0.487 ± 0.057 | 0.707 ± 0.052 | 0.883 ± 0.036 | PASS | 0.529 | PASS | +0.0303 ± 0.0026 | 481.7 ± 38.2 |

- All 7 pass both rules.
- **Every adjacent pair in the ranking differs beyond the margin of error.** The smallest gap is strat_max vs strat: −0.0004 ± 0.0002. The full pairwise matrix is in the CONFIDENCE section.
- **Compared with reference v1:** gibbs_rb went from 0.0058 to 0.0047 and gibbs_da from 0.0075 to 0.0070. The baseline (0.0366 → 0.0369) and mh_tuned (0.0176 → 0.0177) barely moved. The stronger reference mainly sharpens the low end, as intended.
- **The stratified samplers sit below the floor at their row count:**
  - gibbs_rb_strat is at −0.0004 ± 0.0002 (beyond the margin) and gibbs_rb_strat_max at −0.0002 ± 0.0002 (borderline).
  - The floor is built from near-independent rows. Stratified rows are negatively correlated by design, so they can beat independent rows of the same count.
  - Read the floor as the independent-rows benchmark, not as a hard limit.
- The other samplers sit at their floors (gibbs_rb, gibbs_da) or above them (gibbs_rb_wide +0.0003 ± 0.0002; mh_tuned and baseline far above).

(e) Stratification at equal rows: gibbs_rb_strat minus gibbs_rb_wide = **−0.0007 ± 0.0002**, beyond the margin of error. Per p: −0.0009 ± 0.0003 (0.5), −0.0007 ± 0.0003 (0.7), −0.0003 ± 0.0002 (0.9).

(f) More rows with stratification: gibbs_rb_strat_max minus gibbs_rb_strat = **−0.0004 ± 0.0002**, beyond the margin of error, but only just. Per p: −0.0003 ± 0.0002, −0.0004 ± 0.0003, −0.0003 ± 0.0002. The price is +0.05 s per round (0.613 vs 0.560).

I don't pick a winner.

CONFIDENCE:
- **Rows unchanged (verified).** For baseline, gibbs_da, gibbs_rb and mh_tuned, every per-round field (seed, hit, points, area, decoy mass, hit_0.5, hit_0.7, hit_0.9) and every diagnostic row (ESS, R-hat, swaps, disagree) is identical to the ref_v1 runs. That also confirms that the Implementer's refactor of gibbs_rb left its output unchanged. All paired comparisons use 300 matched seeds, and all 7 JSONs record reference = v2.
- **Reference v2 (verified).** It agrees with an independent long MH run (table a). Its noise is measured two ways, which agree (table b).
- **Full pairwise matrix** (row minus column, 95% CI):

  | | strat | wide | rb | da | mh_tuned | baseline |
  |---|---|---|---|---|---|---|
  | strat_max | −0.0004 ± 0.0002 | −0.0010 ± 0.0002 | −0.0028 ± 0.0004 | −0.0051 ± 0.0005 | −0.0158 ± 0.0012 | −0.0350 ± 0.0026 |
  | strat | | −0.0007 ± 0.0002 | −0.0025 ± 0.0003 | −0.0048 ± 0.0005 | −0.0155 ± 0.0012 | −0.0347 ± 0.0026 |
  | wide | | | −0.0018 ± 0.0004 | −0.0041 ± 0.0005 | −0.0148 ± 0.0012 | −0.0340 ± 0.0026 |
  | rb | | | | −0.0023 ± 0.0006 | −0.0130 ± 0.0013 | −0.0322 ± 0.0026 |
  | da | | | | | −0.0107 ± 0.0013 | −0.0299 ± 0.0027 |
  | mh_tuned | | | | | | −0.0192 ± 0.0028 |

  Every entry is beyond the margin of error.
- **Size of the top differences.** The top differences (0.0004-0.0010) are smaller than G's per-round noise (0.0011-0.0018). They are still resolved, because G's noise is the same for every sampler on a round and largely cancels in the pairing.
- **Shared-bias risk.** The top four samplers are in the same Gibbs family as G. A bias that family shares would mostly cancel in the paired comparison, and the agreement check bounds it at about 0.001 anyway.
- **Timing.** The load average was 4.6-10 during the runs, from processes I can't see. gibbs_rb_strat_max measured 0.613 s (Implementer: 0.604 s), and every sampler has at least 0.38 s of margin, so speed pass/fail is safe. Absolute seconds may be a few percent high.
- **Not tested:** confirmation seeds, by rule. No v2 reference exists for them.
- **Not tested:** whether the min-area search fits to the stratified pattern (the Ideator's Card 6 risk) is not tested directly. If it did, m would fall below p, but the stratified samplers show the smallest biases of all. So no sign of it.
- **Not tested:** fill-fallback counts for the cycle 2 samplers in the bench run (bench doesn't record them; the Implementer saw 0 on seeds 0-9).

PROBLEMS:
- **Machine load.** Load from other processes (load average up to about 15) made the MH check run take about 45 min instead of about 17. I ran it in 5 chunks, each under 10 min. Nothing failed.
- **The floor depends on row count, and stratification beats it.** "Error minus floor" is therefore a relative guide, not a bound.
- **ESS for the stratified and wide samplers** (13505-15749 per round) is within-chain ESS. As the Ideator warned, negative correlation within a sweep inflates it. Treat it as information only.
- **Gate 1 needs a new reference.** It must be built for the confirmation seeds first. That is about 3 s per seed for G, and about 20 s per seed for M if the MH check is wanted. reference_v2.py accepts only screening seeds as written; extending it needs the Lead's OK.

NEXT:
- **Lead / Ideator:**
  - Against reference v2, more rows still help: 8000 → 24000 rows is −0.0020, and 24000 → 40000 is −0.0005 on the floor.
  - Stratification helps at equal rows (−0.0007 ± 0.0002).
  - The leader, gibbs_rb_strat_max, is at 0.0019, about 0.0002 below the 40000-row independent floor (0.0021).
  - The remaining room is small. Any new sampler must beat gibbs_rb_strat_max by more than about 0.0002 (the CI of a paired difference at this level) to count. Above 40000 rows, reference noise and the small leftover negative bias (about −0.001) dominate.
- **Bench command for new samplers:** `.venv/bin/python experiments/stage1/bench.py experiments/stage1/samplers/<name>.py --reference v2 --compare gibbs_rb_strat_max`
