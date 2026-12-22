ROLE / TASK:   Reporter, Stage 1 cycle 3. Benchmark gibbs_rb_strat_xl (Card 8) and gibbs_rb_strat_lean (Card 9) against reference v2 on the screening seeds 0-299, then rank all 9 samplers.

DONE:
- experiments/stage1/results/gibbs_rb_strat_xl.json
- experiments/stage1/results/gibbs_rb_strat_lean.json
- Both were run one at a time with the Lead's exact commands (`--reference v2 --compare gibbs_rb_strat_max`), xl first.
- bench.py, the references and the floors were not changed. The other 7 results are the cycle 2 files, unchanged.
- No confirmation reference was built and no confirmation seeds were touched.

RESULT:

Table 1. All 9 samplers against reference v2, screening seeds 0-299, ranked by calibration error (lower is better).
- Rules: hit rate at 0.9 ≥ 0.85, seconds per round ≤ 1.0.
- Paired differences are per-round differences of e_s, with 95% CIs.
- "Minus floor" uses floor v2 at the sampler's own row count. There is no 80000-row floor, so xl shows n/a.

| Rank | Sampler | Rows | Calib. error ± CI | Paired vs gibbs_rb_strat_max ± CI | Bias 0.5 | Bias 0.7 | Bias 0.9 | Hit 0.5 | Hit 0.7 | Hit 0.9 | Hit rule | s/round | Speed rule | Error minus floor ± CI | Mean points ± CI (info) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gibbs_rb_strat_xl | 80000 | 0.0017 ± 0.0002 | −0.0002 ± 0.0002 | −0.0007 ± 0.0003 | −0.0007 ± 0.0003 | −0.0005 ± 0.0002 | 0.533 ± 0.056 | 0.747 ± 0.049 | 0.897 ± 0.034 | PASS | 0.719 | PASS | n/a | 454.5 ± 33.4 |
| 2 | gibbs_rb_strat_max | 40000 | 0.0019 ± 0.0001 | 0 (itself) | −0.0011 ± 0.0003 | −0.0010 ± 0.0003 | −0.0007 ± 0.0002 | 0.547 ± 0.056 | 0.740 ± 0.050 | 0.900 ± 0.034 | PASS | 0.613 | PASS | −0.0002 ± 0.0002 | 459.0 ± 33.5 |
| 3 | gibbs_rb_strat_lean | 40000 | 0.0022 ± 0.0002 | +0.0003 ± 0.0002 | −0.0011 ± 0.0004 | −0.0011 ± 0.0004 | −0.0009 ± 0.0003 | 0.543 ± 0.056 | 0.743 ± 0.049 | 0.903 ± 0.033 | PASS | 0.377 | PASS | +0.0001 ± 0.0002 | 460.1 ± 33.4 |
| 4 | gibbs_rb_strat | 24000 | 0.0022 ± 0.0002 | +0.0004 ± 0.0002 | −0.0015 ± 0.0003 | −0.0015 ± 0.0003 | −0.0009 ± 0.0002 | 0.550 ± 0.056 | 0.737 ± 0.050 | 0.893 ± 0.035 | PASS | 0.560 | PASS | −0.0004 ± 0.0002 | 454.1 ± 33.6 |
| 5 | gibbs_rb_wide | 24000 | 0.0029 ± 0.0002 | +0.0010 ± 0.0002 | −0.0015 ± 0.0004 | −0.0012 ± 0.0004 | −0.0010 ± 0.0003 | 0.543 ± 0.056 | 0.740 ± 0.050 | 0.907 ± 0.033 | PASS | 0.524 | PASS | +0.0003 ± 0.0002 | 462.1 ± 33.3 |
| 6 | gibbs_rb | 8000 | 0.0047 ± 0.0003 | +0.0028 ± 0.0004 | −0.0033 ± 0.0007 | −0.0032 ± 0.0006 | −0.0021 ± 0.0005 | 0.540 ± 0.056 | 0.720 ± 0.051 | 0.890 ± 0.035 | PASS | 0.258 | PASS | +0.0001 ± 0.0004 | 453.1 ± 33.7 |
| 7 | gibbs_da | 4000 | 0.0070 ± 0.0005 | +0.0051 ± 0.0005 | −0.0064 ± 0.0010 | −0.0054 ± 0.0009 | −0.0038 ± 0.0006 | 0.557 ± 0.056 | 0.723 ± 0.051 | 0.900 ± 0.034 | PASS | 0.366 | PASS | +0.0005 ± 0.0007 | 461.2 ± 33.6 |
| 8 | mh_tuned | 4000 | 0.0177 ± 0.0012 | +0.0158 ± 0.0012 | −0.0183 ± 0.0023 | −0.0140 ± 0.0021 | −0.0089 ± 0.0014 | 0.517 ± 0.057 | 0.717 ± 0.051 | 0.893 ± 0.035 | PASS | 0.483 | PASS | +0.0112 ± 0.0013 | 464.9 ± 34.6 |
| 9 | baseline | 4000 | 0.0369 ± 0.0026 | +0.0350 ± 0.0026 | −0.0437 ± 0.0041 | −0.0358 ± 0.0036 | −0.0219 ± 0.0023 | 0.487 ± 0.057 | 0.707 ± 0.052 | 0.883 ± 0.036 | PASS | 0.529 | PASS | +0.0303 ± 0.0026 | 481.7 ± 38.2 |

All 9 pass both rules. lean and gibbs_rb_strat both round to 0.0022; their paired difference is in Table 2.

Table 2. Paired differences in calibration error (5 decimals, so the borderline cases are visible). The bias difference is mean(m_p, row) − mean(m_p, column); positive means the row's ellipses hold more mass, i.e. are less too small.

| Comparison | Overall ± CI (interval) | p = 0.5 | p = 0.7 | p = 0.9 | Bias diff 0.5 / 0.7 / 0.9 | Beyond margin? |
|---|---|---|---|---|---|---|
| xl − strat_max | −0.00018 ± 0.00016 (−0.00035 to −0.00002) | −0.00020 ± 0.00022 | −0.00016 ± 0.00023 | −0.00019 ± 0.00015 | +0.00037 / +0.00030 / +0.00014 (each ± 0.0002-0.0003) | Overall: yes, barely. Per p: only at 0.9 |
| lean − strat_max | +0.00031 ± 0.00021 (+0.00010 to +0.00052) | +0.00030 ± 0.00027 | +0.00031 ± 0.00028 | +0.00033 ± 0.00020 | −0.00004 / −0.00006 / −0.00025 | Overall: yes, lean is worse. Per p: yes at each p, but 0.5 and 0.7 only just |
| lean − gibbs_rb_strat (40000 vs 24000 rows) | −0.00006 ± 0.00022 (−0.00027 to +0.00016) | −0.00005 ± 0.00028 | −0.00011 ± 0.00030 | −0.00001 ± 0.00022 | +0.00033 / +0.00037 / +0.00001 | No |
| xl − lean (for information) | −0.00049 ± 0.00015 | −0.00050 ± 0.00019 | −0.00046 ± 0.00019 | −0.00052 ± 0.00016 | +0.00041 / +0.00036 / +0.00039 | Yes |

What these say:
- **xl** (twice the rows of strat_max from the same 4000 label sets) is better than strat_max by 0.00018. The 95% interval only just excludes 0: its upper end is −0.00002.
- **lean** (strat_max's 40000 rows from half as many label sets) is worse than strat_max by 0.00031. At equal rows, fewer label sets cost accuracy.
- **lean vs gibbs_rb_strat:** lean's extra rows (40000 vs 24000, but from 2000 instead of 4000 label sets) give no measurable gain.
- **Bias:** xl's ellipses are the least too small of all samplers (biases −0.0007 / −0.0007 / −0.0005).

Stop-early rule (TEAM.md §4: the cycle produces no sampler whose calibration error beats the best so far beyond the margin of error):
- **lean** does not beat strat_max; it is worse beyond the margin.
- **xl** beats strat_max beyond the margin by the letter of the rule: −0.00018 ± 0.00016, interval −0.00035 to −0.00002.
  - This is the narrowest possible pass. The gain is 0.0002, about 9% of strat_max's error.
  - Only one of the three per-p differences (0.9) is beyond the margin on its own.
  - The gain is below the threshold of about 0.0002 that I gave in the c2 NEXT section as the paired CI at this level.
- So under the written rule, cycle 3 did produce a sampler that beats the best so far, and the stop-early condition is not met.
- Cycle 3 is the last allowed cycle anyway (at most 3 cycles), so Stage 1 goes to Gate 1 either way.
- Whether a 0.0002 gain is worth +0.11 s per round is the Lead's and the human's call. I don't pick a winner.

CONFIDENCE:
- **Timing.**
  - xl: 0.719 s mean, slowest round 0.824 s, fastest 0.634 s, sampler alone 0.478 s (20-round single-process timing run). The load average was 1.94 when the run started; the timing run comes first and lasts about 15 s, so the machine was close to idle. It rose to 6.07 by the end of the 6-process main run. The Implementer reported 0.71 s mean and 0.83 s max, which agrees.
  - lean: 0.377 s mean, max 0.445 s, at load 3.97 at the start.
  - Both pass the 1.0 s rule. xl has the least margin of all samplers, 0.18 s on its slowest round.
- **Pairing.** All paired numbers use the same 300 seeds. Both new JSONs record reference = v2, and their paired difference vs strat_max is stored in the JSON. That stored value (computed by bench.py) matches my offline value.
- **Reference noise.** G's per-round noise (0.0011-0.0018) is larger than these differences, but it is shared by all samplers on the same round and mostly cancels in the pairing. As errors approach that noise level, the measured abs(m − p) is compressed towards it, so the true gain of xl may be a little larger than measured, not smaller.
- **Not tested:** confirmation seeds (by instruction). There is no floor at 80000 rows, so I can't say how close xl is to an independent-rows floor at its size.

PROBLEMS:
- None in the runs.
- The xl result is a borderline call under the stop-early rule (see above).
- Within-chain ESS for xl (15732) is inflated by the negative correlation within a sweep, as before. Treat it as information only.

NEXT:
- **Lead / human (Gate 1):**
  - By calibration error the top three are xl (0.0017), strat_max (0.0019), then lean and gibbs_rb_strat (both 0.0022). xl vs strat_max is significant only by a hair.
  - TEAM.md says the top 2 go to the confirmation seeds. With 1000 rounds the paired CI shrinks by about 1.8x (sqrt(1000/300)), to about ±0.00009, which would settle xl vs strat_max.
  - That needs the confirmation reference (G: about 3 s per seed on 6 cores, so about 10 min for 1000 seeds, plus about 20 s per seed if the MH check is wanted). I'll build it when asked.
- **Bench command at Gate 1 (once that reference exists):** `.venv/bin/python experiments/stage1/bench.py <sampler> --seeds confirmation --reference v2`. reference_v2.py must first be allowed to take confirmation seeds.
