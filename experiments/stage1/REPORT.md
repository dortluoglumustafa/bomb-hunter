# Stage 1 report: the MCMC sampler (Gate 1)

Lead, 2026-12-21. Every number below was recomputed by the Lead from the result JSONs. One round of each leading sampler was re-run and re-scored with the Lead's own code, and it matched exactly.

## Question
Does a "p% ellipse" really hold p% of the bomb's posterior? The bot always digs the 90% ellipse, and the scoring is unchanged.
- **Main metric:** calibration error = mean |m_p − p| over p = 0.5, 0.7 and 0.9. Here m_p is the share of the reference posterior inside the sampler's p-ellipse. Lower is better.
- **Pass rules:** hit rate at 90% ≥ 85%; ≤ 1.0 s per round (on one core).

## Result on the screening seeds 0-299 (reference v2)

![calibration error and time](report.png)

| Sampler | Samples | Calibration error | Hit at 90% | s/round |
|---|---|---|---|---|
| gibbs_rb_strat_xl | 80000 | 0.0017 ± 0.0002 | 89.7% | 0.72 |
| gibbs_rb_strat_max | 40000 | 0.0019 ± 0.0001 | 90.0% | 0.61 |
| gibbs_rb_strat_lean | 40000 | 0.0022 ± 0.0002 | 90.3% | 0.38 |
| gibbs_rb_strat | 24000 | 0.0022 ± 0.0002 | 89.3% | 0.56 |
| gibbs_rb_wide | 24000 | 0.0029 ± 0.0002 | 90.7% | 0.52 |
| gibbs_rb | 8000 | 0.0047 ± 0.0003 | 89.0% | 0.26 |
| gibbs_da | 4000 | 0.0070 ± 0.0005 | 90.0% | 0.37 |
| mh_tuned | 4000 | 0.0177 ± 0.0012 | 89.3% | 0.48 |
| **baseline (current game)** | 4000 | **0.0369 ± 0.0026** | 88.3% | 0.53 |

- All 9 samplers pass both rules.
- The current sampler's ellipses are too small: its "50%" ellipse really holds about 45.6%, and its "90%" about 87.8%.
- The best samplers are 20 times closer to the true probability.

What helped, in order:
1. **Gibbs sampling with a source label per particle** instead of Metropolis-Hastings.
2. **Several bomb draws per label set.**
3. **Spreading those draws evenly (stratified).** This gains −0.0007 at an equal sample count.
4. **More samples.** By 40000 the gain is flattening.

## Confirmation on fresh seeds 10000-10999 (1000 rounds, one run each)

| Sampler | Calibration error | Hit at 90% | s/round (single-core timing run) |
|---|---|---|---|
| gibbs_rb_strat_xl | 0.0018 ± 0.0002 | 90.7% | 0.95 |
| gibbs_rb_strat_max | 0.0023 ± 0.0004 | 90.5% | 0.72 |

- **xl − strat_max = −0.00049 ± 0.00026**, beyond the margin. It also holds at each p, and without the outlier round.
- So the screening result repeats.
- Both timing means are inflated by 2 slow rounds out of 20 and by machine load. Without those two rounds: xl 0.74 s, strat_max 0.61 s.

## Caveats found and diagnosed by the Lead

**1. Rare slow rounds.** Some rounds take far longer than usual, up to about 10 s for strat_max on one core (round 10220).
- **Root cause:** the bomb's posterior sits against the school wall. Most of the Gaussian draws for the bomb land outside the school, and each one is re-drawn one point at a time (`draw_one_cut` → `school.contains`). That took 9 of 10 s.
- **How often:** about 2-4% of rounds take more than twice the median, and about 0.1-0.3% take more than 5 times.
- The current game sampler has no such tail.
- **Fix (not yet done):** draw the replacement points in one batch. The result stays exact and only the speed changes.
- The "fill with copies" step fires on such rounds. I checked: it repeats a correct draw, so it adds no bias. The reference agrees with an independent long MH run on that round to within 0.005.

**2. A rare bad start.** On 2 (xl) or 5 (strat_max) of 1000 confirmation rounds, the ellipse is badly off. On round 10000, strat_max's 90% ellipse is 108 m² instead of about 6 m².
- **Root cause:** the chain starts in a wrong mode and needs about 1000 steps to leave it. Only the first 200 steps are thrown away as warm-up, so the stuck stretch is about 25% of the samples.
- It never happened on the 300 screening seeds. For scale, the current sampler is off by more than 0.03 on 168 of 300 screening rounds.
- **Fix (not yet done):** a longer warm-up, or a check that restarts a stuck chain.
- xl suffers less from this only by chance, because its random numbers come out differently. Part of its confirmation lead comes from these rare rounds. The typical round still favours it: xl is better in 60% of rounds, with a median gap of −0.0002.

**3. The difference between the two finalists can't be felt in play.** A gap of 0.0005 means a 90% ellipse holding 89.95% instead of 89.9%. Hit rates (90.7% vs 90.5%) and points (451 vs 451) are the same within noise.

## Decision for the human
1. **Which sampler goes forward to Stages 2 and 3, and later to `inference.py`?**
   - **gibbs_rb_strat_xl:** the most accurate, but 0.72 s per round, with 0.18 s spare on its slowest normal round.
   - **gibbs_rb_strat_max:** practically as accurate, at 0.61 s per round, so more spare time per round.
   - **My recommendation: gibbs_rb_strat_max.** The accuracy gap can't be felt in play, and the extra speed margin matters once the slow rounds are counted.
2. **Should the two fixes above (batch re-draws, longer warm-up) be made before Stage 2?**
   - They are a small extra round beyond the 3-cycle limit: the Implementer makes the change and the Reporter benches on the screening seeds only.
   - My recommendation: yes. Both problems happen in the real game, and the fixes are cheap.
3. **The `split_fit_ellipse` idea** (out of scope, it changes `ellipse.py`).
   - It fits the ellipse's shape on half the samples and its size on the other half. That removes the small remaining "too small" bias, which is about −0.001 at 40000 samples.
   - The gain is now tiny, and it changes the game's bot, so my recommendation is no.

Files: board/reports/s1-c*-*.md and s1-g1-reporter.md; results/*.json (screening) and results/confirm/*.json; report_plot.py.

## Decision and fix round (after Gate 1)
The human picked **gibbs_rb_strat_max**, approved the two fixes and kept `ellipse.py` unchanged (split_fit_ellipse rejected). The fixed sampler is `samplers/gibbs_rb_strat_max_v2.py`, which is **the Stage 1 sampler for Stages 2 and 3**.

**Fix A: re-draws in one shared batch.** This is exact, so only the speed changes.
- The marginal check agrees with the exact cut-Gaussian values within noise in all 4 cases, including a case with only 1% of draws inside the school.
- Round 10220 (one core) now takes 1.3 s instead of 10.3 s.

**Fix B: warm-up of 1500 sweeps instead of 200.**
- The sweep count comes from 2930 screening chains. The slowest reached the right mode after 938 sweeps, so 938 x 1.5, rounded up.
- On that chain (seed 227), the old sampler left 9.6% of its rows in the wrong mode (m_0.9 = 0.996). v2 left none (0.901). Re-run by the Lead.

**v2 against strat_max on the screening seeds (recomputed by the Lead):**

| | Result |
|---|---|
| Calibration difference | +0.00003 ± 0.00012, the same |
| Hit at 90% | 89.3% |
| s/round | 0.71 (one core; slowest timed round 0.78) |
| Rounds > 2x the median time | 0% (strat_max: 2%) |
| Max time / median | 1.5 (strat_max: 3.2) |

Caveats:
- A start that needs more than 1500 sweeps cannot be fully ruled out.
- Screening has no round like 10000, so the bench itself can't show the warm-up fix. That evidence comes from the warm-up study and the re-run chains.
- Round 10220 still takes 1.3 s, a rare round.
