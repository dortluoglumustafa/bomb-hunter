ROLE / TASK:   Reporter, Stage 1 cycle 0. Build the benchmark harness bench.py and measure the current sampler (inference.metropolis_hastings, called "baseline") on the screening seeds range(0, 300).

DONE:
- experiments/stage1/bench.py  (harness; interface and all metric definitions are in its top docstring)
- experiments/stage1/results/baseline.json  (summary, 300 per-round rows, 20 timing rows, 30 diagnostic rows)
- Confirmation seeds were not touched.

RESULT (baseline, screening seeds 0-299, bot always digs the 90% ellipse):

| Metric | Value | Rule | Status |
|---|---|---|---|
| Hit rate | 0.883 ± 0.036 (265/300) | >= 0.85 | PASS |
| Seconds per round (sampler + ellipse, 1 process, seeds 0-19) | 0.535 (sampler alone ~0.52) | <= 1.0 | PASS |
| Mean points per round | 481.7 ± 38.2 | higher is better | reference |
| Median dug area | 3.57 m² | info | - |
| ESS per round (min of x, y; mean of 4 chains) | 210 (range 118-271) of 4000 samples | info | - |
| ESS per second | 407 | info | - |
| Split R-hat over 4 chains, 30 rounds | median 1.005, max 1.012, 0% > 1.05 | info | - |
| Bomb/decoy switches per 1000 samples | 0.11 (nonzero in 2 of 30 rounds) | info | - |
| Rounds where the 4 chains disagree on the main cluster | 0% | info | - |
| Decoy mass (share of b samples in the decoy zone) | 0.010 | info | - |

Points spread (per round): 0 / 265 / 431 / 681 / 2512 at min / 25% / median / 75% / max.

Metric definitions (fixed for all later samplers, also in the bench.py docstring):
- Hit rate: share of rounds with the bomb inside min_area_ellipse(samples, 0.9); 95% interval 1.96*sqrt(r(1-r)/n).
- Seconds: sampler + ellipse, timed round after round in one process on the first 20 seeds, before the pool starts. The per-round "seconds" in the json come from the 6-process pool and are inflated (mean 0.75 s); don't use them for the speed rule.
- Points: bot.points(ell) if hit else 0; mean with 1.96*sd/sqrt(n). For non-baseline samplers, also the paired mean of (points - baseline points) per seed with 1.96*sd/sqrt(n).
- Diagnostics on the first 30 seeds, 4 chains per round, chain k uses default_rng([s, k+1]). If sample() accepts start=(b, c, w), chain k starts from b uniform in the school, c uniform in the decoy box, w=(0.4,0.3,0.3), drawn from default_rng([s, 99, k]).
- ESS: per coordinate, Geyer initial monotone sequence on FFT autocorrelations (tau = -1 + 2*sum of positive, decreasing pairs; ESS = n/tau); per chain the min of x and y; per round the mean of 4 chains. ESS/s = mean ESS per round / mean sampler seconds from the timing run.
- R-hat: classic split R-hat (BDA3 11.4) on 8 half-chains, max of x and y; reported as median over rounds and share > 1.05.
- Swap rate: each sample is in the bomb zone if within 7.5 m (3*SIGMA_BOMB) of the true bomb, the decoy zone if within 7.5 m of the true decoy centre (nearest wins), else neither. Switches between zones (skipping "neither") per 1000 samples, averaged over chains and rounds.
- Chains disagree: share of rounds where at least one chain has most samples in the bomb zone and another in the decoy zone.
- Decoy mass: share of a round's b samples in the decoy zone, averaged over all 300 rounds.

CONFIDENCE:
- Determinism checked: play_round(5) run twice in a row gives identical hit and points, and matches the pool run in baseline.json; a wrapper file around the baseline loaded by path reproduces the baseline rows exactly and gives a paired difference of exactly 0.
- ESS checked on synthetic data: iid normal 4000 -> 3895; AR(1) with phi 0.9, n 20000 -> 975 (theory ~1053). R-hat: 4 iid chains -> 1.000; one chain shifted by 3 sd -> 1.72.
- Hit rate 88.3% agrees with the ~87% from checks.py; its 95% interval (84.7%-91.9%) contains 90%.
- 34 of the 35 misses have no samples in the decoy zone (one miss, decoy mass 0.94, was a bomb/decoy confusion), so nearly all baseline misses are ordinary tail misses of a 90% region.
- Not verified: the machine was not checked to be otherwise idle during the timing run (nothing else was started by me). Timing spread over 20 rounds was 0.51-0.57 s.

PROBLEMS:
- The 30-round diagnostic subset is small: R-hat and swap numbers can only show gross mixing problems. Mode trouble looks rare for the baseline (chains never disagreed), so differences between samplers on these metrics may be invisible at this size.
- Swap rate is near 0 for the baseline mostly because in most rounds the posterior has no mass on the decoy at all, not because the chain can't switch; read it with "chains disagree" and "decoy mass".
- ESS is low (about 5% of the 4000 kept samples), which is the clearest room for improvement.
- The 95% interval on the hit rate is ±3.6 points at n=300, so a sampler near 85-86% can't be told apart from 88% on screening alone.

NEXT:
- Implementer: a sampler file is experiments/stage1/samplers/<name>.py defining sample(pts, rng, **kwargs) -> array (n, 2) of b samples, same as inference.metropolis_hastings. bench.py loads it with importlib and adds the project root to sys.path, so `import inference, config, school, world` work. Accept an optional start=(b, c, w) keyword if you can, so R-hat chains start spread out (otherwise the json shows spread_out_starts: false). All randomness must come from the given rng.
- Run: .venv/bin/python experiments/stage1/bench.py experiments/stage1/samplers/<name>.py  -> results/<name>.json, with paired difference vs baseline. A baseline-speed sampler takes about 70 s wall time in total (about 11 s single-core timing, then 6 cores for 300 rounds + 120 diagnostic chains); a 1.0 s sampler about 2 min. The baseline accepts start, so its R-hat used spread-out starts (spread_out_starts: true).
- Ideator: the baseline is calibrated and fast with headroom (0.54 s of the 1.0 s budget). Its weak points are low ESS (210 per round, 407/s) and that mode switching barely happens. Since the dug area is set by the 90% quantile of the samples, gains in mean points will come from samplers whose sample set reflects the posterior with less noise (e.g. more effective samples in the same time), not from a sharper posterior: the posterior itself is fixed by the model. A sampler that sharpens the ellipse by under-covering will show up as a hit rate drop.
