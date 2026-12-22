ROLE / TASK:   Ideator, Stage 1 cycle 2. Up to 4 new idea cards under the new metric: calibration error = mean |m_p − p| at p = 0.5, 0.7 and 0.9 against the pooled reference. Pass/fail rules: hit rate at 0.9 ≥ 85% and ≤ 1.0 s per round.

DONE:
- experiments/board/ideas.md: added "## Cycle 2" with 3 in-scope cards (Cards 5-7) and 1 extra card marked OUT OF SCOPE (it needs a change to ellipse.py, for the human to decide). Cycle 1 is untouched.
- No code written.

RESULT (ranked cards):

| Rank | Name | Idea | Rows | Est. s/round (sampler + ellipse) | What it tests |
|---|---|---|---|---|---|
| 1 | gibbs_rb_wide | gibbs_rb with n_sweeps 4000, m 6 (thin wrapper) | 24000 | ≈ 0.50-0.57 | how much more rows alone buy; yardstick for 6 and 7 |
| 2 | gibbs_rb_strat | as Card 5, but the m draws per label set are stratified: evenly spaced angles with a random rotation, one Rayleigh radius per probability band, and out-of-school candidates replaced by independent exact truncated draws | 24000 | ≈ 0.55-0.62 | whether evenly spread conditional draws beat independent ones (paired vs Card 5) |
| 3 | gibbs_rb_strat_max | Card 6 with m 10 | 40000 | ≈ 0.61-0.74 | whether rows beyond ~24000 still help under this metric |
| extra, OUT OF SCOPE | split_fit_ellipse | fit the shape on half the rows, size it on the other half (change to ellipse.py) | n/a | cheaper than now | removes the min-area overfit bias. Human's decision, not Stage 1 |

Over-budget rule written into each card: if the mean on seeds 0-9 (one process) is above 0.85 s, lower m (Cards 5 and 6: to 5, then 4; Card 7: to 8, else drop it) and report the change.

CONFIDENCE:
- Exactness of Card 6 checked by derivation:
  - Each candidate on its own is an exact N(m0, sd^2 I) draw. Its angle is uniform (random rotation), its u is uniform (random band plus a uniform offset), the two are independent, and the radius is the inverse Rayleigh CDF of u (Box-Muller).
  - Replacing out-of-school candidates by independent truncated draws gives each row the density f·1_S/P_in, which is the exact conditional.
  - The card warns that simply dropping out-of-school candidates would be biased.
- Cost estimates use measured numbers: ~90 µs per sweep for gibbs_rb, and 0.055 s for the ellipse at 8000 rows, scaled linearly as a worst case. They are not timed. Card 7 is the tightest and should be timed first.
- Not verified: no code was run. The size of the stratification gain is a prediction.

PROBLEMS / CAUTIONS:
- **The reference may limit how much more rows can show.** The cached reference has 20000 rows (half from autocorrelated MH rows). Its own noise is part of the floor and is the same for every sampler. Because the metric takes |m − p|, that shared noise compresses real differences once a sampler's own noise drops below it. Cards 5-7 return 24000-40000 rows, more than the reference holds. The paired comparison still works, but gains may come out smaller than the true improvement. The cheap way to know the ceiling is to extend `floor.py` to 24000 rows (possible from the existing 40000-row third run, ESS ~31000) and, if wanted, to 40000 rows (needs a longer third run). If the floor barely moves from 8000 to 24000, the remaining differences cannot be resolved and Stage 1 can stop on that evidence.
- Card 6 risk: the stratified groups have a regular pattern. The min-area search could, in principle, fit to it. The random rotation, and a centre that changes every sweep, should wash it out over 4000 sweeps, but it is not tested.
- Card 6/7 diagnostic: rows within a sweep are negatively correlated, so bench.py's within-chain ESS may exceed the row count. Treat it as information, not a bug.
- I left out vectorised multi-chain Gibbs (speed is pass/fail only, and the budget at large row counts goes mostly to the ellipse), and parallel tempering again (no mode trouble seen in the Gibbs samplers).

NEXT:
- Implementer: build Card 5 first (a wrapper around gibbs_rb.sample). Then Card 6: replace only `draw_many_b` with the stratified version, keep the chain identical, and keep counting fill events. Card 7 is Card 6 with m = 10. Time each card on seeds 0-9 and apply the over-budget rule. The existing smoke test (grid check with freeze_cw) covers Card 6's new draw function, because it runs in freeze mode too.
- Reporter: bench with `--compare gibbs_rb`, and also report the paired difference of Card 6 vs Card 5. That pair isolates stratification at equal rows. If possible, add floor rows at 24000 (and 40000) so the results can be read against what more rows could give.
- Lead: the out-of-scope card is for the human, and only matters if the remaining negative bias is judged important. It shrinks as rows grow.
