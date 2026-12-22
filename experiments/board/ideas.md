# Idea cards (Ideator)

Ranked idea cards, newest cycle last. Earlier cycles are never deleted.

Notation used in every card:
- `pts` = the K x 2 particle table x_1..x_K. `s1 = C.SIGMA_BOMB` (2.5), `s2 = C.SIGMA_DECOY` (7.0), `A_F = C.FIELD_AREA`, `WMIN = C.W_BOMB_MIN` (0.2), box = `C.DECOY_BOX`.
- `logp(b, c, w)` = `inference.log_posterior(b, c, w, pts)` (the marginal posterior over (b, c, w), labels summed out).
- `N(x; m, s^2)` = `inference.gauss2d(x, m, s)`.
- Every sampler is `sample(pts, rng, start=None, n_samples=..., ...) -> array (n, 2)` of b samples, all randomness from `rng`.
- Default start (when `start is None`): exactly the baseline start in `inference.metropolis_hastings` (c = box centre, w = (0.4, 0.3, 0.3), b = the in-school particle with the best `logp`, or the best of 50 uniform school points if no particle is in the school). If `start=(b, c, w)` is given, use it.

## Cycle 1

Context from cycle 0: the baseline is calibrated (88.3%) and fast (0.53 s), but keeps only ~210 effective samples of 4000, because only 1 in 6 steps moves b, the jump moves are almost always rejected, and thinning by 3 throws away 2/3 of the work. Mode mix-ups are rare (1 of 35 misses). So this cycle aims at more effective samples per second for the same posterior, plus a cheaper, smarter mode jump.

Warning for whoever judges the results (see the Ideator report): a less noisy sample set may raise the hit rate toward 90% and make the ellipse slightly *larger*, so mean points can go down even when the sampler is better. Card 4 is a reference run to tell the two effects apart.

---

### Card 1 (rank 1): `gibbs_da`: Gibbs sampling with a source label for each particle

- **One-line idea:** add a hidden label z_k (bomb / decoy / background) for each particle; then every conditional is a standard distribution that can be drawn exactly, so each sweep gives an almost fresh b instead of a small random-walk step.
- **Why it should help here:** given the labels, b is just a Gaussian around the mean of the bomb-labelled particles (sd s1/sqrt(n0), about 0.6 m), c is a Gaussian around the mean of the decoy-labelled particles, and w is a Dirichlet. No step size to tune, no rejections in the main moves. Successive b's are only linked through the few particles whose label is uncertain, so the autocorrelation should be far lower than the baseline's (ESS 210 / 4000). A cheap mode move (swap, and a jump of b to a random particle) is kept for the rare bomb/decoy confusion.
- **Exact algorithm steps:**
  0. *Start:* (b, c, w) from `start` or the default start above. b must be in the school, c in the box, w valid (it is for both starts).
  1. *One sweep* = steps Z, W, B, C, M in this order. Run `burn_in` sweeps and discard them, then run `n_samples` sweeps and record b at the **end** of each sweep (thin = 1).
  2. **Step Z (labels | b, c, w).** For all k at once:
     r0 = w[0] * N(x_k; b, s1^2), r1 = w[1] * N(x_k; c, s2^2), r2 = w[2] / A_F;
     p_j = r_j / (r0 + r1 + r2) (r2 > 0, so the sum is never 0).
     Draw u_k ~ U(0,1): z_k = 0 if u_k < p0, 1 if u_k < p0 + p1, else 2.
     Counts n0, n1, n2; means m0 = mean of x_k with z_k = 0 (if n0 > 0), m1 = mean of x_k with z_k = 1 (if n1 > 0).
  3. **Step W (w | z).** Target: density ∝ w0^n0 w1^n1 w2^n2 on the simplex, restricted to w0 >= WMIN (prior Dirichlet(1,1,1) truncated, as in world.py).
     - Draw g = `rng.dirichlet((1 + n0, 1 + n1, 1 + n2))` up to 20 times; take the first with g[0] >= WMIN and all g > 0. That is an exact draw.
     - If all 20 fail (only when n0 is tiny), do one Metropolis step instead: (wb', wd') = (w0, w1) + N(0, 0.05^2) each, w' = (wb', wd', 1 - wb' - wd'); reject if any w' <= 0 or wb' < WMIN; else accept with prob min(1, exp(L(w') - L(w))), L(w) = n0 log w0 + n1 log w1 + n2 log w2. (Symmetric proposal, no Hastings term.)
     - Why the fallback is valid: whether it is used depends only on (n0, n1, n2) and fresh random numbers, never on the current w, and both kernels leave the same target unchanged.
  4. **Step B (b | z).** Target: ∝ 1[b in school] * N(b; m0, (s1^2 / n0) I).
     - If n0 = 0: b = `school.sample_uniform(rng)[0]` (exact: the target is then uniform on the school).
     - Else draw 20 candidates at once, `m0 + (s1 / sqrt(n0)) * rng.standard_normal((20, 2))`, check them with `school.contains`, take the first one inside.
     - If none is inside: one Metropolis step: b' = b + N(0, (s1/sqrt(n0))^2 I); reject if b' outside the school, else accept with prob min(1, exp(-(|b' - m0|^2 - |b - m0|^2) * n0 / (2 s1^2))). Valid for the same reason as in step W.
  5. **Step C (c | z).** Target: ∝ 1[c in box] * N(c; m1, (s2^2 / n1) I).
     - If n1 = 0: c = `rng.uniform((x0, y0), (x1, y1))` with box = (x0, y0, x1, y1).
     - Else draw 20 candidates `m1 + (s2 / sqrt(n1)) * rng.standard_normal((20, 2))`, take the first inside the box (`inference.in_decoy_box`, or vectorised bounds check).
     - If none: one Metropolis step as in B, with s2, n1, m1 and the box instead of the school.
  6. Steps W, B, C together are one exact draw of (w, b, c) from P(b, c, w | z, x), because given z the three factor apart: P ∝ [1_S(b) ∏_{z=0} N(x_k; b)] * [1_D(c) ∏_{z=1} N(x_k; c)] * [w0^n0 w1^n1 w2^n2 1(w0 >= WMIN)]. After this, z is thrown away (it is redrawn at the next step Z), so the chain on (b, c, w) is Markov with the right target.
  7. **Step M (mode move on the marginal posterior), done with probability `p_mode` per sweep.** Uses `logp`, the posterior with the labels summed out. Pick one of two moves with prob 1/2 each:
     - **swap:** (b', c', w') = (c, b, (w1, w0, w2)). It is its own inverse, so accept with prob min(1, exp(logp(b', c', w') - logp(b, c, w))). `logp` returns -inf if c is not in the school or w1 < WMIN, which rejects automatically.
     - **b_indep (jump b to a random particle):** draw j uniform in 0..K-1, b' = x_j + s1 * N(0, I) (c, w unchanged). Proposal density q(b) = mean over j of N(b; x_j, s1^2) = `gauss2d(pts, b, s1).mean()`. Accept with prob min(1, exp(logp(b', c, w) - logp(b, c, w) + log q(b) - log q(b'))). That last pair is the Hastings correction: q is not symmetric. Skip this move if K = 0.
  8. **Freeze option for the smoke test:** `freeze_cw=False` keyword. When True, skip steps W and C and the swap move (keep Z, B and b_indep). That samples P(b | c, w, x) with c and w fixed at `start`, which is what `checks.check_mcmc_against_grid` compares against.
- **Tuning knobs:** `n_samples` (kept sweeps, default 4000), `burn_in` (default 200 sweeps; Gibbs forgets its start in a few sweeps), `p_mode` (default 0.25), number of rejection tries (20). If the timing leaves room, raise `n_samples` toward the 1.0 s budget (keep about 0.15 s spare).
- **Source:** data augmentation for mixtures: Tanner & Wong (1987, JASA), Diebolt & Robert (1994, JRSS B); Gibbs sampling as a special case of Metropolis-Hastings (Gelman et al., BDA3 §11.1, §11.3). The independence proposal with Hastings correction is the general MH rule already written in `inference.py` (Sewell §14.5.4). I could not read the Sewell PDF itself (see report).
- **Expected cost per round:** about 60-120 µs per sweep (one vectorised label draw over ~60 particles, one Dirichlet, one 20-row school check, a small extra for step M), so 4200 sweeps ≈ 0.3-0.5 s, plus the ellipse (~0.015 s). Expected ESS: well above 1000 of 4000 (lag-1 correlation of b should be low), versus 210 now. This is a prediction, not measured.

---

### Card 2 (rank 2): `gibbs_rb`: Gibbs with several b draws per label set (Rao-Blackwell style)

- **One-line idea:** same chain as Card 1, but after each label draw, record m independent b's from the exact conditional P(b | z, x) instead of one, so most of the posterior spread of b is sampled at almost no cost.
- **Why it should help here:** the posterior spread of b is mostly the within-labels spread (the truncated Gaussian with sd s1/sqrt(n0)); changing labels adds only a little. Drawing m conditionally independent b's per sweep fills that spread with independent points, which is what the 90% quantile in `ellipse._fit` needs. The expensive part (labels, w, c, mode move) is shared by the m draws. Output stays plain, equally weighted b samples, so `ellipse.min_area_ellipse(samples, 0.9)` is used unchanged.
- **Exact algorithm steps:**
  1. Run the Card 1 chain (same start, steps Z, W, B, C, M, same burn-in) for `n_sweeps` kept sweeps.
  2. In each kept sweep, right after step Z (using that sweep's z, n0 and m0), record m b-samples:
     - if n0 = 0: m points from `school.sample_uniform(rng, m)`;
     - else repeat up to 20 times: draw 4m candidates `m0 + (s1/sqrt(n0)) * rng.standard_normal((4m, 2))`, keep the ones inside the school, until m are collected; take the first m. If after 20 rounds fewer than m are collected (mean far outside the school, very rare), fill the rest with copies of the chain's b after step B of this sweep, and count these events in a module-level counter so the Implementer can report how often it happened (it should be ~0).
  3. Then continue the sweep (steps W, B, C, M) as in Card 1. The recorded draws do not change the chain state.
  4. Return all recorded draws, shape (n_sweeps * m, 2), in the order drawn.
  - Why the output is right: z at step Z of a sweep is drawn from P(z | θ) with θ from the stationary chain, so z ~ P(z | x); a draw from P(b | z, x) is then marginally from P(b | x). The m draws of one sweep are correlated only through z.
  - `freeze_cw` option exactly as in Card 1.
- **Tuning knobs:** `m` (default 4), `n_sweeps` (default 2000, so 8000 output rows), `burn_in` 200, `p_mode` 0.25. Trade-off: more rows make the ellipse a bit slower (its `_fit` quantile runs over all rows; 8000 rows should still be well under 0.05 s but must be timed).
- **Source:** Rao-Blackwellisation / conditioning in Gibbs output (Gelfand & Smith 1990, JASA; Casella & Robert 1996, Biometrika). Here used as "several draws from the conditional", which keeps plain samples. A true Rao-Blackwell estimate would feed the mixture of conditional Gaussians straight to the ellipse step; that needs a weighted/density version of `ellipse.min_area_ellipse`, which is outside the sampler and is **not** proposed this cycle.
- **Expected cost per round:** 2200 sweeps x ~80-120 µs + 2000 extra small draws ≈ 0.2-0.35 s, plus ellipse on 8000 rows. Expected ESS per output row higher than Card 1 at lower cost. Prediction, not measured.

---

### Card 3 (rank 3): `mh_tuned`: the baseline Metropolis-Hastings, tuned during burn-in, with smarter jumps and no thinning

- **One-line idea:** keep the familiar random-walk sampler but (a) learn each block's step shape during burn-in and then freeze it, (b) spend more steps on b, (c) replace the near-useless uniform jumps with jumps to random particles, and (d) keep every step instead of every 3rd.
- **Why it should help here:** in the baseline only 1/6 of the steps move b locally; `b_jump` and `c_jump` propose points anywhere and are almost always rejected; the w step ignores that wb and wd are negatively correlated; and thinning by 3 discards 2/3 of the computed states (keeping all states never increases the variance of an average). This card is the "adaptive step sizes" candidate and isolates how much a well-tuned random walk can do, as a fair rival to the Gibbs cards.
- **Exact algorithm steps:**
  0. *Start:* `start` or default start. Initial proposal covariances: Σ_b = STEP_B^2 I, Σ_c = STEP_C^2 I, Σ_w = STEP_W^2 I (2x2, acting on (wb, wd)). Keep their Cholesky factors L_b, L_c, L_w.
  1. *Moves and fixed probabilities* (drawn each step with `rng.choice` or cumulative-sum on `rng.random()`): `b` 0.40, `c` 0.20, `w` 0.25, `b_indep` 0.10, `swap` 0.05.
     - `b`: b' = b + L_b @ N(0, I). Symmetric; accept with min(1, exp(logp' - logp)).
     - `c`: c' = c + L_c @ N(0, I). Symmetric.
     - `w`: (wb', wd') = (w0, w1) + L_w @ N(0, I), w' = (wb', wd', 1 - wb' - wd'). Symmetric; `logp` returns -inf for invalid w.
     - `b_indep`: exactly as in Card 1 step M (b' = x_j + s1 N(0, I), j uniform; Hastings term log q(b) - log q(b'), q(b) = `gauss2d(pts, b, s1).mean()`).
     - `swap`: exactly as in Card 1 step M.
  2. *Burn-in with adaptation:* 3000 steps in 3 phases of 1000. Store the state after every step of the current phase (repeats included). At the end of each phase, for each block (b: 2-D, c: 2-D, (wb, wd): 2-D):
     Σ = (2.38^2 / 2) * Cov(phase states of that block) + ε I, with ε = 1e-4 for b, 1e-2 for c, 1e-6 for w;
     then clip the eigenvalues of Σ to [0.05^2, 3^2] for b, [0.2^2, 10^2] for c, [0.003^2, 0.2^2] for w (eigen-decompose, clip, rebuild); recompute the Cholesky factor. (2.38^2/d is the optimal random-walk scale for a d-dimensional near-Gaussian target, d = 2 per block; the clipping guards against a phase in which the chain jumped between clusters or barely moved.)
  3. *Sampling:* after burn-in, the proposals are **frozen** (no more adaptation, so the kept chain is an ordinary MH chain with a fixed kernel). Run 12000 steps and record b after **every** step (thin = 1). Total steps 15000, the same as the baseline.
  4. Return the 12000 b's, shape (12000, 2).
  - Smoke-test option: `moves` keyword like the baseline; with `moves=("b", "b_indep")` and `start=(b, c, w)`, only those two moves are used (renormalise their probabilities), which freezes c and w.
- **Tuning knobs:** move probabilities, number/length of adaptation phases, the 2.38^2/2 scale, `n_samples` (kept steps, 12000) and `thin` (1).
- **Source:** adaptive Metropolis, Haario, Saksman & Tamminen (2001, Bernoulli); optimal scaling, Roberts & Rosenthal (2001, Statistical Science); adaptation only during burn-in keeps the chain exact (Andrieu & Thoms 2008, §2). Data-driven independence proposal: own, using the MH rule of Sewell §14.5.4. Thinning wastes information: Geyer (1992), MacEachern & Berliner (1994).
- **Expected cost per round:** about the baseline's 0.52 s (same 15000 `logp` calls, plus a 2x2 matrix-vector product per step and an extra `q` evaluation in 10% of steps), plus the ellipse on 12000 rows (about 3x its current ~0.015 s; must be timed). Expected ESS maybe 2-4x the baseline. Prediction, not measured.

---

### Card 4 (rank 4, reference only, not a candidate): `reference_long`: a very long Gibbs run as a "near-exact posterior"

- **One-line idea:** run Card 1 (or Card 2, whichever passes its smoke test first) about 10x longer than the budget allows, to get the hit rate and points of an almost noise-free posterior sample.
- **Why it should help here:** the bench's points rule rewards a small dug area, and the min-area ellipse fitted to a *noisy* sample set tends to hug the sample noise (smaller area, lower coverage). So a sampler can gain points by being noisier, and lose them by being better. Knowing the points and hit rate of a near-exact sample tells the Lead which differences between candidates are real. It also tells whether the baseline's 88.3% is under-coverage from sampler noise or just chance.
- **Exact algorithm steps:** Card 1 with `burn_in = 1000`, `n_samples = 40000` kept sweeps, `p_mode = 0.25` (or Card 2 with `n_sweeps = 10000`, m = 4). Return all 40000 b's. Nothing else changes.
- **Tuning knobs:** none (length only).
- **Source:** own (standard practice of checking against a long reference run).
- **Expected cost per round:** about 3-5 s, so it fails the speed rule **by design**. It is information for the Lead and Reporter, not a sampler for the game. The Reporter should label it as such.

---

**Not proposed this cycle, and why:**
- *Parallel tempering:* the baseline's mode trouble is rare (chains never disagreed in 30 rounds; 1 of 35 misses was a bomb/decoy confusion), and tempering would split the 1.0 s budget over several chains, costing effective samples. Cards 1-3 include cheaper mode moves (swap + jump to a random particle). Revisit in cycle 2 if the confusion rate does not drop.
- *Plain random walk (b only, no jumps or swap):* expected to be strictly worse than the baseline on mode handling; not worth a slot.

## Cycle 2

Context from cycle 1 (bench v2, calibration error = mean |m_p - p| over p = 0.5, 0.7, 0.9): gibbs_rb 0.0058 (8000 rows, 0.25 s), gibbs_da 0.0075 (4000 rows), mh_tuned 0.0176, baseline 0.0366. gibbs_rb and gibbs_da sit at the measured floor for their row counts (0.0056 at 8000, 0.0071 at 4000), and all biases are slightly negative (the min-area fit hugs finite samples). So mixing is no longer the bottleneck. What is left: (a) return more rows that act like independent draws, using the ~0.6 s of unused budget, and (b) make the rows of one label set fill the conditional more evenly than independent draws do.

Facts used for the cost estimates (from s1-c1-implementer and s1-c1b-reporter): gibbs_rb costs about (0.25 - 0.055) / 2200 ≈ 90 µs per sweep, including its 4 draws per sweep. The ellipse took 0.055 s on 8000 rows and 0.035 s on 12000 rows (its pattern search length varies). For a safe estimate I scale the ellipse cost linearly from 8000 rows (each `_fit` is one quantile over all rows): about 0.17 s at 24000 rows and 0.28 s at 40000. That is a worst-case guess and must be timed.

All three cards reuse the existing gibbs_rb chain (`gibbs_da.get_start`, `draw_labels`, `draw_w`, `draw_b`, `draw_c`, `mode_move`) unchanged. Only how many rows are recorded per sweep, and how they are drawn, changes. Every card keeps `start` and `freeze_cw` exactly as gibbs_rb does.

---

### Card 5 (rank 1): `gibbs_rb_wide`: gibbs_rb with the spare budget spent on more sweeps and more draws per sweep

- **One-line idea:** the same sampler as gibbs_rb, with 4000 kept sweeps and m = 6 draws per sweep, giving 24000 rows instead of 8000.
- **Why it should help here:** the floor falls as rows go up (0.0071 at 4000, 0.0056 at 8000). gibbs_rb is at the floor for its size, and its 4 rows per label set already behaved like independent rows. So tripling the rows should move it to the 24000-row floor. This is the zero-risk way to use the budget, and it is the yardstick for Cards 6 and 7.
- **Exact algorithm steps:** identical to `gibbs_rb.sample` (cycle 1, Card 2), called with `n_sweeps = 4000`, `m = 6`, `burn_in = 200`, `p_mode = 0.25`. Write it as a thin wrapper file, like `reference_long.py`. Output shape (24000, 2).
- **Tuning knobs:** `n_sweeps`, `m`. Rule if the timing is over budget: if the mean seconds per round (sampler + `min_area_ellipse(samples, 0.9)`, seeds 0-9, one process) exceeds 0.85 s, lower `m` to 5 and then to 4 until it fits. Report the final values.
- **Source:** own (sizing of Card 2).
- **Expected cost per round:** 4200 sweeps x ~95 µs ≈ 0.40 s, plus the ellipse on 24000 rows ≈ 0.10-0.17 s, so ≈ 0.50-0.57 s. Under 0.85 s.

---

### Card 6 (rank 2): `gibbs_rb_strat`: like Card 5, but the m draws per label set are spread evenly (stratified) instead of independent

- **One-line idea:** for each label set, place the m draws of b evenly around the conditional Gaussian (evenly spaced angles, one radius per probability band) instead of at random. Each draw still has exactly the right distribution on its own, but together they cover the conditional with much less clumping.
- **Why it should help here:** the ellipse size is set by a quantile of the rows' elliptical radii. Noise in that quantile is what is left in the calibration error. Within one label set, b given z is an isotropic Gaussian N(m0, s1^2/n0 I) cut to the school, and that within-label spread is most of the posterior spread of b. Spreading the m draws evenly over angle and radius (stratified sampling, a simple form of quasi-Monte Carlo) estimates quantiles with less noise than m independent draws, so the same number of rows should come out closer to the truth. Paired against Card 5 (same sweeps, same m), it isolates the effect of stratifying.
- **Exact algorithm steps:**
  1. Run the gibbs_rb chain exactly as in Card 5 (`n_sweeps = 4000`, `m = 6`, `burn_in = 200`, `p_mode = 0.25`). Only the function that makes the m recorded draws, `draw_many_b(n0, m0, m, rng)`, is replaced by `draw_many_b_strat` below. It is called at the same place (right after step Z, with that sweep's n0 and m0).
  2. `draw_many_b_strat(n0, m0, m, rng)`:
     a. If n0 = 0: return `school.sample_uniform(rng, m)` (exact; no stratifying).
     b. sd = s1 / sqrt(n0).
     c. Angles: θ0 = `rng.uniform(0, 2π)`; θ_i = θ0 + 2π i / m for i = 0..m-1.
     d. Radius bands: π = `rng.permutation(m)`, V = `rng.random(m)`; u_i = (π_i + V_i) / m (one value in each band [k/m, (k+1)/m), assigned to the angles in random order); r_i = sqrt(-2 * log1p(-u_i)). This is the inverse CDF of the Rayleigh distribution, the distribution of the length of a standard 2-D normal vector. `log1p(-u)` is finite because u < 1.
     e. Candidates: y_i = m0 + sd * r_i * (cos θ_i, sin θ_i), i = 0..m-1.
     f. For each y_i outside the school (`school.contains`), replace it by one **independent** exact draw from N(m0, sd^2 I) cut to the school. Rejection: draw candidates in batches of 4, `m0 + sd * rng.standard_normal((4, 2))`, take the first inside; up to 20 batches. If all 20 batches fail, fill that slot with a copy of the chain's b after step B of this sweep, exactly as gibbs_rb does now, and count it in `counts["fill_events"]` / `counts["fill_rows"]` (expected ≈ 0; gibbs_rb had 0).
     g. Return the m rows in order i = 0..m-1.
  3. Why each row has exactly the right distribution:
     - Before the school cut, each candidate on its own is an exact N(m0, sd^2 I) draw. Its angle θ_i is uniform because θ0 is uniform. Its u_i is uniform on (0, 1) because π_i is a uniformly random band and V_i is uniform inside it. The angle and the radius are independent. A uniform angle with a Rayleigh radius is a standard 2-D normal (the Box-Muller construction).
     - Cut step (f): with density f = N(m0, sd^2 I) and P_in = P(candidate inside the school), row i has density f(y) 1_S(y) (kept) + (1 - P_in) * f(y) 1_S(y) / P_in (replaced) = f(y) 1_S(y) / P_in. That is exactly the cut-to-school conditional P(b | z, x).
     - So every row is marginally from P(b | z, x), and therefore from P(b | x), as in gibbs_rb. The rows of one sweep are dependent, but in a way that spreads them out. That is allowed, because the ellipse only uses the share of rows in each region.
     - Note: simply dropping outside candidates, without replacing them, would be **wrong**. It would weight each label set by its in-school probability.
  4. `freeze_cw` and `start` exactly as gibbs_rb.
- **Tuning knobs:** `m` (more draws per label set gain more from stratifying), `n_sweeps`. Same over-budget rule as Card 5 (0.85 s: lower m to 5, then 4).
- **Source:** stratified sampling / Latin hypercube for Monte Carlo variance reduction (McKay, Beckman & Conover 1979, Technometrics; Owen, *Monte Carlo theory, methods and examples*, ch. 10). Box-Muller polar form of the normal (Box & Muller 1958). Applying it to the conditional draws of a Rao-Blackwellised Gibbs output: own.
- **Expected cost per round:** like Card 5 plus a few vectorised operations per sweep (cos, sin, log1p, permutation on 6 numbers, ≈ 10 µs): 4200 x ~105 µs ≈ 0.44 s, plus the ellipse ≈ 0.10-0.17 s, so ≈ 0.55-0.62 s.
- **Diagnostic caveat:** rows within a sweep are negatively correlated, so bench.py's within-chain ESS may come out above the row count. That figure is for information only and should not be read as a bug.

---

### Card 7 (rank 3): `gibbs_rb_strat_max`: Card 6 pushed to the edge of the budget (about 40000 rows)

- **One-line idea:** the stratified sampler of Card 6 with m = 10 draws per label set (4000 sweeps, 40000 rows), the most rows that should still fit in 0.85 s.
- **Why it should help here:** stratifying gains more with larger m, because more bands and angles mean finer coverage. More rows also lower the overfit bias of the min-area fit. Whether this beats Card 6 by more than the noise is exactly the question. The answer tells the Lead whether rows beyond ~24000 are still worth anything under this metric (see the reference-noise caution in my report).
- **Exact algorithm steps:** Card 6 with `n_sweeps = 4000`, `m = 10`, `burn_in = 200`, `p_mode = 0.25`. Output shape (40000, 2). Nothing else changes.
- **Tuning knobs:** `m`. If the mean seconds per round (seeds 0-9, one process, sampler + ellipse) exceeds 0.85 s, lower m to 8 (32000 rows) and report it. If it still exceeds 0.85 s, drop the card and report the timing.
- **Source:** as Card 6.
- **Expected cost per round:** 4200 sweeps x ~110 µs ≈ 0.46 s, plus the ellipse on 40000 rows ≈ 0.15-0.28 s, so ≈ 0.61-0.74 s. This is the tightest card, so time it first.

---

### Extra card (OUT OF SCOPE: needs a change to ellipse.py, for the human to decide; not counted in the 4): `split_fit_ellipse`

- **One-line idea:** fit the ellipse's centre, angle and shape on one half of the samples, and set its size as the p-quantile of the elliptical radius of the **other** half.
- **Why it would help:** every sampler's bias is negative, including the floor run made of near-independent draws (−0.0043/−0.0031/−0.0029 at 4000 rows). The cause is that `min_area_ellipse` picks the shape that makes *these* samples' p-quantile smallest. It therefore fits the sample noise and holds a little less true mass than p. Sizing on rows that played no part in the search removes that selection effect, so the size quantile is honest (up to ordinary quantile noise).
- **Exact steps:** shuffle-free split: half A = rows 0, 2, 4, ... and half B = rows 1, 3, 5, ... (for chains, alternate rows are nearly independent pieces of the same posterior). (cx, cy, a, b, angle) = `min_area_ellipse(A, p)`; ratio = a / b; λ = p-quantile of r over B, with r = the elliptical radius of `ellipse._fit`; return (cx, cy, ratio·λ, λ, angle).
- **Cost:** about half the current ellipse time plus one quantile, so cheaper than now.
- **Trade-off:** the shape is fitted on half the rows, so it is slightly less tight (a little larger area) but honestly sized. With 24000+ rows the overfit bias is already small (−0.0016 to −0.0019 at 8000 rows), so the gain shrinks as rows grow. That is why I rank it below the in-scope cards. It would change the game's bot (`ellipse.py`), so it is for the human to decide, not for Stage 1.

---

**Not proposed in cycle 2, and why:**
- *Vectorised multi-chain Gibbs (many chains as numpy arrays):* it would make sweeps cheaper. But gibbs_rb's rows already act like independent rows, and the time budget at large row counts goes mostly to the ellipse fit. Speed is only pass/fail, so it would barely change calibration error, at a real risk of bugs in a vectorised re-implementation of `log_posterior`.
- *Parallel tempering:* still no sign of mode trouble in the Gibbs samplers' results, so no need.

## Cycle 3

Context from cycle 2 (reference v2, seeds 0-299):
- gibbs_rb_strat_max scores 0.0019 ± 0.0001 with 40000 rows at 0.613 s. gibbs_rb_strat scores 0.0022 with 24000 rows, and gibbs_rb_wide 0.0029.
- At equal rows, stratifying gains −0.0007 ± 0.0002. Going from 24000 to 40000 rows gains −0.0004 ± 0.0002.
- Margin to count: beat strat_max by more than ~0.0002.

Where the remaining 0.0019 comes from, as far as the numbers show:
1. The reference's own noise per round: SE 0.0011-0.0018. It adds to every |m − p|, cannot be removed by any sampler, and on its own puts the error near ~0.001.
2. The leftover negative bias (−0.0011 / −0.0010 / −0.0007). The floor rows show the same bias at 40000 rows, and it shrinks with rows roughly like n^−0.8 (−0.0055 at 4000, −0.0034 at 8000, −0.0015 at 24000, −0.0010 at 40000). That points to the min-area fit hugging its own finite rows, not to the sampler.
3. The sampler's own row noise. With m = 10 stratified draws per label set this is already small. What part of it comes from the 4000 distinct label sets (between sweeps), and what part from the draws within a sweep, is not known.

Cost facts (s1-c2-implementer): strat_max 0.604 s, of which 0.134 s is the ellipse on 40000 rows. The ellipse cost is about linear in rows: 0.082 s at 24000, so ≈ 3.3 µs per row. The sampler part is ≈ 0.47 s for 4200 sweeps and hardly depends on m (0.465 s at m = 6, 0.47 s at m = 10).

Honest summary: only two cheap extensions have a realistic chance of reaching the margin, and one of them is mainly a test that tells the Lead whether a cheaper sampler is as good. I am proposing 2 cards, not 4. The other suggested ideas are discussed at the end, with the reasons I did not make them cards.

---

### Card 8 (rank 1): `gibbs_rb_strat_xl`: strat_max with m = 20, giving 80000 rows

- **One-line idea:** the gibbs_rb_strat chain with 4000 sweeps and m = 20 stratified draws per label set, so 80000 rows. More rows are the only in-scope lever on the leftover small-ellipse bias (item 2), and the extra draws cost almost nothing on the sampler side.
- **Why it should help here:** the bias falls with rows (about n^−0.8). Doubling rows from 40000 should take it from about −0.0010 to about −0.0006, and stratifying gains more with larger m. My estimate is a gain of −0.0002 to −0.0004 versus strat_max. That is near the margin, so the outcome is uncertain, not promised.
- **Exact algorithm steps:** identical to `gibbs_rb_strat_max` (Card 7: the gibbs_rb chain with `draw_many_b_strat` from Card 6), called with `n_sweeps = 4000`, `m = 20`, `burn_in = 200`, `p_mode = 0.25`. Write it as a thin wrapper file. Output shape (80000, 2). `start` and `freeze_cw` as before.
- **Tuning knobs:** `m`. Over-budget rule: if the mean seconds per round (sampler + `min_area_ellipse(samples, 0.9)`, seeds 0-9, one process) exceed 0.85 s, lower m to 16 (64000 rows) and report it. If it still exceeds 0.85 s, drop the card and report the timing.
- **Source:** as Card 6 (stratified sampling, Box-Muller). Sizing: own, from the floor's row curve.
- **Expected cost per round:** sampler ≈ 0.48 s (4200 sweeps; 20 instead of 10 draws per sweep adds a few µs) + ellipse ≈ 80000 x 3.3 µs ≈ 0.27 s, so ≈ 0.75 s (bench timing has run ~2% above the Implementer's). Under 0.85 s, but only with ~0.1 s spare, so time it first.

---

### Card 9 (rank 2): `gibbs_rb_strat_lean`: half the sweeps, twice the draws per sweep (2000 x 20 = 40000 rows)

- **One-line idea:** the same 40000 rows as strat_max, but from 2000 label sets with m = 20 draws each instead of 4000 with m = 10. That cuts about 0.2 s per round.
- **Why it should help here:** it answers two questions in one run, both of which decide what is worth doing next:
  - (a) **Can a cheaper sampler match strat_max?** If its paired difference against strat_max is within ±0.0002, it gives the same calibration at about 0.38 s instead of 0.61 s. At Gate 1 that is a real argument for the simpler, faster option, and it leaves more budget for the game.
  - (b) **Does the number of distinct label sets still matter (item 3)?** If lean is clearly worse, the between-sweep part of the noise still counts, and a faster sweep (for example vectorised multi-chain Gibbs) would be the only route left. If lean matches, the between-sweep part is negligible, and more sweeps would be pointless. Then Card 8's rows are the only in-scope lever, and Stage 1 is effectively finished.
- **Exact algorithm steps:** identical to `gibbs_rb_strat_max`, called with `n_sweeps = 2000`, `m = 20`, `burn_in = 200`, `p_mode = 0.25`. Thin wrapper file, output shape (40000, 2). `start` and `freeze_cw` as before.
- **Tuning knobs:** none for this cycle (the point is the fixed comparison with strat_max at equal rows).
- **Source:** own (a diagnostic split of the noise between label sets and draws within a label set).
- **Expected cost per round:** sampler ≈ 2200/4200 x 0.47 ≈ 0.25 s + ellipse ≈ 0.134 s, so ≈ 0.38 s.

---

**Considered for cycle 3 and not made into cards, with reasons:**
- *Stratifying the C or W draws:* c and w affect the recorded b rows only through the next label draw, and they are already drawn exactly given the labels. Spreading them more evenly would not change how evenly the b rows fill the posterior. Expected effect ≈ 0, so it is not worth a bench run.
- *Low-discrepancy rotation across sweeps* (a golden-ratio sequence for θ0 and the band offsets, randomly shifted so each row stays exact): it is valid and free. But within-sweep stratification with m = 10-20 already removes most of that noise, and every sweep has its own centre m0, which already scatters the patterns. I expect a gain well under the 0.0002 margin. If the Lead wants a free extra arm, it can be added on top of Card 8 without other changes. I would not count on it.
- *Antithetic label draws* (two label sets per sweep from the same state, one with u and one with 1 − u, half the rows from each): each row stays exact, but it only helps if the between-sweep noise matters. Card 9 tests exactly that. Worth considering only if Card 9 comes out clearly worse than strat_max, and even then the expected gain is small.
- *Vectorised multi-chain Gibbs* (more label sets per second): same condition as antithetic labels. Only worth its bug risk if Card 9 shows that the number of label sets still matters.
- *Fixing the leftover bias at its source* (the min-area fit hugging its own rows): needs a change to `ellipse.py`. That is the OUT OF SCOPE card `split_fit_ellipse` in cycle 2, still for the human to decide. It is the one idea that targets item 2 directly, rather than by brute row count.
