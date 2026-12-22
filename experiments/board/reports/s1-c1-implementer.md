ROLE / TASK:   Implementer, Stage 1 cycle 1. Code the 4 cycle-1 idea cards (gibbs_da, gibbs_rb, mh_tuned, reference_long) and smoke-test each one.

DONE:
- experiments/stage1/samplers/gibbs_da.py        Card 1 (also holds the shared step functions and the fallback counters)
- experiments/stage1/samplers/gibbs_rb.py        Card 2 (imports gibbs_da)
- experiments/stage1/samplers/mh_tuned.py        Card 3 (imports default start, b_indep proposal from gibbs_da)
- experiments/stage1/samplers/reference_long.py  Card 4 (calls gibbs_da.sample with burn_in=1000, n_samples=40000)
- experiments/stage1/smoke.py                    smoke test, `.venv/bin/python experiments/stage1/smoke.py <sampler file>`
- experiments/stage1/smoke_logs/<name>.txt       full smoke output per sampler
- experiments/board/implemented.md               one row per card
- All files: `sample(pts, rng, start=None, ...)` -> (n, 2) array of b, all randomness from rng, accept start=(b, c, w).
  Default starts are the baseline's start. Card defaults used exactly (see table).
- bench.py not run, no hit rates or points compared, confirmation seeds not touched.

RESULT:

| Sampler | Rows | 1 runs seeds 0-4 | 2 deterministic | 3 grid mass seed 1 / 2 / 3 (pass if within 0.03 of 0.9) | 4 s/round mean (median) | ellipse alone | 5 fallbacks per sweep (seeds 0-9) | Status |
|---|---|---|---|---|---|---|---|---|
| gibbs_da | 4000 | PASS | PASS | 0.894 / 0.899 / 0.887 PASS | 0.348 (0.346) | 0.024 s | W 0, B 0, C 6.3e-3 (264/42000) | PASS |
| gibbs_rb | 8000 | PASS | PASS | 0.898 / 0.899 / 0.896 PASS | 0.305 (0.278) | 0.055 s | W 0, B 0, C 5.0e-3 (111/22000), fill-with-copies 0 events / 0 rows | PASS |
| mh_tuned | 12000 | PASS | PASS | 0.888 / 0.892 / 0.895 PASS | 0.516 (0.520) | 0.035 s | none (no fallback steps) | PASS |
| reference_long | 40000 | PASS | PASS | 0.901 / 0.898 / 0.897 PASS | 3.439 (3.411) | 0.136 s | W 0, B 0, C 5.4e-3 (2233/410000) | correct; FAILS speed by design (reference only) |

Seconds = sampler + ellipse.min_area_ellipse(samples, 0.9), seeds 0-9, one process.

CONFIDENCE:
- Verified by running: all 5 checks above, per sampler, in one process each, run one after another.
- Code reviewed against the cards step by step: label probabilities, Dirichlet(1 + n) cut to w0 >= 0.2, N(m0, s1^2/n0) cut to the school, N(m1, s2^2/n1) cut to the box, the fallback MH steps, the swap, and the b_indep Hastings term log q(b) - log q(b').
- The grid check only exercises steps Z, B and b_indep (c and w frozen). Steps W, C and swap are not covered by it. As an extra sanity check (not a benchmark, 3 seeds only), I compared each candidate on the full model with a long baseline run (inference.metropolis_hastings, 40000 kept samples) on seeds 1, 2, 4. The posterior mean and sd of b agreed to about 0.1 m and 0.03 m. The share of the long-baseline samples inside each candidate's 90% ellipse was 0.876-0.896. That is consistent, but it is not proof that W and C are right.
- Not verified: hit rate, points, ESS, R-hat (Reporter's job). Timing was not done on an idle machine (see PROBLEMS).

PROBLEMS:
- C fallback fires in about 0.5% of sweeps, although the card expected about 0. I traced it on seeds 0-9. It happens mostly in rounds where the decoy's weight is tiny (seed 0: true w_d = 0.000; seed 9: w_d = 0.045). There, 1-4 particles get the decoy label, and their mean lies far outside the decoy box, so all 20 candidates miss. It also happens a few times when the true decoy sits near the box edge (seed 1, n1 about 35). The fallback is a valid MH step on the same target, so the output stays correct. In those rounds c just mixes more slowly. W and B fallbacks never fired.
- Ambiguity, Card 1 freeze option ("skip the swap move"): I read it literally. When step M fires with c and w frozen and the 1/2 coin picks swap, nothing happens. So b_indep runs with probability p_mode/2 per sweep in freeze mode. Both readings are valid samplers of P(b | c, w, x). This only affects the smoke test.
- Implementation choices that leave the cards' maths unchanged:
  - mh_tuned picks all move types in advance with one rng.choice call. This is valid because the moves never depend on the state, but it uses random numbers in a different order than a per-step draw would.
  - With K = 0 particles, b_indep proposes b' = b, which does nothing.
  - gibbs_rb, mh_tuned and reference_long add their own folder to sys.path so they can import gibbs_da, because bench.py loads sampler files by path.
- Timing noise: the load average was about 3 during my runs, from processes the sandbox doesn't show me. In the first gibbs_da smoke run, one round took 1.74 s (mean 0.49). The rerun reported above gave 0.338-0.365 s for every round. Also, the first sampler call in a fresh process was once about 0.97 s against 0.35 s afterwards (warm-up). bench.py times the first 20 seeds from a cold start, so its mean may come out slightly high.
- Ellipse time does not grow simply with the number of rows: 0.055 s on 8000 rows (gibbs_rb), 0.035 s on 12000 rows (mh_tuned). It is small either way.

NEXT:
- Reporter: run bench.py on gibbs_da, gibbs_rb and mh_tuned (all accept start, so R-hat can use spread-out starts). Run reference_long too, labelled "reference, not a candidate (speed fails by design)". At about 3.4 s per round it takes roughly 3 min for 300 rounds on 6 cores, plus the 20-round timing run (~70 s) and 120 diagnostic chains. Please do the single-core timing while the machine is idle.
- Lead: gibbs_rb returns 8000 rows (4 per label draw). Its rows are correlated in groups of 4 through z, so its ESS per row is not comparable one-to-one with the other samplers.
- To read the C-fallback counters after any run: `gibbs_da.counts` (shared by gibbs_rb and reference_long).
