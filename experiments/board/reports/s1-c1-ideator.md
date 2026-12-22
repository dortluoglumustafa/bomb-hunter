ROLE / TASK:   Ideator, Stage 1 cycle 1. Propose up to 4 ranked sampler ideas for P(b | x) that keep the 90% ellipse calibrated and fit in 1.0 s per round.

DONE:
- experiments/board/ideas.md: created, with heading "## Cycle 1" and 4 cards (3 candidates + 1 reference run). Each card has exact steps: proposals, acceptance ratios with Hastings terms, starting values, and a freeze option for the smoke test.
- No code written.

RESULT (ranked cards):

| Rank | Name | Idea | Expected cost / round | Expected effect |
|---|---|---|---|---|
| 1 | gibbs_da | Gibbs with a source label per particle: z, then (w, b, c) drawn exactly given z; plus a swap / jump-to-particle MH move with prob 0.25 per sweep | ~0.3-0.5 s (4200 sweeps) | ESS well above 1000 of 4000 (baseline 210) |
| 2 | gibbs_rb | Card 1, but m = 4 independent b draws from P(b given z, x) per sweep, 2000 sweeps, 8000 plain samples | ~0.2-0.35 s | higher ESS per second than Card 1 |
| 3 | mh_tuned | Baseline MH with step shapes learned in burn-in then frozen, more b moves, jump-to-particle instead of uniform jumps, no thinning (12000 samples) | ~0.55 s | ESS ~2-4x baseline |
| 4 | reference_long | Card 1 run 10x longer (40000 sweeps). Reference only, fails the speed rule by design | ~3-5 s | near-exact hit rate and points for comparison |

All outputs are plain equally weighted b samples for ellipse.min_area_ellipse(samples, 0.9). No change outside the sampler is needed. A true Rao-Blackwell version (feeding conditional Gaussians to a weighted ellipse) was deliberately not proposed, because it would change ellipse.py.

CONFIDENCE:
- Checked by reasoning against inference.py, world.py, config.py, school.py and ellipse.py: given the labels, b, c and w factor apart. b given z is a Gaussian (mean of the bomb-labelled particles, sd s1/sqrt(n0)) cut to the school. c given z is a Gaussian cut to the box. w given z is a Dirichlet(1+n0, 1+n1, 1+n2) cut to w0 >= 0.2. So steps W, B and C form one exact block draw. The fallback MH steps are valid because whether a fallback is used depends only on the counts and fresh random numbers, never on the current state.
- The Hastings term of the jump-to-particle proposal is q(b) = mean_j N(b; x_j, s1^2), as written in the cards.
- Not verified: all costs and ESS numbers are estimates. No code was run.
- I could not read the Sewell PDF. WebFetch returned only compressed binary, and the PDF reader needs poppler, which is not installed. So I cite the literature instead (Tanner & Wong 1987; Diebolt & Robert 1994; Haario et al. 2001; Gelfand & Smith 1990), plus Sewell §14.5.4 for the general MH rule that inference.py already cites.

PROBLEMS:
- **Metric caution for the Lead (important):** better samplers may score fewer points. Points = S / A, and the 90% ellipse is the minimum-area fit over the samples. With few effective samples, that search tends to fit the sample noise: the area comes out smaller and the coverage lower. Also, 1/A is convex, so noise in A raises its mean. A noisier sampler can therefore earn more points, as long as it stays above the 85% floor. A better sampler can push the hit rate toward 90% and earn slightly fewer points. The baseline's 88.3% (below 90%) fits this pattern but is also within chance (CI 84.7-91.9%). Card 4 (reference_long) exists to separate the two effects. I suggest judging candidates by points together with how close the hit rate is to 90%, and comparing both with the reference. Changing the judging rule is the Lead's/human's decision, not mine.
- Parallel tempering was deferred. Mode confusion is rare in the baseline, and tempering would split the time budget across several chains.

NEXT:
- Implementer: build in rank order. Card 2 reuses Card 1's chain, so build Card 1 first. Card 4 is Card 1 with longer settings. For the smoke test, use the `freeze_cw=True` keyword (Cards 1, 2, 4) or `moves=("b", "b_indep")` (Card 3) together with `start=(true b, true c, true w)`. Accept `start=(b, c, w)` in all cards so the bench's R-hat uses spread-out starts. Please time the ellipse on 8000 and 12000 rows, and report how often the rejection fallbacks fire (expected near 0).
- Reporter: label reference_long as "reference, not a candidate (speed fails by design)". Report its hit rate and points next to the others.
- Ideator, cycle 2: depends on ESS and hit-rate results. Possible follow-ups: tempering only if confusion persists, and better use of the spare time budget.
