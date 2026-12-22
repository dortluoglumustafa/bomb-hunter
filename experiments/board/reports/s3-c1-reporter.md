ROLE / TASK:   Reporter, Stage 3 step 1. Joint one-round points distributions of the bot (19 p values) and the three opponent types (p_o = 0.5 / 0.7 / 0.9), screening seeds 0-299. Sampler gibbs_rb_strat_max_v2. Rule S / (A + 6 m²) on a hit, 0 on a miss. No strategy computed. Confirmation seeds not touched.

DONE:
- experiments/stage3/joint.py: builds each round as in Stage 1/2, fits the 19 ellipses, draws K = 400 virtual bombs per seed from reference_v2 (rng [s, 3001]), records the hits and the points. Run as `run 0 150`, `run 150 300` (Pool(6), 122 s and 135 s), then `merge`.
- experiments/stage3/joint_summary.py: the checks and the summary.
- experiments/stage3/results/joint.npz (20 MB): seeds, p, K, c, S, area [300,19], params [300,19,5], hit_virtual [300,400,19] bool, hit_real [300,19] bool, points_virtual [300,400,19], points_real [300,19]. The chunk files are in results/chunks/.
- experiments/stage3/results/summary.json, experiments/stage3/README.md (describes the file).

RESULT:

Checks (pass/fail)
| # | Check | Result | Pass |
|---|---|---|---|
| 1 | Areas equal stage2/rounds.npz (all 19 p, so 0.5, 0.7 and 0.9 too), all 300 seeds | exactly equal | PASS |
| 2 | hit_real equals rounds.npz hit | exactly equal | PASS |
| 3 | Virtual hit rate minus mean m_p, each p (binomial noise of K draws) | −0.0021 to +0.0004; within noise at 19/19 p | PASS |
| 4 | Virtual hit rate minus p, each p (95% band over seeds) | −0.003 to −0.001; within the band at 10/19 p | see note |
| 5 | Mean virtual points at p = 0.85 vs Stage 2 (154.58) | 154.49 ± 3.21; paired diff −0.09 ± 0.40 | PASS |

Note on 4: the virtual rate equals mean m_p within noise (check 3). The gap to p comes from the known small "too small" bias of the ellipses (mean m_p − p = −0.001 to −0.002, Stage 1), plus a −0.001 virtual-draw offset that is shared across p because every p uses the same bombs. It is tiny (0.3 points of hit rate at most).

Points per round, by p (virtual bombs: 300 x 400 rounds; ± = 95% over seeds)
| p | mean | ± | sd | P(0) | p10 | median | p90 | real-bomb mean ± |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 13.4 | 0.4 | 59.3 | 0.951 | 0 | 0 | 0 | 11.9 ± 6.3 |
| 0.10 | 26.4 | 0.5 | 80.4 | 0.903 | 0 | 0 | 0 | 34.3 ± 10.2 |
| 0.15 | 39.3 | 0.6 | 94.5 | 0.853 | 0 | 0 | 265.0 | 47.0 ± 11.5 |
| 0.20 | 51.7 | 0.7 | 104.3 | 0.803 | 0 | 0 | 263.9 | 58.4 ± 12.4 |
| 0.25 | 63.7 | 0.7 | 111.2 | 0.752 | 0 | 0 | 262.9 | 68.4 ± 12.9 |
| 0.30 | 75.2 | 0.8 | 115.7 | 0.702 | 0 | 0 | 261.2 | 78.0 ± 13.2 |
| 0.35 | 85.9 | 1.0 | 118.3 | 0.653 | 0 | 0 | 258.6 | 92.8 ± 13.6 |
| 0.40 | 96.3 | 1.1 | 119.3 | 0.603 | 0 | 0 | 256.6 | 107.1 ± 13.7 |
| 0.45 | 106.2 | 1.3 | 118.8 | 0.553 | 0 | 0 | 253.4 | 119.8 ± 13.5 |
| 0.50 (opp) | 115.4 | 1.4 | 117.1 | 0.503 | 0 | 0 | 250.8 | 127.4 ± 13.2 |
| 0.55 | 123.8 | 1.6 | 114.1 | 0.453 | 0 | 192.1 | 247.9 | 132.9 ± 12.7 |
| 0.60 | 131.9 | 1.9 | 109.9 | 0.402 | 0 | 196.4 | 244.4 | 141.5 ± 12.2 |
| 0.65 | 138.8 | 2.1 | 104.6 | 0.352 | 0 | 197.5 | 240.8 | 144.3 ± 11.6 |
| 0.70 (opp) | 144.9 | 2.4 | 98.2 | 0.302 | 0 | 194.2 | 236.4 | 153.4 ± 10.6 |
| 0.75 | 149.6 | 2.7 | 90.7 | 0.252 | 0 | 189.5 | 231.7 | 157.0 ± 9.7 |
| 0.80 | 153.1 | 2.9 | 82.0 | 0.202 | 0 | 183.8 | 225.5 | 161.2 ± 8.5 |
| 0.85 | 154.5 | 3.2 | 72.0 | 0.151 | 0 | 177.5 | 218.4 | 158.9 ± 7.7 |
| 0.90 (opp) | 152.8 | 3.5 | 61.0 | 0.102 | 0 | 168.0 | 209.8 | 151.8 ± 7.0 |
| 0.95 | 145.2 | 3.8 | 48.4 | 0.051 | 89.8 | 152.1 | 195.4 | 144.3 ± 5.6 |

The opponent types' own distributions are the rows marked (opp): mean 115.4 / 144.9 / 152.8 for p_o = 0.5 / 0.7 / 0.9. Real-bomb means agree with the virtual means within their (wide) bands at every p.

Bot against each opponent type: correlation of round points, and P(bot > opp) / P(tie) / P(bot < opp)
| bot p | vs 0.5: corr | > / = / < | vs 0.7: corr | > / = / < | vs 0.9: corr | > / = / < |
|---|---|---|---|---|---|---|
| 0.05 | 0.23 | .049/.503/.448 | 0.15 | .049/.302/.650 | 0.07 | .049/.102/.849 |
| 0.10 | 0.33 | .097/.503/.400 | 0.21 | .097/.302/.601 | 0.10 | .097/.102/.801 |
| 0.15 | 0.42 | .147/.503/.350 | 0.27 | .147/.302/.551 | 0.13 | .147/.102/.751 |
| 0.20 | 0.50 | .197/.503/.300 | 0.32 | .197/.302/.501 | 0.15 | .197/.102/.701 |
| 0.25 | 0.58 | .248/.503/.249 | 0.37 | .248/.302/.451 | 0.18 | .248/.102/.650 |
| 0.30 | 0.65 | .298/.503/.199 | 0.43 | .298/.302/.401 | 0.21 | .298/.102/.600 |
| 0.35 | 0.73 | .347/.503/.151 | 0.48 | .347/.302/.351 | 0.24 | .347/.102/.551 |
| 0.40 | 0.82 | .397/.503/.100 | 0.53 | .397/.302/.301 | 0.27 | .397/.102/.501 |
| 0.45 | 0.90 | .447/.502/.051 | 0.59 | .447/.302/.251 | 0.30 | .447/.102/.451 |
| 0.50 | 1.00 | 0/1/0 | 0.66 | .497/.302/.201 | 0.34 | .497/.102/.401 |
| 0.55 | 0.90 | .050/.453/.497 | 0.73 | .547/.302/.152 | 0.37 | .547/.102/.351 |
| 0.60 | 0.82 | .101/.402/.497 | 0.81 | .598/.302/.100 | 0.42 | .598/.102/.300 |
| 0.65 | 0.74 | .151/.352/.497 | 0.89 | .648/.302/.050 | 0.47 | .648/.102/.250 |
| 0.70 | 0.66 | .201/.302/.497 | 1.00 | 0/1/0 | 0.54 | .698/.102/.200 |
| 0.75 | 0.58 | .251/.252/.497 | 0.89 | .050/.252/.698 | 0.61 | .748/.102/.150 |
| 0.80 | 0.50 | .301/.202/.497 | 0.78 | .100/.202/.698 | 0.71 | .798/.102/.100 |
| 0.85 | 0.42 | .352/.151/.497 | 0.66 | .150/.151/.698 | 0.83 | .849/.102/.049 |
| 0.90 | 0.34 | .401/.102/.497 | 0.54 | .200/.102/.698 | 1.00 | 0/1/0 |
| 0.95 | 0.23 | .452/.051/.497 | 0.39 | .251/.051/.698 | 0.78 | .051/.051/.898 |

Mean gap bot − opp per round (from summary.json): the best bot p is 0.85 against every type (+39.1 vs 0.5, +9.6 vs 0.7, +1.7 vs 0.9). Against p_o = 0.9, bot p = 0.80-0.90 are all within ±2 points of the opponent.

CONFIDENCE:
- Verified: identical areas and real hits to stage2/rounds.npz at all 19 p and 300 seeds. Seed 77 checked by hand before the full run (areas and hits identical). Virtual hit rates equal m_p within binomial noise at every p. Points at 0.85 reproduce Stage 2 (paired −0.09 ± 0.40). Max points 279.16 ≤ S/c = 279.88. Areas rise with p on every seed.
- Intervals on means are taken over the 300 per-seed means, because the 400 virtual bombs of a seed share one ellipse and are not independent. The sd, P(0) and percentiles are pooled over all 120000 (seed, bomb) rounds.
- Not tested: confirmation seeds (by design); other opponent models; any strategy.

PROBLEMS:
- None blocking. The virtual hit rate sits 0.001-0.003 below p (check 4). This is the known slight under-coverage of min_area_ellipse, not a fault in joint.py: the virtual rates match m_p.
- Real-bomb means sit above the virtual means at middle p (for example 127 vs 115 at p = 0.5). This is the Stage 2 caveat (actual hits a little above m_p). The difference is within the real-bomb bands, which are wide (n = 300).

NEXT (for the Strategist):
- Use points_virtual[s, k, :] as one equally likely round (120000 rounds). The bot's column p and the opponent's column p_o come from the same row, which keeps their correlation.
- The ellipses are almost exactly nested. A smaller-p ellipse hits while a larger-p ellipse misses in only 0.04% of the smaller-p hits. When both players hit, the one with the smaller p always scores more (smaller area). So, in effect:
  - With p < p_o, the bot wins the round when it hits, ties at 0 when the opponent misses, and loses otherwise.
  - With p > p_o, it is the other way round.
- Points depend on the round through the area: a hit scores from 44 to 279 (at p = 0.95, 59-213 for the 1st-99th percentile; at p = 0.05, 266-279), not a fixed amount. The score-gap grid needs to resolve that.
- The real-bomb columns (points_real, hit_real) are a check, not a training set.
