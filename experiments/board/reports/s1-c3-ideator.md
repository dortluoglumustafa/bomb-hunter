ROLE / TASK:   Ideator, Stage 1 cycle 3 (last cycle). New sampler cards that could beat gibbs_rb_strat_max (0.0019 ± 0.0001) by more than ~0.0002, or match it at lower cost, while passing hit at 0.9 ≥ 0.85 and ≤ 1.0 s.

DONE:
- experiments/board/ideas.md: added "## Cycle 3" with **2 cards** (Cards 8 and 9), not 4, plus a list of the other ideas considered, with reasons for leaving them out. Earlier cycles are untouched.
- No code written.

RESULT:

| Rank | Name | What | Rows | Est. s/round | Expected outcome |
|---|---|---|---|---|---|
| 1 | gibbs_rb_strat_xl | strat chain, 4000 sweeps, m = 20 (thin wrapper) | 80000 | ≈ 0.75 (fall back to m = 16 if > 0.85) | −0.0002 to −0.0004 vs strat_max: near the margin, uncertain |
| 2 | gibbs_rb_strat_lean | strat chain, 2000 sweeps, m = 20 (thin wrapper) | 40000 | ≈ 0.38 | ≈ equal to strat_max at ~60% of the time; also tells whether more label sets still matter |

Where the remaining 0.0019 comes from:
- Reference noise (SE 0.0011-0.0018 per round). No sampler can remove it.
- The leftover small-ellipse bias (≈ −0.001). The floor rows show it too, and it shrinks with rows (≈ n^−0.8). That points to the min-area fit, not the sampler.
- A small rest of sampler noise.

Only more rows touch the second item inside Stage 1's scope (Card 8). The direct fix is the out-of-scope split_fit_ellipse card from cycle 2.

Left out, with reasons (details in ideas.md):
- Stratifying C/W: no effect on the b rows.
- Low-discrepancy rotation across sweeps: valid and free, but the expected gain is well under the margin.
- Antithetic label draws and vectorised multi-chain: only useful if Card 9 shows the number of label sets still matters.

CONFIDENCE:
- Cost estimates come from measured numbers: ellipse ≈ 3.3 µs per row (0.082 s at 24000, 0.134 s at 40000), sampler ≈ 0.47 s per 4200 sweeps, nearly independent of m. They have not been timed at m = 20.
- Both cards reuse the already verified strat chain and draw function, with new settings only. They add no new maths, so the risk of a correctness bug is low.
- The gain estimate for Card 8 is an extrapolation of the floor's row curve. It is not measured.

PROBLEMS / HONEST ASSESSMENT:
- The room left is about the size of the margin. I expect at most one card (Card 8) to beat strat_max, and only narrowly. A card that does not beat it would be the stop-early signal of TEAM.md §4.
- These differences don't matter for play. At 0.0019, a "90%" ellipse truly holds about 89.9%, a "50%" one about 49.9%. The screening hit-rate interval is ±3.5 points. A gain of 0.0002-0.0004 is far below anything a player or the bot's points could feel.
- Suggestion for the Lead, decision for the human: at Gate 1, weigh simplicity and speed among samplers within ~0.0005 of each other. That is why Card 9 is worth running: if it matches strat_max, it is the cheaper choice.
- Many samplers have now been compared on the same screening seeds. Picking the best of them on those seeds slightly favours whichever was lucky there, so the confirmation-seed run at Gate 1 is the real test. It needs the reference v2 built for seeds 10000-10999 first (see s1-c2-reporter PROBLEMS).

NEXT:
- Implementer: two thin wrappers around the strat_max code, with (n_sweeps, m) = (4000, 20) and (2000, 20). Time Card 8 first and apply its over-budget rule (m = 16 if > 0.85 s).
- Reporter: `bench.py <file> --reference v2 --compare gibbs_rb_strat_max` for both. Report the paired differences vs strat_max and the per-p biases.
- How to read the results:
  - Card 9 within ±0.0002 of strat_max means the number of label sets no longer matters, and Stage 1 is done apart from Gate 1.
  - Card 9 clearly worse means only faster sweeps could help further, which is beyond the cycle limit.
  - Card 8 beating the margin makes it the top candidate. Otherwise strat_max (or lean, if equal) stays.
