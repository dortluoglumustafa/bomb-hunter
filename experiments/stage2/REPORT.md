# Stage 2 report: the scoring rule (Gate 2)

Lead, 2026-12-22. Sampler: gibbs_rb_strat_max_v2 (Stage 1). Data: the 300 screening rounds, with 19 values of p per round.

The Lead recomputed every best p, value, band and spread below from `rounds.npz` with their own code. Seed 77 at p = 0.3 was re-run and re-scored from scratch; area, m_p and hit matched exactly.

## How to read it
- **Expected points** per round = m_p × (points on a hit) + (1 − m_p) × (points on a miss), averaged over 300 rounds, with 95% bands. Here m_p is the true chance that the ellipse holds the bomb, taken from the reference. The dots are the actual hit/miss averages, shown as a check.
- **A rule rewards skill** if its curve peaks at a middle p and the best p adapts to the round. It **rewards gambling** if the curve peaks near p = 0.

![curves](curves.png)
![sensitivity](sensitivity.png)

| Rule | Points | Best p (near-equal range) | Expected at best | Per-round best p, median (10-90%) | Round-to-round spread at best p (sd / mean) | Highest score in one round |
|---|---|---|---|---|---|---|
| R1 current | S/A on a hit | 0.05 or lower (0.05-0.15) | 1133 ± 67 | 0.05 (0.05-0.05) | 5.2 | unbounded |
| R2 log | log2(S/A) on a hit | 0.95 or higher (0.90-0.95) | 8.0 ± 0.1 | 0.95 (0.95-0.95) | 0.27 | about 15 |
| R3 capped | min(S/A, 1000) on a hit | 0.70 (0.65-0.80) | 549 ± 19 | 0.65 (0.40-0.85) | 0.69 | 1000 |
| R4 overhead | S/(A + 1 m²) on a hit | 0.65 (0.55-0.75) | 411 ± 14 | 0.60 (0.50-0.70) | 0.79 | 1679 |
| R5 stake | +S/A on a hit, −S/A on a miss | 0.80 (0.75-0.85) | 437 ± 26 | 0.80 (0.80-0.80) | 1.36 | unbounded either way |

S = school area = 1679 m², A = dug area.

## Note per rule
- **R1, the current rule.** Its curve falls steadily as p rises, so the best play is a tiny ellipse.
  - The analyst proved this for any shape of posterior: under S/A, a safer dig never earns more on average.
  - Results are mostly luck. At p = 0.05 the bot scores 0 in 96% of rounds and a jackpot in the rest (sd 5 times the mean).
  - This is why the old bot ended up on low p.
- **R2, log.** The curve keeps rising up to p = 0.95, so the best play is always the biggest, safest ellipse. Points barely vary (sd 0.27 of the mean), so there's little tension and every round looks alike.
- **R3, capped.** It peaks in the middle, but it has a kink: every ellipse of 1.68 m² or less pays the same 1000.
  - At p = 0.70, the bot hits the cap in 30% of rounds.
  - So good play often reduces to "dig exactly 1.68 m²", whatever the posterior.
- **R4, overhead.** Smooth, peaking at a middle p, and the best p adapts to the round (0.50-0.70).
  - No jackpots: one round pays at most 1679.
  - Its one constant sets how cautious the best play is. An overhead of 0.5 m² gives a best p of 0.55, 1 m² gives 0.65, and 2 m² gives 0.75.
- **R5, stake.** It peaks at 0.80 and rewards knowing your odds, but a miss costs as much as a hit pays.
  - A small missed ellipse can cost thousands (−21143 expected at p = 0.05), and totals can go negative.
  - Its best p never changes from round to round.

## Caveats
- **The actual hits come out a little above the predicted chance at middle p,** by +0.01 to +0.06. They go beyond the noise band only at p = 0.45 and 0.80, both borderline.
  - Stage 1 saw the same small excess: hit rates at 50% were 0.52-0.55, on both screening and confirmation.
  - **Possible cause, not verified:** the game drops particles that land off the field, but the bot's likelihood ignores this. That would make the bot's posterior slightly off.
  - If the excess is real, the curves are slightly too pessimistic at middle p. The order of the rules wouldn't change.
- **R1 and R2 peak at the edge of the tested range,** so their true best p lies outside 0.05-0.95.
- **The curves only cover the bot playing alone.** How the human player fares under each rule is Stage 3 (the opponent model).

## Decision for the human (Gate 2)
**Which scoring rule should the game use?**
- **My recommendation: R4 with an overhead of 1 m².**
  - It is the only rule whose curve is smooth, peaks at a middle p, has no jackpots or negative scores, and lets the best p change with the round.
  - The overhead is a design knob: a smaller value rewards bolder digs.
- If you prefer to keep the current rule (R1), Stage 3 will optimise for it anyway, but the bot's best play will stay "gamble small".

Files: rules.md, rules.py, rounds.py, rounds.npz, curves.py, curves.json, curves.png, sensitivity.png; board/reports/s2-c1-scoring-analyst.md and s2-c2-scoring-analyst.md.

## Decision (Gate 2)
The human picked **R4 with its constant set so the bot's best p is about 0.85**. The constant was measured on a 0.01 grid of p (`rounds_fine.npz`, `final_rule.py`) and recomputed by the Lead:

**Final rule: points = S / (A + 6 m²) on a hit, 0 on a miss**, at most 280 per round.

| | Value |
|---|---|
| Best p | 0.849 (bootstrap 0.844-0.855); every c from 5.5 to 6.75 m² gives a best p of 0.84-0.86 |
| Expected points at p = 0.85 | 155 per round |
| Per-round best p | 0.76-0.90 (10th-90th percentile) |
| Flatness of the top | p = 0.80-0.90 are within about 1% of the best |

![final rule](final_rule.png)
