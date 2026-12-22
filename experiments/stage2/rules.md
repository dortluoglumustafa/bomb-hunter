# Stage 2: proposed scoring rules (step 1, for the human to approve)

Scoring analyst, 2026-12-21. Nothing in this file was simulated. The sampler was not run.

## Notation
- A = dug area (m²), the ellipse's full area π·a·b, as `ellipse.area` gives it today.
- S = school area = 1679.3 m² (`school.area()`, read back from the Stage 1 bench: points × area).
- found = 1 if the bomb is inside the dug ellipse, else 0.
- p = the bot's goal probability. The bot digs the smallest ellipse with P(bomb inside | x) = p.
- Every rule is applied the same way to the bot and the player (`bot.points` is used for both in `game.py`).

## Why the current rule rewards gambling (checked on paper)

**Gaussian case.** Say the bomb's posterior is a 2-D Gaussian with covariance Σ.
- The smallest region holding probability p is the ellipse (x−μ)ᵀΣ⁻¹(x−μ) ≤ r².
- r² is χ²(2)-distributed, so P(r² ≤ t) = 1 − e^(−t/2), which gives r² = −2 ln(1 − p).
- The area is π √det Σ · r² = k · (−ln(1 − p)), with k = 2π √det Σ.
- So the expected points are E(p) = p · S / A(p) = (S/k) · f(p), with f(p) = p / (−ln(1 − p)).
- Since −ln(1−p) = p + p²/2 + p³/3 + … ≥ p, f(p) ≤ 1, and f → 1 as p → 0.
- −ln(1−p) is convex and starts at 0, so −ln(1−p)/p rises with p. That means f falls with p.
- Values: f(0.05) = 0.975, f(0.5) = 0.721, f(0.9) = 0.391, f(0.95) = 0.317.
- So the claim holds. The expected points are largest as p → 0, and they stay bounded (the limit is S/k). A 5% dig is worth about 2.5 times a 90% dig.

**Any posterior shape (stronger).**
- For the exact smallest region (the highest-density region), A'(p) = 1/h(p), where h is the posterior density on the region's edge.
- Every point inside has density ≥ h, so p ≥ h·A.
- That gives d/dp (p/A) = (A − p/h)/A² ≤ 0.
- So under S/A, a smaller p never lowers the expected points, whatever the posterior looks like. Gambling is the best play for an expected-points maximiser. Restricting the region to an ellipse only makes this approximate.

## How the expected curves below were predicted
These are not simulated. I used the Gaussian formula A(p) = k·(−ln(1−p)) for each of the 300 screening rounds, with k taken from that round's recorded 90% area in `stage1/results/gibbs_rb_strat_max_v2.json` (k = A₉₀ / 2.303; the median A₉₀ is 3.67 m²). Then I averaged over the rounds. The real curves will differ wherever the posterior is not Gaussian: the school wall cuts it, and on 6 of 300 rounds the decoy holds more than 5% of the mass.

| p | 0.05 | 0.2 | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 | Best p (mean curve) | Best p per round (5% / 50% / 95% of rounds) |
|---|---|---|---|---|---|---|---|---|---|
| R1 S/A | 1144 | 1052 | 847 | 682 | 583 | 459 | 372 | → 0 | 0.01 / 0.01 / 0.01 |
| R2 log₂(S/A) | 0.7 | 2.4 | 5.3 | 6.8 | 7.5 | 7.9 | 8.0 | 0.94 | 0.93 / 0.94 / 0.95 |
| R3 min(S/A, 1000) | 50 | 200 | 469 | 549 | 535 | 451 | 370 | 0.72 | 0.33 / 0.65 / 0.89 |
| R4 S/(A + 1 m²) | 77 | 242 | 396 | 407 | 386 | 336 | 290 | 0.64 | 0.46 / 0.61 / 0.72 |
| R5 ±S/A | −20591 | −3156 | 0 | 390 | 438 | 408 | 353 | 0.81 | 0.81 / 0.81 / 0.81 |

(Check: R1 at p = 0.9 predicts 459. The Stage 1 bench measured 456 ± 34.)

---

## R1. Current rule: school area / dug area
- **Formula:** points = found · S / A
- **For the player:** "If the bomb is inside your ellipse you score school area divided by dug area, so a dig half as big is worth twice as much."
- **Expected curve:** highest at p → 0 (about 1140 at p = 0.05) and falling steadily to about 370 at p = 0.95. It rewards gambling, as shown above. The fall is gentle at small p and steep above about 0.6.
- **Problems in play:**
  - Unbounded points. A tiny ellipse on the densest spot pays thousands, so one lucky hit can decide a 10-round match.
  - The dominant strategy is to dig as small as you dare. The best play is "tiny dot on the peak", not "judge how sure you are".
  - The variance is huge at small p, so luck dominates.

## R2. Logarithmic: halvings of the dug area
- **Formula:** points = found · max(0, log₂(S / A))
- **For the player:** "If you find the bomb, you get 1 point for every time the school area can be halved before it is as small as your dig."
- **Expected curve:** near 0 at small p (p·log is small) and rising steeply up to about 0.7. Then a flat top from 0.85 to 0.95, peaking near 0.94 in almost every round. It rewards safe, high-confidence digs. Skill still counts, but gently: a dig twice as tight earns +1 point on a score of about 8.
- **Problems in play:**
  - Too forgiving of sloppy (large) ellipses. Digging 4 times too big costs only 2 of about 8 points, so the bot's precision is worth less, and the scores stay close.
  - The best p sits at the edge of the range (about 0.94), so "always dig ~95%" is close to dominant.
  - Small numbers (0 to about 12 per round). It could be shown ×10.
  - Still unbounded in principle, but it grows very slowly (a 1 mm² dig pays only 31).

## R3. Capped: school area / dug area, at most 1000
- **Formula:** points = found · min(S / A, 1000). The cap is reached at A = S/1000 = 1.68 m².
- **For the player:** "Same as now, but a dig smaller than 1.7 m² earns no extra points: the most you can score in one round is 1000."
- **Expected curve:** rises in a straight line (about 1000·p) while the ellipse is under the cap, then falls like R1. The mean curve peaks at about 0.7 (about 550). Each round's best p is where its ellipse just reaches 1.68 m². That is 0.65 in a typical round, 0.89 in a sharp round and 0.33 in a wide one. So a middle p is rewarded, and the bot must judge how sharp the round is.
- **Problems in play:**
  - A kink at the cap. The real decision becomes "place an ellipse of exactly 1.68 m² in the best spot". That is close to a dominant fixed size, and it shrinks the role of p.
  - The cap value (1000) is arbitrary, and it decides where the peak lands.

## R4. Digging overhead: every dig counts 1 m² bigger
- **Formula:** points = found · S / (A + A₀), with A₀ = 1 m²
- **For the player:** "If you find the bomb you score school area divided by (dug area + 1 m²), so shrinking a dig that is already tiny gains almost nothing."
- **Expected curve:** a smooth hump. About 77 at p = 0.05, a broad peak around p ≈ 0.6 to 0.65 (about 410), then down to about 290 at 0.95. Each round's best p moves with how sharp the posterior is (0.46 in wide rounds, 0.72 in sharp ones). So the bot is rewarded for judging its certainty round by round, not for a fixed p.
- **Problems in play:**
  - Points are bounded (at most S/A₀ = 1679), so there are no runaway scores.
  - The hump is broad: p = 0.5 to 0.8 are within about 7% of the peak, so the choice of p matters less than under R5.
  - A₀ is a tuning knob. A larger A₀ moves the peak to a lower p (exactly like digging cost).
  - It is a soft version of R3, without the kink.

## R5. Symmetric stake: win S/A on a hit, lose S/A on a miss
- **Formula:** points = S / A if found, −S / A if not (= (2·found − 1) · S / A)
- **For the player:** "Your dig is a bet: a small ellipse pays a lot if the bomb is inside but costs you just as much if it isn't."
- **Expected curve:** E = (S/k)·(2p − 1)/(−ln(1−p)).
  - Hugely negative at small p (about −20 000 at 0.05), zero at p = 0.5, a peak at p ≈ 0.81 (about 440), then a slow fall (about 350 at 0.95).
  - For a Gaussian posterior the best p does not depend on the round's width: it solves 2·(−ln(1−p)) = (2p−1)/(1−p), so p = 0.81 in every round.
  - It rewards calibration directly: knowing what 81% looks like.
- **Problems in play:**
  - Negative scores, and unbounded losses: a misclick with a tiny ellipse can lose thousands and end the match.
  - A player who is behind late in the match may still gamble on a tiny dig to swing the score (a bet with high variance). That is a Stage 3 question.
  - The plot needs a cut y-axis (for example from −500 up), or the low-p part hides the other rules.

---

## Not proposed
- **Distance-based partial credit** (for example S/A · exp(−d²/2σ²) on a miss, where d = the distance from the bomb to the ellipse). It softens misses, so small digs become even more attractive. That makes the gambling problem of R1 worse, and it is harder to explain.

## Suggestions for step 2 (for the Lead and the human)
- **Two estimators.** For each seed and p, I plan to compute the expected points from the reference posterior: m_p × (points if found) + (1 − m_p) × (points if missed), where m_p is the reference probability of the bot's ellipse (`stage1/reference_v2/`). The realised hit/miss average is reported next to it as a check. Under R1 at p = 0.05 the realised average alone would have a 95% band of about ±50% over 300 rounds.
- **Cost.** All rules share the same samples and ellipses, so plotting all 5 costs no more than plotting 1.
