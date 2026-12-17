"""The Bayesian bot: samples the posterior, then picks its ellipse and goal p."""

import config as C
import ellipse
import inference
import school


def points(ell):
    """Points for a successful dig: inversely proportional to the dug area."""
    return school.area() / ellipse.area(ell)


def decide(particles, rng, bot_score, player_score, rounds_left):
    """Returns (ellipse, p, samples).

    For each goal p in BOT_P_LEVELS the bot finds the smallest ellipse with
    P(bomb inside | x) = p. Expected points of that choice = p * points(ellipse).
    Rule:
      - not behind: play safe, p = 0.9
      - behind: take the safest p whose expected points, repeated over the
        remaining rounds, would close the gap; if none does, take the riskiest.
    """
    samples = inference.metropolis_hastings(particles, rng)
    options = [(p, ellipse.min_area_ellipse(samples, p)) for p in C.BOT_P_LEVELS]

    deficit = player_score - bot_score
    if deficit <= 0:
        p, ell = options[0]
    else:
        p, ell = options[-1]                       # default: riskiest
        for q, e in options:                       # safest first
            if q * points(e) * rounds_left >= deficit:
                p, ell = q, e
                break
    return ell, p, samples
