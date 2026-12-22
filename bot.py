"""The Bayesian bot: samples the posterior, then picks its ellipse and goal p."""

import config as C
import ellipse
import inference
import school


def points(ell):
    """Points for a successful dig: the smaller the dug area, the more points."""
    # The overhead stops tiny digs from paying a jackpot, no dig earns more than 280 points
    return school.area() / (ellipse.area(ell) + C.SCORE_OVERHEAD)


def choose_p(gap, rounds_left):
    """Returns the bot's probability goal, gap = bot's score - player's score"""
    # rounds_left also counts the current round, so it is 1 in the last round
    if rounds_left <= C.BOT_LAST_ROUNDS:
        # Close: a smaller ellipse earns more, so a hit is likely to give the lead
        if abs(gap) < C.BOT_CLOSE_GAP:
            return C.BOT_P_SMALL
        # A little behind: hit as often as possible, to catch up when the player misses
        # Ahead: a miss is the only danger, so play safe
        if -C.BOT_BEHIND_GAP < gap < 0 or gap >= C.BOT_AHEAD_GAP:
            return C.BOT_P_WIDE
    return C.BOT_P


def decide(particles, rng, bot_score, player_score, rounds_left):
    """Returns (ellipse, p, samples).

    The bot digs the smallest ellipse with P(bomb inside | x) = p,
    where p depends on the score and the rounds left (see choose_p).

    Old strategy (commented out below):
    For each goal p in BOT_P_LEVELS the bot finds the smallest ellipse with
    P(bomb inside | x) = p. Expected points of that choice = p * points(ellipse).
    Rule:
      - not behind: play safe, p = 0.9
      - behind: take the safest p whose expected points, repeated over the
        remaining rounds, would close the gap; if none does, take the riskiest.
    """
    """ 
    samples = inference.metropolis_hastings(particles, rng)
    options = [(p, ellipse.min_area_ellipse(samples, p)) for p in C.BOT_P_LEVELS]

    # Players' expected score at the end of all rounds 
    player_total = player_score * C.ROUNDS / max(1, (C.ROUNDS - rounds_left))
    deficit = player_score - bot_score
    if deficit <= 0:
        p, ell = options[0]
    else:
        p, ell = options[-1]                       # default: riskiest
        for q, e in options:                       # safest first
            # This doesn't take into effect that the user will also be gaining points during rounds_left.
            if q * points(e) * rounds_left + bot_score >= player_total:
                p, ell = q, e
                break
    return ell, p, samples
    """
    
    # Draw possible bomb positions from the posterior (implemented in inference.py)
    samples = inference.gibbs_sampler(particles, rng)

    # Pick the goal, then the smallest ellipse that reaches it
    p = choose_p(bot_score - player_score, rounds_left)
    ell = ellipse.min_area_ellipse(samples, p)

    return ell, p, samples
