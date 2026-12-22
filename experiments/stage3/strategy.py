"""Stage 3 strategy: the bot's goal p from the score gap and the rounds left.

choose_p(gap, rounds_left)         the robust DP table (strategy.json, made by run_dp.py)
choose_p_simple(gap, rounds_left)  a few thresholds that follow the table's shape
gap = bot_score - player_score before the round, rounds_left = 10 in the first round and 1 in the last (as in game.py).
"""

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Load the robust table once
# table[rounds_left - 1][i + N] is the p for gaps in [i*h, (i+1)*h); zero_gap[rounds_left - 1] is the p for a gap of exactly 0
with open(os.path.join(HERE, "strategy.json")) as f:
    _S = json.load(f)
H, N = _S["h"], _S["N"]


def choose_p(gap, rounds_left):
    """Returns the robust table's p for this gap and rounds left"""
    # Exactly level scores (the start, or every round so far equal) have their own entry
    if gap == 0:
        return _S["zero_gap"][rounds_left - 1]
    # Gaps beyond the table clamp to its edge (they can't be reached in 10 rounds anyway)
    cell = min(max(math.floor(gap / H), -N), N - 1)
    return _S["table"][rounds_left - 1][cell + N]


def choose_p_simple(gap, rounds_left):
    """Returns the simple rule's p: 0.85, except in the last 5 rounds when the game is close"""
    if rounds_left <= 5:
        # Level or nearly level: a smaller ellipse, so a hit gives a lead
        if abs(gap) < 40:
            return 0.70
        # A little behind: the widest ellipse, which hits in the rounds where the opponent misses
        if -100 < gap <= -40:
            return 0.95
        # Ahead: a safe ellipse that keeps the lead
        if gap >= 60:
            return 0.90
    return 0.85


# --- Cycle 2 candidates: good under both opponent models (nested and independent hits), no lock-in ---
# Neither candidate ever plays 0.5, 0.7 or 0.9, the model opponents' own p's,
# so it can never copy the opponent's ellipse to freeze the gap (a quirk of the nested model only)

# Load candidate A's table once (made by run_robust.py), same layout as strategy.json
with open(os.path.join(HERE, "strategy_c2.json")) as f:
    _S2 = json.load(f)


def choose_p_lockfree(gap, rounds_left):
    """Returns the p of the lock-free DP table for the independent-hit opponent mix (candidate A)"""
    if gap == 0:
        return _S2["zero_gap"][rounds_left - 1]
    cell = min(max(math.floor(gap / _S2["h"]), -_S2["N"]), _S2["N"] - 1)
    return _S2["table"][rounds_left - 1][cell + _S2["N"]]


def choose_p_simple_both(gap, rounds_left):
    """Returns the p of the lock-free simple rule (candidate B): 0.85, except in the last 3 rounds when the game is close"""
    if rounds_left <= 3:
        # Level or nearly level: a smaller ellipse, so a hit gives a lead
        if abs(gap) < 30:
            return 0.65
        # A little behind, or ahead: the widest ellipse
        # behind, it hits in the rounds where the opponent misses; ahead, it rarely misses
        if -100 < gap <= -30 or gap >= 60:
            return 0.95
    return 0.85
