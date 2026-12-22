"""The five Stage 2 scoring rules (see rules.md). Each returns (points on a hit, points on a miss) for dug areas A."""

import os
import sys

import numpy as np

# The game files live two folders up, make them importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import school  # noqa: E402

S = school.area()     # school area, 1679.3 m²


def r1_current(A):
    """R1: school area / dug area, nothing on a miss (the game today)"""
    return S / A, np.zeros_like(A)


def r2_log(A):
    """R2: halvings of the school area down to the dug area, never below 0"""
    return np.maximum(0.0, np.log2(S / A)), np.zeros_like(A)


def r3_cap(A, cap=1000.0):
    """R3: school area / dug area, capped at `cap` points"""
    return np.minimum(S / A, cap), np.zeros_like(A)


def r4_overhead(A, a0=1.0):
    """R4: every dig counts `a0` m² bigger"""
    return S / (A + a0), np.zeros_like(A)


def r5_stake(A):
    """R5: win school area / dug area on a hit, lose the same on a miss"""
    return S / A, -S / A


# The approved rules with their approved constants (cap 1000, overhead 1 m²)
RULES = {
    "R1 S/A": r1_current,
    "R2 log2(S/A)": r2_log,
    "R3 min(S/A, 1000)": r3_cap,
    "R4 S/(A + 1 m²)": r4_overhead,
    "R5 ±S/A": r5_stake,
}

# Sensitivity variants: R3 with other caps, R4 with other overheads
VARIANTS = {
    "R3 cap 500": lambda A: r3_cap(A, 500.0),
    "R3 cap 1000": lambda A: r3_cap(A, 1000.0),
    "R3 cap 2000": lambda A: r3_cap(A, 2000.0),
    "R4 A0 0.5 m²": lambda A: r4_overhead(A, 0.5),
    "R4 A0 1 m²": lambda A: r4_overhead(A, 1.0),
    "R4 A0 2 m²": lambda A: r4_overhead(A, 2.0),
}

# Gate 2 choice: R4 with the overhead c that puts the bot's best p near 0.85
# c comes from the scan in final_rule.py (smooth best p 0.849 at c = 6 m², screening seeds)
C_FINAL = 6.0
FINAL = {
    "R4 final S/(A + 6 m²)": lambda A: r4_overhead(A, C_FINAL),
}
