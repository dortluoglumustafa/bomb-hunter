"""Stage 3 step 2 (Strategist): backward recursion over (gap, rounds_left) on the joint one-round points in results/joint.npz.

The gap state:
  - one special state Z = "gap exactly 0" (the start, and after rounds where both players scored the same)
  - cells i = ..., -1, 0, 1, ... of width h, cell i holds the gaps in [i*h, (i+1)*h), stored at its centre (i + 1/2) * h
A round adds d = bot points - opponent points (same row of joint.npz, so their correlation is kept):
  - from Z: d == 0 stays in Z, any other d goes to the cell floor(d / h), so the sign of the gap is never lost
  - from cell i: the new gap (i + 1/2) h + d goes to the cell holding it, i + floor(1/2 + d / h)
Win = final gap > 0 (cells i >= 0), tie = final state Z, loss = cells i < 0.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OPPONENTS = (0.5, 0.7, 0.9)       # the agreed opponent types p_o
ROUNDS = 10                       # config.ROUNDS
MAX_ROUND = 280.0                 # one round scores at most S / c = 279.9
P_POINTS = 0.85                   # Stage 2 best p for points, used to break exact ties between p's
TOL = 1e-9                        # p's whose value is within this of the best count as equally good

# Load the rounds: one row = one equally likely round, one column per p
_d = np.load(os.path.join(HERE, "results", "joint.npz"))
PS = np.round(_d["p"], 2)
X = _d["points_virtual"].reshape(-1, len(PS))          # [120000, 19]
COL = {float(p): j for j, p in enumerate(PS)}

# Tie-break order: when several p's are equally good, take the one nearest the points-best p
# (this only matters where the match is already decided, or where p's are exactly equal)
PREF = np.argsort(np.abs(PS - P_POINTS), kind="stable")


def diffs(p_o):
    """Round gap change d = bot points - opponent points, [rows, 19 bot p's], for an opponent digging the p_o ellipse"""
    return X - X[:, [COL[p_o]]]


# Per seed: hit rate over the 400 virtual bombs, and the points of a hit (S / (A + c), one ellipse per seed and p)
HIT_RATE = _d["hit_virtual"].mean(axis=1)                # [300 seeds, 19]
HIT_POINTS = _d["S"] / (_d["area"] + _d["c"])            # [300 seeds, 19]
MODELS = ("nested", "independent")


def atoms(p_o, j, model):
    """Possible values of d for bot p index j and their probabilities: (d, weights)

    nested:      bot and opponent from the same row (same virtual bomb), as in joint.npz
    independent: same seed (same ellipses), but the opponent's hit comes from an independent virtual bomb,
                 so per seed d has 4 values: both miss 0, bot only +vb, opponent only -vo, both vb - vo
    """
    if model == "nested":
        d = diffs(p_o)[:, j]
        return d, np.full(len(d), 1 / len(d))
    o = COL[p_o]
    qb, qo = HIT_RATE[:, j], HIT_RATE[:, o]
    vb, vo = HIT_POINTS[:, j], HIT_POINTS[:, o]
    d = np.concatenate([np.zeros_like(vb), vb, -vo, vb - vo])
    w = np.concatenate([(1 - qb) * (1 - qo), qb * (1 - qo), (1 - qb) * qo, qb * qo]) / len(vb)
    return d, w


class Grid:
    """Transition kernels of every bot p on a gap grid of step h, for one opponent mix

    model = "nested" (default, the joint.npz rows), "independent", or "both" (each type under each model, equally mixed)
    """

    def __init__(self, h, opp_types, model="nested"):
        self.h = h
        self.M = int(np.ceil(MAX_ROUND / h)) + 1              # largest cell jump in one round
        self.N = int(np.ceil(ROUNDS * MAX_ROUND / h)) + 2     # cells -N .. N-1 cover every reachable gap
        n_p = len(PS)
        # Kernels, averaged over the opponent types in the mix (one type = a fixed opponent)
        #   cell[j, m + M] = P(cell jump m | bot p j), z_cell[j, k + M] = P(Z -> cell k), z_stay[j] = P(d == 0)
        self.cell = np.zeros((n_p, 2 * self.M + 1))
        self.z_cell = np.zeros((n_p, 2 * self.M + 1))
        self.z_stay = np.zeros(n_p)
        # Every (type, model) pair of the mix is one equally likely component
        components = [(p_o, m) for p_o in opp_types for m in (MODELS if model == "both" else (model,))]
        for p_o, m in components:
            for j in range(n_p):
                d, w = atoms(p_o, j, m)
                jump = np.floor(0.5 + d / h).astype(int)
                self.cell[j] += np.bincount(jump + self.M, weights=w, minlength=2 * self.M + 1)
                nz = d != 0
                k = np.floor(d[nz] / h).astype(int)
                self.z_cell[j] += np.bincount(k + self.M, weights=w[nz], minlength=2 * self.M + 1)
                self.z_stay[j] += w[~nz].sum()
        self.cell /= len(components)
        self.z_cell /= len(components)
        self.z_stay /= len(components)
        # FFT of the flipped kernels, so one expectation over all cells is one product
        # E[V(i + m)] summed over m is a correlation, which is a convolution with the flipped kernel
        self.n_fft = 2 * self.N + 4 * self.M + 1
        self.kf = np.fft.rfft(self.cell[:, ::-1], self.n_fft, axis=1)
        # Cell index i sits at position i + N in the value arrays
        self.centres = (np.arange(-self.N, self.N) + 0.5) * h

    def expect(self, V, VZ, pad_lo, pad_hi):
        """E[V_next] for every bot p: returns ([19, cells] from each cell, [19] from Z)"""
        # Cells outside the grid are unreachable from gap 0; pad them as a sure loss / win (or 0 for ties)
        Vpad = np.concatenate([np.full(self.M, pad_lo), V, np.full(self.M, pad_hi)])
        full = np.fft.irfft(np.fft.rfft(Vpad, self.n_fft)[None, :] * self.kf, self.n_fft, axis=1)
        Q = full[:, 2 * self.M: 2 * self.M + 2 * self.N]
        # From Z: stay in Z with P(d == 0), else land in cell k
        QZ = self.z_stay * VZ + self.z_cell @ Vpad[self.N: self.N + 2 * self.M + 1]
        return Q, QZ

    def terminal(self):
        """Final values: (win per cell, win at Z, tie per cell, tie at Z)"""
        win = (np.arange(-self.N, self.N) >= 0).astype(float)
        return win, 0.0, np.zeros(2 * self.N), 1.0

    def optimise(self, banned=()):
        """Backward DP: best p index per (rounds_left, cell) and at Z, and the win value V[n] (rounds_left = n)

        banned: p values the bot may not play (for example the opponent types, so no lock-in is possible)
        """
        ban = [COL[float(p)] for p in banned]
        V, VZ, _, _ = self.terminal()
        pol = np.zeros((ROUNDS + 1, 2 * self.N), dtype=int)
        polZ = np.zeros(ROUNDS + 1, dtype=int)
        values = {0: (V, VZ)}
        for n in range(1, ROUNDS + 1):
            Q, QZ = self.expect(V, VZ, 0.0, 1.0)
            # A banned p can never be the best
            Q[ban], QZ[ban] = -1.0, -1.0
            pol[n] = pick(Q)
            polZ[n] = pick(QZ[:, None])[0]
            V = Q[pol[n], np.arange(2 * self.N)]
            VZ = QZ[polZ[n]]
            values[n] = (V, VZ)
        return pol, polZ, values

    def evaluate(self, policy):
        """Exact P(win) and P(tie) from gap 0 over all 10 rounds; policy(n, gaps) -> p index, gaps = cell centres or 0.0 for Z"""
        V, VZ, T, TZ = self.terminal()
        for n in range(1, ROUNDS + 1):
            # The same p is used for the win and the tie recursion
            pc = policy(n, self.centres)
            pz = int(policy(n, np.array([0.0]))[0])
            Q, QZ = self.expect(V, VZ, 0.0, 1.0)
            R, RZ = self.expect(T, TZ, 0.0, 0.0)
            idx = np.arange(2 * self.N)
            V, VZ = Q[pc, idx], QZ[pz]
            T, TZ = R[pc, idx], RZ[pz]
        return float(VZ), float(TZ)


def pick(Q):
    """Index of the best p in each column of Q [19, cells]; exact ties go to the p nearest 0.85"""
    best = Q.max(axis=0)
    ok = Q[PREF] >= best - TOL                     # rows in preference order
    return PREF[np.argmax(ok, axis=0)]


def table_policy(pol, polZ, h_table, N_table):
    """Turns a DP table (step h_table) into policy(n, gaps), which is how choose_p reads it"""
    def policy(n, gaps):
        cell = np.clip(np.floor(gaps / h_table).astype(int), -N_table, N_table - 1) + N_table
        out = pol[n][cell]
        out[gaps == 0] = polZ[n]                   # exact 0 is the Z state
        return out
    return policy


def fixed_policy(p):
    """Policy that always plays p"""
    j = COL[p]
    return lambda n, gaps: np.full(len(gaps), j)
