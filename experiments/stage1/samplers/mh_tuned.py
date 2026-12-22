"""Card 3 (stage 1, cycle 1): the baseline Metropolis-Hastings, tuned during burn-in.

Changes from inference.metropolis_hastings:
  (a) each block's step shape (b, c, (wb, wd)) is learned in 3 burn-in phases, then frozen
  (b) more steps move b (40% instead of 1/6)
  (c) the uniform jumps are replaced by a jump of b to near a random particle
  (d) every step is kept (no thinning)

Sources: adaptive Metropolis, Haario, Saksman & Tamminen (2001, Bernoulli);
optimal scale 2.38^2 / d, Roberts & Rosenthal (2001, Statistical Science);
adapting only during burn-in keeps the chain exact, Andrieu & Thoms (2008, §2);
thinning wastes information, Geyer (1992), MacEachern & Berliner (1994).
The jump-to-particle and swap moves are shared with Card 1 (gibbs_da.py).
"""

import os
import sys

import numpy as np

# bench.py loads this file by path, so make its neighbour gibbs_da.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import gibbs_da  # noqa: E402
import inference  # noqa: E402

# Fixed move probabilities (renormalised if only some moves are used)
PROBS = {"b": 0.40, "c": 0.20, "w": 0.25, "b_indep": 0.10, "swap": 0.05}

# Small term added to each learned covariance, and the range its step sizes are clipped to
EPS = {"b": 1e-4, "c": 1e-2, "w": 1e-6}
CLIP = {"b": (0.05, 3.0), "c": (0.2, 10.0), "w": (0.003, 0.2)}


def tuned_cholesky(states, block):
    """Returns the Cholesky factor of a new proposal covariance, learned from one phase of a block's states"""
    # Optimal random-walk scale for a near-Gaussian 2-D target: 2.38^2 / 2 times its covariance
    cov = 2.38 ** 2 / 2 * np.cov(states, rowvar=False) + EPS[block] * np.eye(2)

    # Clip the eigenvalues, so a phase that jumped between clusters
    # or barely moved can't give absurd step sizes
    lo, hi = CLIP[block]
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, lo ** 2, hi ** 2)
    return np.linalg.cholesky(vecs @ np.diag(vals) @ vecs.T)


def sample(pts, rng, moves=tuple(PROBS), start=None, n_samples=12000, n_phases=3, phase_len=1000):
    """Returns an array (n_samples, 2) of bomb positions drawn from P(b | x), by MH with tuned step shapes"""
    b, c, w = gibbs_da.get_start(pts, rng, start)
    logp = inference.log_posterior(b, c, w, pts)

    # Starting step shapes: the baseline's round steps
    chol = {"b": C.STEP_B * np.eye(2), "c": C.STEP_C * np.eye(2), "w": C.STEP_W * np.eye(2)}

    # The moves never depend on the state, so all of them can be picked in advance
    probs = np.array([PROBS[m] for m in moves])
    burn_in = n_phases * phase_len
    total = burn_in + n_samples
    move_ids = rng.choice(len(moves), size=total, p=probs / probs.sum())

    phase_states = {k: np.empty((phase_len, 2)) for k in chol}
    out = np.empty((n_samples, 2))

    for step in range(total):
        move = moves[move_ids[step]]

        # Make the new guess; only b_indep has a Hastings term, the other moves are symmetric
        nb, nc, nw = b, c, w
        log_hastings = 0.0
        if move == "b":
            nb = b + chol["b"] @ rng.standard_normal(2)
        elif move == "c":
            nc = c + chol["c"] @ rng.standard_normal(2)
        elif move == "w":
            # Move (wb, wd) together, the background gets the rest
            wb, wd = w[:2] + chol["w"] @ rng.standard_normal(2)
            nw = np.array([wb, wd, 1 - wb - wd])
        elif move == "b_indep":
            nb, log_hastings = gibbs_da.propose_b_indep(pts, b, rng)
        elif move == "swap":
            nb, nc, nw = c, b, w[[1, 0, 2]]

        # Accept or reject (log_posterior gives -inf for impossible guesses)
        new_logp = inference.log_posterior(nb, nc, nw, pts)
        if np.log(rng.random()) < new_logp - logp + log_hastings:
            b, c, w, logp = nb, nc, nw, new_logp

        if step < burn_in:
            # Store this phase's states (repeats included)
            i = step % phase_len
            phase_states["b"][i], phase_states["c"][i], phase_states["w"][i] = b, c, w[:2]
            # At the end of a phase, learn new step shapes from it
            if i == phase_len - 1:
                chol = {k: tuned_cholesky(phase_states[k], k) for k in chol}
        else:
            # After burn-in the step shapes are frozen, so this is an ordinary MH chain
            out[step - burn_in] = b
    return out
