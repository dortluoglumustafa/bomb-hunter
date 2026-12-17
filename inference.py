"""Bayesian inference for the bomb position, by Markov chain Monte Carlo.

Unknowns (Sewell's notation):
  theta = b            bomb position (what we want)
  phi   = (c, w)       decoy centre and mixture weights (nuisance)
Observed:
  x = particle positions x_1 .. x_K

Posterior, up to the unknown constant P(x):
  P(b, c, w | x)  ∝  P(b) P(c) P(w) * prod_k P(x_k | b, c, w)
with
  P(x_k | b, c, w) = w_b N(x_k; b, s1^2) + w_d N(x_k; c, s2^2) + w_u / |F|

We never compute P(x) (the hard integral). Metropolis-Hastings only ever needs
the RATIO of two posterior values, in which P(x) cancels.
"""

import numpy as np

import config as C
import school


def gauss2d(pts, centre, sigma):
    """Density of a round 2-D Gaussian N(centre, sigma^2 I) at each row of pts."""
    d2 = ((pts - centre) ** 2).sum(axis=1)               # squared distances
    return np.exp(-d2 / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)


def in_decoy_box(c):
    x0, y0, x1, y1 = C.DECOY_BOX
    return x0 <= c[0] <= x1 and y0 <= c[1] <= y1


def log_posterior(b, c, w, pts):
    """log P(b, c, w | x) + constant. Returns -inf where the prior is zero."""
    # Prior: b uniform on school, c uniform on box, w uniform on the part of
    # the simplex where w_b >= W_BOMB_MIN. Flat priors only contribute a
    # constant, so all they do here is rule out impossible values.
    if (not school.contains(b[0], b[1]) or not in_decoy_box(c)
            or np.any(w <= 0) or w[0] < C.W_BOMB_MIN):
        return -np.inf
    # Likelihood: each particle came from ONE of three sources, we don't know
    # which, so we add the three possibilities (marginalisation rule).
    per_particle = (w[0] * gauss2d(pts, b, C.SIGMA_BOMB)
                    + w[1] * gauss2d(pts, c, C.SIGMA_DECOY)
                    + w[2] / C.FIELD_AREA)
    # Particles are independent given (b, c, w): multiply, i.e. add logs.
    return np.log(per_particle).sum()


def metropolis_hastings(pts, rng, moves=("b", "b_jump", "c", "c_jump", "w"),
                        start=None, n_samples=C.MCMC_SAMPLES,
                        burn_in=C.MCMC_BURN_IN, thin=C.MCMC_THIN):
    """Returns an array (n_samples, 2) of bomb positions drawn from P(b | x).

    Each step picks one move at random (Sewell §14.5.2, random combination).
    Every move proposes a new value with a SYMMETRIC proposal, q(new|old) =
    q(old|new), so the acceptance probability of §14.5.4 simplifies to
        p = min(1, P(new | x) / P(old | x)).
    Moves:
      b       small random step of b              (explores a peak)
      b_jump  b drawn uniformly on the school     (hops between peaks)
      c, c_jump  the same for the decoy centre
      w       small random step of the weights (w_b, w_d); w_u = 1 - w_b - w_d
    `moves` and `start` exist so checks.py can freeze c and w at known values.
    """
    # --- Starting point: a sensible guess saves burn-in time ---
    if start is None:
        x0, y0, x1, y1 = C.DECOY_BOX
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        w = np.array([0.4, 0.3, 0.3])            # any w with w_b >= W_BOMB_MIN
        # try every particle that lies in the school as the bomb; keep the best
        cands = pts[school.contains(pts[:, 0], pts[:, 1])]
        if len(cands) == 0:
            cands = school.sample_uniform(rng, 50)
        b = max(cands, key=lambda bb: log_posterior(bb, c, w, pts)).copy()
    else:
        b, c, w = (np.array(v, dtype=float) for v in start)

    logp = log_posterior(b, c, w, pts)
    out = []
    total = burn_in + n_samples * thin
    for step in range(total):
        move = moves[rng.integers(len(moves))]
        nb, nc, nw = b, c, w                     # proposal starts as a copy
        if move == "b":
            nb = b + rng.normal(0, C.STEP_B, 2)
        elif move == "b_jump":
            nb = school.sample_uniform(rng)[0]
        elif move == "c":
            nc = c + rng.normal(0, C.STEP_C, 2)
        elif move == "c_jump":
            x0, y0, x1, y1 = C.DECOY_BOX
            nc = rng.uniform((x0, y0), (x1, y1))
        elif move == "w":
            wb, wd = w[:2] + rng.normal(0, C.STEP_W, 2)
            nw = np.array([wb, wd, 1 - wb - wd])

        new_logp = log_posterior(nb, nc, nw, pts)
        # Accept with probability min(1, exp(new_logp - logp)).
        # (log of a uniform number < log-ratio  <=>  u < ratio)
        if np.log(rng.random()) < new_logp - logp:
            b, c, w, logp = nb, nc, nw, new_logp
        # If rejected, the chain stays put and the OLD value is recorded again.
        # That repetition is essential: it is how MH weights likely places.
        if step >= burn_in and (step - burn_in) % thin == 0:
            out.append(b)
    return np.array(out)
