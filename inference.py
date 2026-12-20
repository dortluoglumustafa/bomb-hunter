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
    """Returns how likely each point is, if it came from a round cloud (2-D Gaussian) around the centre"""
    d2 = ((pts - centre) ** 2).sum(axis=1) # squared distance of each point to the centre
    # High near the centre, almost 0 far away
    # sigma says how wide the cloud is
    return np.exp(-d2 / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)


def in_decoy_box(c):
    """Returns True if the decoy centre c lies inside the decoy box"""
    x0, y0, x1, y1 = C.DECOY_BOX
    return x0 <= c[0] <= x1 and y0 <= c[1] <= y1


# This is the score of one guess (b, c, w): the higher, the better it explains the particles
# The scores are only useful for comparing guesses, since the constant P(x) is missing
def log_posterior(b, c, w, pts):
    """Returns log P(b, c, w | x) + constant, or -inf if the guess is impossible"""
    """Σ log[w_b N(xi; b, 2.5^2) + w_d N(xi; c, 7^2) + w_u / 7500)] + constant (-inf if impossible otherwise unknown)"""
    # Prior: what we know before seeing the particles
    # Every allowed value is equally likely (same rules as in world.py), which only adds a constant
    # So all the prior does here is rule out impossible guesses
    if (not school.contains(b[0], b[1]) or not in_decoy_box(c)
            or np.any(w <= 0) or w[0] < C.W_BOMB_MIN):
        return -np.inf

    # Likelihood: how well does the guess explain each particle?
    # A particle came from ONE of the three sources, but we don't know which
    # So we add up the three possibilities, each multiplied by its weight
    per_particle = (w[0] * gauss2d(pts, b, C.SIGMA_BOMB)
                    + w[1] * gauss2d(pts, c, C.SIGMA_DECOY)
                    + w[2] / C.FIELD_AREA)

    # Particles are independent once (b, c, w) is known, so we should multiply their values
    # But multiplying many tiny numbers can round down to 0, so we add their logs instead
    return np.log(per_particle).sum()


# The idea: walk randomly through the guesses (b, c, w), and stay longer at the better ones
# Then the places we visited are samples from the posterior
#
# The method is from Sewell: random moves §14.5.2, accepting or rejecting them §14.5.4
#
# Example output (n_samples = 3), one (x, y) bomb position per row:
# [[40.1, 37.2],
#  [40.1, 37.2],    the same row again: the new guess was rejected
#  [39.6, 38.0]]
def metropolis_hastings(pts, rng, moves=("b", "b_jump", "c", "c_jump", "w", "swap"),
                        start=None, n_samples=C.MCMC_SAMPLES,
                        burn_in=C.MCMC_BURN_IN, thin=C.MCMC_THIN):
    """Returns an array (n_samples, 2) of bomb positions drawn from P(b | x).
    
    Our log_posterior parameters are (b,c,w). Therefore we will do our MCMC over s = (b,c,w) triplets.
    We propose a new z, either accepts it as s_{k+1} = z or reject and recount s_k as s_{k+1} = s_k.
    Through this algorithm we create a Markov Chain which in the long run simulates the actual posterior PDF.
    But we are computationally limited, therefore there will be some inaccuracy, and having a nice beginning point 
    will be helpful. To reduce this inaccuracy, we burnoff the first few thousand.
    Some theorem states that lim k->inf P(s_k@a|x) = P((b,c,w)@a|x) (posterior PDF).
    """
    # Choose the starting guess
    # A sensible one saves time, since the walk doesn't have to search for the good area
    if start is None:
        # Start the decoy in the middle of its box
        x0, y0, x1, y1 = C.DECOY_BOX
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        w = np.array([0.4, 0.3, 0.3])            # any w with w_b >= W_BOMB_MIN

        # Try every particle inside the school as the bomb position
        # If there are none, try 50 random points of the school instead
        cands = pts[school.contains(pts[:, 0], pts[:, 1])]
        if len(cands) == 0:
            cands = school.sample_uniform(rng, 50)

        # Keep the candidate with the best score
        # b is the point outputting the best P(b,c,w|x)
        b = max(cands, key=lambda bb: log_posterior(bb, c, w, pts)).copy()
    else:
        # checks.py gives its own start and moves, to freeze c and w at known values
        b, c, w = (np.array(v, dtype=float) for v in start)

    logp = log_posterior(b, c, w, pts) # score of the current guess
    out = []

    # We keep only every thin-th step after the burn-in
    # So we need n_samples * thin steps to collect n_samples
    total = burn_in + n_samples * thin
    for step in range(total):
        # Pick a random move
        # Small steps explore the area around the current guess
        # Jumps can reach a far away area, that small steps would never get to
        # len(moves) is 6
        # a random whole number: 0, 1, 2, 3, 4, 5 is chosen
        # our move is either b, b_jump, c, c_jump, w or swap
        move = moves[rng.integers(len(moves))]

        # Make the new guess (nb, nc, nw)
        # It starts equal to the old one, and the move changes only one of the three (swap changes all)
        nb, nc, nw = b, c, w
        if move == "b":
            nb = b + rng.normal(0, C.STEP_B, 2) # small step of the bomb
        elif move == "b_jump":
            nb = school.sample_uniform(rng)[0] # jump anywhere in the school
        elif move == "c":
            nc = c + rng.normal(0, C.STEP_C, 2) # small step of the decoy
        elif move == "c_jump":
            x0, y0, x1, y1 = C.DECOY_BOX
            nc = rng.uniform((x0, y0), (x1, y1)) # jump anywhere in the decoy box
        elif move == "w":
            # Change the bomb's and the decoy's weights
            # The background gets the rest, so that they still sum to 1
            wb, wd = w[:2] + rng.normal(0, C.STEP_W, 2)
            nw = np.array([wb, wd, 1 - wb - wd])
        elif move == "swap":
            # Exchange the bomb and the decoy, together with their weights
            # Sometimes the walk confuses the two clusters, with b on the decoy and c on the bomb
            # Moving only one of them leaves a cluster unexplained, so it would stay stuck there
            nb, nc, nw = c, b, w[[1, 0, 2]]

        new_logp = log_posterior(nb, nc, nw, pts)

        # Accept or reject the new guess
        # A better guess is always accepted, a worse one only sometimes
        # e.g. if it is 4 times less likely, it is accepted 25% of the time
        # Comparing only the two scores is enough, because going there is as likely as coming back
        # normally acceptance probability p = 1 ∧ P(z)q(s_k|z)/ (P(s_k)q(z|s_k)) (P here is posterior)
        # But because q is defined symmetrical they cancel out so 
        # p = 1 ∧ P(z) / P(s_k)
        # equivalent to choosing a ~ U[0,1] and looking if a < P(z)/P(s_k)
        # ie. log(a) < log(P(z)) - log(P(s_k))
        if np.log(rng.random()) < new_logp - logp:
            b, c, w, logp = nb, nc, nw, new_logp

        # Save the current b, also when the new guess was rejected
        # Then the OLD value is saved again, and this repetition is essential:
        # it is how likely places get more samples
        # We don't save c and w: ignoring them leaves us with samples of b alone, P(b | x)
        # Ignoring c and w is the whole point of MCMC where we avoid analytical integration over dcdw.
        # MCMC enabled us to calculate P(b|x) through Bayes formula without actually integrating.
        if step >= burn_in and (step - burn_in) % thin == 0:
            out.append(b)
    return np.array(out)
