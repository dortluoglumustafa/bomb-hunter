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

Two samplers draw from this posterior:
  gibbs_sampler         used by the bot, more accurate (compared in experiments/stage1/REPORT.md)
  metropolis_hastings   the old one, still used by simulate.py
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
    """Returns True if the decoy centre c lies inside the decoy box (c can also be many centres, one per row)"""
    x0, y0, x1, y1 = C.DECOY_BOX
    x, y = c[..., 0], c[..., 1] # the ... makes it work for one point or many
    return (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)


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


def starting_guess(pts, rng):
    """Returns a sensible first guess (b, c, w) for the samplers"""
    # A sensible one saves time, since the walk doesn't have to search for the good area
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
    # b is the point outputting the best P(b,c,w|x)
    b = max(cands, key=lambda bb: log_posterior(bb, c, w, pts)).copy()
    return b, c, w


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
    if start is None:
        b, c, w = starting_guess(pts, rng)
    else:
        # Giving a start together with moves=("b", "b_jump") freezes c and w at known values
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


# Gibbs sampler
# The hard part of the posterior is that we don't know which source each particle came from
# So we guess that too: every particle gets a label, 0 = bomb, 1 = decoy, 2 = background
# Once the labels are known, b, c and w each follow a well-known distribution
# Then we can draw them directly, instead of taking small random steps like Metropolis-Hastings
#
# The method (data augmentation) is from Tanner & Wong (1987) and Diebolt & Robert (1994)


# Example output for 5 particles with labels [0, 0, 2, 1, 0]:
# n = [3, 1, 1], bomb_mean = mean of particles 0, 1 and 4, decoy_mean = particle 3
def draw_labels(pts, b, c, w, rng):
    """Draws a source for each particle, returns the size of each group and the two cluster means"""
    # How well does each source explain each particle?
    from_bomb = w[0] * gauss2d(pts, b, C.SIGMA_BOMB)
    from_decoy = w[1] * gauss2d(pts, c, C.SIGMA_DECOY)
    total = from_bomb + from_decoy + w[2] / C.FIELD_AREA

    # One random number in [0, 1) per particle picks its label
    # e.g. with chances 0.7, 0.2, 0.1: below 0.7 is bomb, below 0.9 is decoy, the rest is background
    u = rng.random(len(pts))
    labels = np.where(u < from_bomb / total, 0,
                      np.where(u < (from_bomb + from_decoy) / total, 1, 2))

    # An empty group has no mean
    n = np.bincount(labels, minlength=3)
    bomb_mean = pts[labels == 0].mean(axis=0) if n[0] > 0 else None
    decoy_mean = pts[labels == 1].mean(axis=0) if n[1] > 0 else None
    return n, bomb_mean, decoy_mean


def draw_weights(n, w, rng):
    """Draws the weights w, given the size of each group"""
    # Given the labels, w follows a Dirichlet distribution: bigger groups get bigger weights
    # Draw again until the bomb's weight is allowed (same rule as in world.py)
    for _ in range(C.GIBBS_TRIES):
        new_w = rng.dirichlet(1 + n)
        if new_w[0] >= C.W_BOMB_MIN and np.all(new_w > 0):
            return new_w

    # Backup, when almost no particle is labelled as bomb: one Metropolis-Hastings step
    wb, wd = w[:2] + rng.normal(0, C.STEP_W, 2)
    new_w = np.array([wb, wd, 1 - wb - wd])
    if np.any(new_w <= 0) or wb < C.W_BOMB_MIN:
        return w
    if np.log(rng.random()) < (n * np.log(new_w)).sum() - (n * np.log(w)).sum():
        return new_w
    return w


def draw_centre(n, mean, old, sigma, inside, rng):
    """Draws the centre of a cluster (b or c), given the n particles that belong to it"""
    # The centre is close to the mean of its particles, and more particles make it more certain
    # Draw some candidates, and take the first one inside the allowed area
    sd = sigma / np.sqrt(n)
    cands = mean + sd * rng.standard_normal((C.GIBBS_TRIES, 2))
    ok = inside(cands)
    if ok.any():
        return cands[np.argmax(ok)] # argmax gives the position of the first True

    # Backup, when the mean is far outside the allowed area: one Metropolis-Hastings step
    new = old + sd * rng.standard_normal(2)
    if not inside(new):
        return old
    log_ratio = (((old - mean) ** 2).sum() - ((new - mean) ** 2).sum()) / (2 * sd ** 2)
    return new if np.log(rng.random()) < log_ratio else old


def in_school(points):
    """Returns True for each point (one per row, or a single one) inside the school"""
    return school.contains(points[..., 0], points[..., 1])


# Example output for GIBBS_DRAWS = 4 (a nan row means that no point inside the school was found):
# [[40.3, 37.1], [39.6, 37.8], [39.9, 36.4], [40.8, 37.5]]
def draw_spread_samples(n, mean, rng):
    """Returns GIBBS_DRAWS bomb positions given the labels, spread evenly instead of fully at random"""
    # Each row alone is a correct random draw of b
    # But together they clump less, so the same number of samples describes the posterior better
    # The method is stratified sampling, from McKay, Beckman & Conover (1979)
    draws = C.GIBBS_DRAWS

    # No particle is labelled as bomb, so the bomb could be anywhere in the school
    if n == 0:
        return school.sample_uniform(rng, draws)
    sd = C.SIGMA_BOMB / np.sqrt(n)

    # Evenly spaced directions, all turned by the same random angle
    # Distances: cut [0, 1) into equal slices and take one random number u from each
    # sqrt(-2 log(1 - u)) turns u into the distance of a Gaussian point (Box & Muller, 1958)
    angles = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(draws) / draws
    u = (rng.permutation(draws) + rng.random(draws)) / draws
    distances = sd * np.sqrt(-2 * np.log1p(-u))
    rows = mean + distances[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])

    # Points outside the school must be replaced, not just dropped
    # Dropping them would give too little weight to labels that put the bomb near a wall
    outside = np.flatnonzero(~in_school(rows))
    if len(outside) == 0:
        return rows

    # Draw the replacements in batches that double in size, one by one would be very slow
    # Stop when we have enough points inside the school, or after too many tries
    found = np.empty((0, 2))
    size = 4 * len(outside)
    tries_left = C.GIBBS_TRIES * size
    while len(found) < len(outside) and tries_left > 0:
        size = min(size, tries_left)
        cands = mean + sd * rng.standard_normal((size, 2))
        found = np.concatenate([found, cands[in_school(cands)]])
        tries_left -= size
        size *= 2

    # Rows that got no replacement stay nan, gibbs_sampler fills them
    found = found[:len(outside)]
    rows[outside] = np.nan
    rows[outside[:len(found)]] = found
    return rows


def big_jump(pts, b, c, w, rng, frozen):
    """Tries to move the guess to a completely different area, returns the new or the old (b, c, w)"""
    # Drawing b, c and w from the labels can't fix a big confusion, such as b sitting on the decoy
    # The labels would keep agreeing with the wrong guess, so we need moves that ignore them
    nb, nc, nw = b, c, w
    log_correction = 0.0
    if rng.random() < 0.5:
        # Exchange the bomb and the decoy, as in metropolis_hastings
        if frozen:
            return b, c, w
        nb, nc, nw = c, b, w[[1, 0, 2]]
    else:
        # Jump next to a random particle
        # Crowded places are proposed more often, so going there and coming back aren't equally likely
        # Unlike in metropolis_hastings, q doesn't cancel out: we have to add log q(b) - log q(nb)
        nb = pts[rng.integers(len(pts))] + C.SIGMA_BOMB * rng.standard_normal(2)
        log_correction = (np.log(gauss2d(pts, b, C.SIGMA_BOMB).mean())
                          - np.log(gauss2d(pts, nb, C.SIGMA_BOMB).mean()))

    # Accept or reject, the same rule as in metropolis_hastings
    log_ratio = log_posterior(nb, nc, nw, pts) - log_posterior(b, c, w, pts) + log_correction
    if np.log(rng.random()) < log_ratio:
        return nb, nc, nw
    return b, c, w


# Example output, one (x, y) bomb position per row (GIBBS_SWEEPS * GIBBS_DRAWS rows):
# [[40.1, 37.2],
#  [39.8, 36.5],
#  [40.6, 37.9]]
def gibbs_sampler(pts, rng, start=None):
    """Returns an array of bomb positions drawn from P(b | x)"""
    # checks.py gives its own start, then c and w stay frozen at these known values
    frozen = start is not None
    b, c, w = start if frozen else starting_guess(pts, rng)
    out = []

    # One sweep renews everything once: labels, w, b and c
    for sweep in range(C.GIBBS_BURN_IN + C.GIBBS_SWEEPS):
        n, bomb_mean, decoy_mean = draw_labels(pts, b, c, w, rng)

        # Save several bomb positions for these labels, they don't affect the walk itself
        keep = sweep >= C.GIBBS_BURN_IN
        if keep:
            rows = draw_spread_samples(n[0], bomb_mean, rng)

        # Draw w and b given the labels
        # An empty bomb group tells us nothing, so then b is anywhere in the school
        if not frozen:
            w = draw_weights(n, w, rng)
        if n[0] > 0:
            b = draw_centre(n[0], bomb_mean, b, C.SIGMA_BOMB, in_school, rng)
        else:
            b = school.sample_uniform(rng)[0]

        # Fill the missing rows with the walk's own b, which is also a correct draw
        if keep:
            rows[np.isnan(rows[:, 0])] = b
            out.append(rows)

        # Draw c given the labels, the same way as b
        if not frozen:
            if n[1] > 0:
                c = draw_centre(n[1], decoy_mean, c, C.SIGMA_DECOY, in_decoy_box, rng)
            else:
                x0, y0, x1, y1 = C.DECOY_BOX
                c = rng.uniform((x0, y0), (x1, y1))

        if rng.random() < C.GIBBS_JUMP:
            b, c, w = big_jump(pts, b, c, w, rng, frozen)
    return np.concatenate(out)
