"""Card 1 (stage 1, cycle 1): Gibbs sampling with a hidden source label for each particle.

Each particle k gets a label z_k: 0 = bomb, 1 = decoy, 2 = background.
Once the labels are known, b, c and w each follow a standard distribution
that can be drawn exactly, so every sweep gives an almost fresh b
instead of one small random-walk step.

One sweep = Z (labels), W (weights), B (bomb), C (decoy centre), M (mode move).

Sources: data augmentation for mixtures, Tanner & Wong (1987, JASA) and
Diebolt & Robert (1994, JRSS B); Gibbs as a special case of Metropolis-Hastings,
Gelman et al., BDA3 §11.1 and §11.3. The jump-to-particle move uses the general
MH rule with a Hastings term (Sewell §14.5.4), as in inference.py.
"""

import numpy as np

import config as C
import inference
import school

S1, S2 = C.SIGMA_BOMB, C.SIGMA_DECOY
WMIN = C.W_BOMB_MIN
TRIES = 20                      # rejection tries before a fallback step is used

# How often each fallback fired, added up over all calls (read by smoke.py)
# gibbs_rb.py adds its own "fill" counts to the same dict
counts = {"sweeps": 0, "w_fallback": 0, "b_fallback": 0, "c_fallback": 0,
          "fill_events": 0, "fill_rows": 0}


def default_start(pts, rng):
    """Returns the baseline's starting guess (b, c, w), the same as in inference.metropolis_hastings"""
    # Decoy in the middle of its box, any valid w
    x0, y0, x1, y1 = C.DECOY_BOX
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    w = np.array([0.4, 0.3, 0.3])

    # Best particle inside the school as the bomb, or the best of 50 random school points
    cands = pts[school.contains(pts[:, 0], pts[:, 1])]
    if len(cands) == 0:
        cands = school.sample_uniform(rng, 50)
    b = max(cands, key=lambda bb: inference.log_posterior(bb, c, w, pts)).copy()
    return b, c, w


def in_box(x, y):
    """True where (x, y) lies inside the decoy box (vectorised version of inference.in_decoy_box)"""
    x0, y0, x1, y1 = C.DECOY_BOX
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def uniform_box(rng):
    """Returns one point uniform in the decoy box"""
    x0, y0, x1, y1 = C.DECOY_BOX
    return rng.uniform((x0, y0), (x1, y1))


# Example output for 5 particles with labels [0, 0, 2, 1, 0]:
# n = [3, 1, 1], m0 = mean of particles 0, 1, 4, m1 = particle 3
def draw_labels(pts, b, c, w, rng):
    """Step Z: draws a source label for each particle; returns the counts n and the means m0, m1"""
    # How strongly each source explains each particle
    # The background term is never 0, so the sum is never 0
    r0 = w[0] * inference.gauss2d(pts, b, S1)
    r1 = w[1] * inference.gauss2d(pts, c, S2)
    total = r0 + r1 + w[2] / C.FIELD_AREA
    p0, p01 = r0 / total, (r0 + r1) / total

    # One uniform number per particle picks its label
    u = rng.random(len(pts))
    z = np.where(u < p0, 0, np.where(u < p01, 1, 2))

    # Counts and means of the bomb and decoy groups
    n = np.bincount(z, minlength=3)
    m0 = pts[z == 0].mean(axis=0) if n[0] > 0 else None
    m1 = pts[z == 1].mean(axis=0) if n[1] > 0 else None
    return n, m0, m1


def draw_w(n, w, rng):
    """Step W: draws w from Dirichlet(1 + n) cut to w0 >= W_BOMB_MIN (exact, or one MH step as fallback)"""
    # Rejection: the first draw with w0 >= WMIN is an exact draw from the cut Dirichlet
    for _ in range(TRIES):
        g = rng.dirichlet(1 + n)
        if g[0] >= WMIN and np.all(g > 0):
            return g

    # Fallback (only when n0 is tiny): one random-walk MH step on the same target
    # Valid because using it depends only on n and fresh random numbers, not on the current w
    counts["w_fallback"] += 1
    wb, wd = w[:2] + rng.normal(0, 0.05, 2)
    nw = np.array([wb, wd, 1 - wb - wd])
    if np.any(nw <= 0) or wb < WMIN:
        return w
    # L(w) = n0 log w0 + n1 log w1 + n2 log w2; the proposal is symmetric, so no Hastings term
    if np.log(rng.random()) < (n * np.log(nw)).sum() - (n * np.log(w)).sum():
        return nw
    return w


def draw_centre(n_k, mean, current, sigma, inside, draw_uniform, rng):
    """Steps B and C: draws a centre from N(mean, sigma^2 / n_k) cut to a region; returns (centre, used_fallback)"""
    # No particle in this group: the target is just uniform on the region
    if n_k == 0:
        return draw_uniform(rng), False

    # Rejection: the first of 20 candidates inside the region is an exact draw
    sd = sigma / np.sqrt(n_k)
    cand = mean + sd * rng.standard_normal((TRIES, 2))
    ok = inside(cand[:, 0], cand[:, 1])
    if ok.any():
        return cand[np.argmax(ok)], False

    # Fallback (mean far outside the region): one random-walk MH step on the same target
    # Valid for the same reason as in draw_w
    new = current + sd * rng.standard_normal(2)
    if not inside(new[0], new[1]):
        return current, True
    log_ratio = -(((new - mean) ** 2).sum() - ((current - mean) ** 2).sum()) * n_k / (2 * sigma ** 2)
    if np.log(rng.random()) < log_ratio:
        return new, True
    return current, True


def draw_b(n, m0, b, rng):
    """Step B: draws b given the labels, from N(m0, s1^2 / n0) cut to the school"""
    b, fell_back = draw_centre(n[0], m0, b, S1, school.contains,
                               lambda g: school.sample_uniform(g)[0], rng)
    counts["b_fallback"] += fell_back
    return b


def draw_c(n, m1, c, rng):
    """Step C: draws c given the labels, from N(m1, s2^2 / n1) cut to the decoy box"""
    c, fell_back = draw_centre(n[1], m1, c, S2, in_box, uniform_box, rng)
    counts["c_fallback"] += fell_back
    return c


def log_q(pts, b):
    """Returns log q(b) of the jump-to-particle proposal, q(b) = mean over j of N(b; x_j, s1^2)"""
    return np.log(inference.gauss2d(pts, b, S1).mean())


def propose_b_indep(pts, b, rng):
    """Proposes b' = a random particle + N(0, s1^2 I); returns (b', log Hastings term)"""
    # No particles: no move (b' = b is always accepted, which changes nothing)
    if len(pts) == 0:
        return b, 0.0
    nb = pts[rng.integers(len(pts))] + S1 * rng.standard_normal(2)
    # q is not symmetric, so the acceptance needs log q(b) - log q(b')
    return nb, log_q(pts, b) - log_q(pts, nb)


def mode_move(pts, b, c, w, rng, freeze_cw=False):
    """Step M: a bomb/decoy swap or a jump of b to near a random particle, on the posterior with labels summed out"""
    # Pick one of the two moves with probability 1/2 each
    if rng.random() < 0.5:
        # Swap: b <-> c together with their weights; it is its own inverse, so no Hastings term
        # Skipped when c and w are frozen (smoke test)
        if freeze_cw:
            return b, c, w
        nb, nc, nw = c, b, w[[1, 0, 2]]
        log_hastings = 0.0
    else:
        nb, log_hastings = propose_b_indep(pts, b, rng)
        nc, nw = c, w

    # MH acceptance on the marginal posterior (log_posterior gives -inf for impossible guesses)
    log_ratio = (inference.log_posterior(nb, nc, nw, pts)
                 - inference.log_posterior(b, c, w, pts) + log_hastings)
    if np.log(rng.random()) < log_ratio:
        return nb, nc, nw
    return b, c, w


def get_start(pts, rng, start):
    """Returns (b, c, w) as float arrays, from start or from the baseline's default start"""
    if start is None:
        return default_start(pts, rng)
    return tuple(np.array(v, dtype=float) for v in start)


# Example output (n_samples = 3), one (x, y) bomb position per row:
# [[40.1, 37.2],
#  [39.8, 36.5],
#  [40.6, 37.9]]
def sample(pts, rng, start=None, n_samples=4000, burn_in=200, p_mode=0.25, freeze_cw=False):
    """Returns an array (n_samples, 2) of bomb positions drawn from P(b | x), by Gibbs sampling with labels"""
    b, c, w = get_start(pts, rng, start)
    out = np.empty((n_samples, 2))

    for sweep in range(burn_in + n_samples):
        counts["sweeps"] += 1

        # Labels given (b, c, w), then (w, b, c) given the labels
        # Given z the three factor apart, so W, B, C together are one exact draw of (w, b, c)
        # With freeze_cw, c and w stay at start and we sample P(b | c, w, x) (smoke test)
        n, m0, m1 = draw_labels(pts, b, c, w, rng)
        if not freeze_cw:
            w = draw_w(n, w, rng)
        b = draw_b(n, m0, b, rng)
        if not freeze_cw:
            c = draw_c(n, m1, c, rng)

        # Rare bomb/decoy confusions need a move that does not go through the labels
        if rng.random() < p_mode:
            b, c, w = mode_move(pts, b, c, w, rng, freeze_cw)

        # Keep b at the end of each sweep after the burn-in (no thinning)
        if sweep >= burn_in:
            out[sweep - burn_in] = b
    return out
