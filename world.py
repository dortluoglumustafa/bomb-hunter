"""Generates one round: the hidden truth and the particles the hunters see.

The recipe below is exactly the model the bot assumes (see README), so the
bot's probabilities are honest:
  b ~ uniform on the school S                       (theta)
  c ~ uniform on the decoy box D                    (nuisance)
  w ~ Dirichlet(1, 1, 1), kept only if w_bomb >= W_BOMB_MIN  (nuisance: weights)
  K ~ Poisson(MEAN_PARTICLES)
  each particle k independently:
     label = bomb / decoy / background with probabilities w
     bomb       -> N(b, SIGMA_BOMB^2 I)
     decoy      -> N(c, SIGMA_DECOY^2 I)
     background -> uniform on the field F
"""

import numpy as np

import config as C
import school

# Labels that say which source made a particle
# The numbers match the order of the weights: w[0] bomb, w[1] decoy, w[2] background
BOMB, DECOY, BACKGROUND = 0, 1, 2


# Example output (K = 3 particles):
# {
#     "particles": [[41.2, 36.0], [70.5, 22.1], [8.3, 60.9]],   one (x, y) row per particle
#     "labels":    [0, 1, 2],                                   bomb, decoy, background
#     "bomb":      [40.0, 37.5],
#     "decoy":     [66.0, 25.0],
#     "weights":   [0.5, 0.3, 0.2],                             always sums to 1
# }
def new_round(rng):
    """Creates one random round: the hidden truth and the visible particles"""
    # Hide the bomb somewhere inside the school
    # sample_uniform returns a list of n points, so [0] takes only one (implemented in school.py)
    b = school.sample_uniform(rng)[0]

    # Pick the centre of the decoy cluster, which is there to mislead the hunters
    # It can also be outside the school
    x0, y0, x1, y1 = C.DECOY_BOX
    c = rng.uniform((x0, y0), (x1, y1)) # c is a NumPy array (numpy.ndarray) of shape (2,)

    # Pick the weights: the share of particles each source gets
    # Dirichlet(1, 1, 1) gives 3 random positive numbers that sum to 1, every split equally likely
    # When parameters are all set to 1, the Dirichlet function acts as a uniform distribution over the hyperplane. 
    # If the bomb's share is too small, throw the weights away and draw again
    # Otherwise some rounds would have almost no clue about the bomb
    w = rng.dirichlet((1, 1, 1))
    while w[0] < C.W_BOMB_MIN:
        w = rng.dirichlet((1, 1, 1))

    # Pick the total number of particles, it changes around the mean each round
    K = rng.poisson(C.MEAN_PARTICLES)

    # Choose a source for each particle, using the weights as probabilities
    # Example with K = 6 and w = [0.5, 0.3, 0.2]: labels = [0, 2, 0, 1, 0, 1]
    labels = rng.choice(3, size=K, p=w)

    # Prepare an empty (x, y) table and count the particles of each source
    # np.zeros and np.empty are similar but np.empty begins with garbage instead of 0s.
    pts = np.empty((K, 2))
    n_b, n_d, n_u = (labels == BOMB).sum(), (labels == DECOY).sum(), (labels == BACKGROUND).sum()

    # Fill in the positions, one source at a time
    # labels == BOMB is a True/False mask, so only the rows of that source are filled
    # size=(n,2) means that sample n 2D points.
    pts[labels == BOMB] = rng.normal(b, C.SIGMA_BOMB, size=(n_b, 2))      # tight cluster around the bomb
    pts[labels == DECOY] = rng.normal(c, C.SIGMA_DECOY, size=(n_d, 2))    # wider cluster around the decoy
    pts[labels == BACKGROUND] = rng.uniform((0, 0), (C.FIELD_W, C.FIELD_H), size=(n_u, 2))  # anywhere

    # Keep only the particles that landed on the field
    # Falling off is rare, since the school and the decoy box are at least 3 sigma inside the field
    # So the bot's maths ignores it (inference.py)
    # seen is a 1D (K,) np array of True/Falses. 
    seen = (pts[:, 0] >= 0) & (pts[:, 0] <= C.FIELD_W) & (pts[:, 1] >= 0) & (pts[:, 1] <= C.FIELD_H)

    return {
        "particles": pts[seen],      # x: the ONLY thing the hunters observe
        "labels": labels[seen],      # hidden: revealed after digging
        "bomb": b,                   # hidden
        "decoy": c,                  # hidden
        "weights": w,                # hidden
    }
