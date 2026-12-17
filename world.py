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

BOMB, DECOY, BACKGROUND = 0, 1, 2


def new_round(rng):
    b = school.sample_uniform(rng)[0]
    x0, y0, x1, y1 = C.DECOY_BOX
    c = rng.uniform((x0, y0), (x1, y1))
    # Draw weights until the bomb's share is big enough (rejection sampling:
    # the kept w are uniform over the allowed part of the simplex).
    w = rng.dirichlet((1, 1, 1))
    while w[0] < C.W_BOMB_MIN:
        w = rng.dirichlet((1, 1, 1))
    K = rng.poisson(C.MEAN_PARTICLES)

    labels = rng.choice(3, size=K, p=w)          # which source made each particle
    pts = np.empty((K, 2))
    n_b, n_d, n_u = (labels == BOMB).sum(), (labels == DECOY).sum(), (labels == BACKGROUND).sum()
    pts[labels == BOMB] = rng.normal(b, C.SIGMA_BOMB, size=(n_b, 2))
    pts[labels == DECOY] = rng.normal(c, C.SIGMA_DECOY, size=(n_d, 2))
    pts[labels == BACKGROUND] = rng.uniform((0, 0), (C.FIELD_W, C.FIELD_H), size=(n_u, 2))

    # Particles that land off the field are not seen. This is rare by design
    # (school and decoy box sit >= 3 sigma inside the field), and we ignore it in the maths.
    seen = (pts[:, 0] >= 0) & (pts[:, 0] <= C.FIELD_W) & (pts[:, 1] >= 0) & (pts[:, 1] <= C.FIELD_H)

    return {
        "particles": pts[seen],      # x: the ONLY thing the hunters observe
        "labels": labels[seen],      # hidden: revealed after digging
        "bomb": b,                   # hidden
        "decoy": c,                  # hidden
        "weights": w,                # hidden
    }
