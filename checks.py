"""Sanity checks. Run:  .venv/bin/python checks.py"""

import time

import numpy as np

import config as C
import ellipse
import inference
import school
import world


def check_geometry():
    assert school.contains(50, 37)            # middle of the main block
    assert school.contains(50, 60)            # inside the round hall
    assert not school.contains(50, 20)        # the courtyard of the U
    assert school.contains(25, 37.5)          # west end of the main block
    assert school.contains(14, 37.5)          # inside the semicircle
    assert not school.contains(5, 37.5)       # left of the semicircle
    e = (10, 10, 4, 1, np.pi / 2)             # tall thin ellipse (rotated 90°)
    assert ellipse.contains(e, [(10, 13)]).all()
    assert not ellipse.contains(e, [(13, 10)]).any()
    assert abs(ellipse.area(e) - 4 * np.pi) < 1e-9
    print(f"geometry ok   (school area = {school.area():.0f} m²)")


def check_mcmc_against_grid():
    """Freeze c and w at their true values, so the posterior depends on b only.
    Then it can be computed exactly on a fine grid and compared with MCMC."""
    rng = np.random.default_rng(1)
    r = world.new_round(rng)
    pts, c, w = r["particles"], r["decoy"], r["weights"]

    samples = inference.metropolis_hastings(
        pts, rng, moves=("b", "b_jump"), start=(r["bomb"], c, w))
    ell = ellipse.min_area_ellipse(samples, 0.9)

    # Grid posterior over b: evaluate the (unnormalised) posterior at every
    # grid cell inside the school, then normalise so the cells sum to 1.
    h = 0.1
    gx, gy = np.meshgrid(np.arange(0, C.FIELD_W, h), np.arange(0, C.FIELD_H, h))
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    cells = cells[school.contains(cells[:, 0], cells[:, 1])]
    logp = np.array([inference.log_posterior(b, c, w, pts) for b in cells])
    post = np.exp(logp - logp.max())
    post /= post.sum()
    grid_mass = post[ellipse.contains(ell, cells)].sum()

    print(f"MCMC vs grid  P(b in bot's 90% ellipse): grid says {grid_mass:.3f}")
    assert abs(grid_mass - 0.9) < 0.03


def check_calibration(n=100):
    """If the bot's probabilities are honest, its 90% ellipse should contain
    the bomb in about 90% of freshly generated rounds."""
    rng = np.random.default_rng(2)
    hits = 0
    t0 = time.time()
    for _ in range(n):
        r = world.new_round(rng)
        samples = inference.metropolis_hastings(r["particles"], rng)
        ell = ellipse.min_area_ellipse(samples, 0.9)
        hits += ellipse.contains(ell, [r["bomb"]])[0]
    rate = hits / n
    print(f"calibration   bomb inside 90% ellipse in {rate:.0%} of {n} rounds "
          f"({(time.time() - t0) / n:.2f} s per round)")
    assert 0.82 <= rate <= 0.97


if __name__ == "__main__":
    check_geometry()
    check_mcmc_against_grid()
    check_calibration()
    print("all checks passed")
