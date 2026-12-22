"""Fix round, Fix A test: the batched re-draw function against the exact cut-Gaussian marginal (Implementer).

Run from the project folder:
    .venv/bin/python experiments/stage1/marginal_check_v2.py [n_seeds]

Repeats the cycle 2 marginal check for gibbs_rb_strat_max_v2.draw_many_b_strat_batched:
200000 rows per seed (20000 calls with m = 10, n0 = 12, so sd = 0.722) for each centre m0,
and the share of the non-NaN rows within R of m0 and in each quadrant, against the exact
cut-Gaussian values. R is set at the exact 10/30/50/70/90% radii of each case, and the
quadrants are taken around the exact cut mean, so every share is informative even when
m0 is outside the school.

Exact values: every test centre sits at x = 35 or 50, where within 6 sd the school is just
the half-plane y <= 45 (checked on a grid below). The cut Gaussian is then x ~ N(m0x, sd^2)
times y ~ N(m0y, sd^2) cut to y <= 45, whose shares follow from the normal CDF and a fine
1-D integral. (A 2-D grid was tried first; its cell edges biased the shares by ~0.001.)
Also checks that the output is bit-identical to gibbs_rb_strat.draw_many_b_strat
when no row falls outside the school (deep-inside case), and runs the old function on the
same seeds as a control.
"""

import math
import os
import sys

import numpy as np

# The game files live two folders up, the samplers one folder down
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(HERE, "samplers"))

import gibbs_da  # noqa: E402
import gibbs_rb_strat  # noqa: E402
import gibbs_rb_strat_max_v2 as v2  # noqa: E402
import school  # noqa: E402

N0, M, CALLS = 12, 10, 20000
SD = gibbs_da.S1 / np.sqrt(N0)
WALL = 45.0                        # the main block's south wall, y = 45
QS = (0.1, 0.3, 0.5, 0.7, 0.9)     # exact shares at which the test radii are set

# Test centres: deep inside, 0.4 m inside the wall, and outside the wall
# For the outside ones, P_in = Phi(-d / sd) for a distance d past the wall
CASES = {
    "deep inside (50, 37.5)": (50.0, 37.5),
    "0.4 m inside a wall (35, 44.6)": (35.0, 44.6),
    "1.26 m outside (35, 46.26), P_in ~4%": (35.0, WALL + 1.75 * SD),
    "1.63 m outside (35, 46.63), P_in ~1.2%": (35.0, WALL + 2.26 * SD),
}

# Normal CDF for arrays (math.erf, since scipy is not installed)
erf = np.vectorize(math.erf)


def phi_cdf(z):
    """Returns the standard normal CDF at z"""
    return 0.5 * (1 + erf(np.asarray(z) / math.sqrt(2)))


def check_half_plane(m0):
    """True if, within 6 sd of m0, school.contains equals y <= WALL (on a 1 cm grid)"""
    ax = np.arange(-6 * SD, 6 * SD, 0.01)
    gx, gy = np.meshgrid(m0[0] + ax, m0[1] + ax)
    return bool(np.array_equal(school.contains(gx, gy), gy <= WALL))


def radial_cdf(m0, R):
    """Returns the exact P(|b - m0| <= R) for N(m0, sd^2 I) cut to y <= WALL, by a fine 1-D integral over y"""
    # Integrate over t = y - m0y in [-R, min(R, WALL - m0y)]; for each t, x must lie within sqrt(R^2 - t^2)
    a = (WALL - m0[1]) / SD
    top = min(R, WALL - m0[1])
    if top <= -R:
        return 0.0
    t = np.linspace(-R, top, 20001)
    half = np.sqrt(np.maximum(R ** 2 - t ** 2, 0))
    f = np.exp(-t ** 2 / (2 * SD ** 2)) / (SD * math.sqrt(2 * math.pi)) * (2 * phi_cdf(half / SD) - 1)
    return float(np.trapezoid(f, t) / phi_cdf(a))


def exact_shares(m0):
    """Returns (radii, exact mean, exact shares in the order of shares, P_in) for N(m0, sd^2 I) cut to y <= WALL"""
    # P_in and the cut mean of y (the mean of a normal cut at a: m0y - sd phi(a) / Phi(a))
    a = (WALL - m0[1]) / SD
    p_in = float(phi_cdf(a))
    mean_y = m0[1] - SD * math.exp(-a ** 2 / 2) / math.sqrt(2 * math.pi) / p_in
    mid = np.array([m0[0], mean_y])

    # Radii at the exact 10/30/50/70/90% points, by bisection on the radial CDF
    radii = []
    for q in QS:
        lo, hi = 0.0, 8 * SD + max(0.0, -a * SD)
        for _ in range(50):
            R = (lo + hi) / 2
            lo, hi = (R, hi) if radial_cdf(m0, R) < q else (lo, R)
        radii.append((lo + hi) / 2)
    within = [radial_cdf(m0, R) for R in radii]

    # Quadrants around the cut mean: x and y are independent, P(x > m0x) = 1/2
    y_above = float((p_in - phi_cdf((mean_y - m0[1]) / SD)) / p_in)
    quads = [0.5 * y_above, 0.5 * y_above, 0.5 * (1 - y_above), 0.5 * (1 - y_above)]
    return np.array(radii), mid, np.array(within + quads), p_in


def shares(rows, m0, radii, mid):
    """Returns the shares of rows within each radius of m0, then the 4 quadrant shares around mid: (x>, y>), (x<, y>), (x<, y<), (x>, y<)"""
    dist = np.hypot(rows[:, 0] - m0[0], rows[:, 1] - m0[1])
    within = [(dist <= R).mean() for R in radii]
    d = rows - mid
    quads = [((d[:, 0] > 0) & (d[:, 1] > 0)).mean(), ((d[:, 0] < 0) & (d[:, 1] > 0)).mean(),
             ((d[:, 0] < 0) & (d[:, 1] < 0)).mean(), ((d[:, 0] > 0) & (d[:, 1] < 0)).mean()]
    return np.array(within + quads)


def run(draw_fn, m0, seed):
    """Returns 200000 rows from CALLS calls of draw_fn with one rng"""
    rng = np.random.default_rng(seed)
    return np.concatenate([draw_fn(N0, m0, M, rng) for _ in range(CALLS)])


def report(label, rows, m0, radii, mid, exact):
    """Prints the shares of the non-NaN rows against the exact values, with z = diff / iid standard error"""
    ok = ~np.isnan(rows[:, 0])
    got = shares(rows[ok], m0, radii, mid)

    # Noise: iid standard error of each share (a rough guide, rows of one call are dependent)
    se = np.sqrt(exact * (1 - exact) / ok.sum())
    z = (got - exact) / se
    print(f"  {label}: {ok.sum()} non-NaN rows, NaN share {np.mean(~ok):.4f}, "
          f"all non-NaN in school {bool(school.contains(rows[ok, 0], rows[ok, 1]).all())}")
    print("    got   " + " ".join(f"{v:8.4f}" for v in got))
    print("    diff  " + " ".join(f"{v:+8.4f}" for v in got - exact))
    print("    z     " + " ".join(f"{v:+8.2f}" for v in z))
    print(f"    largest |diff| {np.abs(got - exact).max():.4f}, largest |z| {np.abs(z).max():.2f}")


def main(n_seeds):
    """Runs the marginal check on every case and prints the tables"""
    labels = [f"R{int(q * 100)}%" for q in QS] + ["q1", "q2", "q3", "q4"]
    print(f"n0 = {N0}, sd = {SD:.4f}, m = {M}, {CALLS * M} rows per seed, seeds 0..{n_seeds - 1}")
    for name, m0 in CASES.items():
        m0 = np.array(m0)
        radii, mid, exact, p_in = exact_shares(m0)
        print(f"\n{name}: half-plane check {check_half_plane(m0)}; exact P_in = {p_in:.4f}; "
              f"radii (m) " + " ".join(f"{R:.3f}" for R in radii)
              + f"; exact cut mean ({mid[0]:.3f}, {mid[1]:.3f})")
        print("    " + " " * 6 + " ".join(f"{lab:>8}" for lab in labels))
        print("    exact " + " ".join(f"{v:8.4f}" for v in exact))

        # New function, and the old one on the same seeds as a control
        new = np.concatenate([run(v2.draw_many_b_strat_batched, m0, s) for s in range(n_seeds)])
        old = np.concatenate([run(gibbs_rb_strat.draw_many_b_strat, m0, s) for s in range(n_seeds)])
        report("new (batched)", new, m0, radii, mid, exact)
        report("old (control)", old, m0, radii, mid, exact)
        if p_in > 0.999:
            print(f"  new bit-identical to draw_many_b_strat: {np.array_equal(new, old)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
