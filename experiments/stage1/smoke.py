"""Stage 1 smoke test for one sampler file (Implementer).

Run from the project folder:
    .venv/bin/python experiments/stage1/smoke.py experiments/stage1/samplers/<name>.py

Checks
  1. runs on seeds 0..4 with default settings; output (n, 2), finite, inside the school
  2. the same seed twice gives identical output
  3. grid check: the logic of checks.check_mcmc_against_grid, for this sampler,
     on seeds 1, 2, 3 (c and w frozen at their true values, start at the true values);
     pass if |grid mass of the sampler's 90% ellipse - 0.9| < 0.03 (seed 1 is the official one)
  4. seconds per round (sampler + 90% ellipse, and the ellipse alone), seeds 0..9, this process only
  5. fallback counts per sweep over the seeds 0..9 runs (if the sampler keeps a `counts` dict)
"""

import importlib.util
import inspect
import os
import sys
import time

import numpy as np

# The game files live two folders up
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import config as C  # noqa: E402
import ellipse  # noqa: E402
import inference  # noqa: E402
import school  # noqa: E402
import world  # noqa: E402

P = 0.9


def load(path):
    """Loads a sampler file by path, the same way bench.py does; returns the module"""
    spec = importlib.util.spec_from_file_location("sampler_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freeze_kwargs(sample):
    """Returns the keywords that freeze c and w: freeze_cw=True (Gibbs cards) or moves=("b", "b_indep") (MH cards)"""
    params = inspect.signature(sample).parameters
    if "freeze_cw" in params:
        return {"freeze_cw": True}
    return {"moves": ("b", "b_indep")}


def grid_mass(sample, seed):
    """Returns the grid posterior mass of the sampler's 90% ellipse, with c and w frozen (as in checks.py)"""
    # Same round and start as checks.check_mcmc_against_grid, but with this sampler
    rng = np.random.default_rng(seed)
    r = world.new_round(rng)
    pts, c, w = r["particles"], r["decoy"], r["weights"]
    samples = sample(pts, rng, start=(r["bomb"], c, w), **freeze_kwargs(sample))
    ell = ellipse.min_area_ellipse(samples, P)

    # Exact posterior of b on a 0.1 m grid inside the school, normalised to sum to 1
    h = 0.1
    gx, gy = np.meshgrid(np.arange(0, C.FIELD_W, h), np.arange(0, C.FIELD_H, h))
    cells = np.column_stack([gx.ravel(), gy.ravel()])
    cells = cells[school.contains(cells[:, 0], cells[:, 1])]
    logp = np.array([inference.log_posterior(b, c, w, pts) for b in cells])
    post = np.exp(logp - logp.max())
    post /= post.sum()
    return post[ellipse.contains(ell, cells)].sum()


def main(path):
    """Runs the 5 smoke checks on one sampler file and prints the results"""
    module = load(path)
    sample = module.sample
    counts = getattr(module, "counts", None)
    print(f"sampler: {path}")

    # 1. Runs on seeds 0..4: shape, finite, inside the school
    ok1 = True
    for s in range(5):
        rng = np.random.default_rng(s)
        r = world.new_round(rng)
        x = sample(r["particles"], rng)
        good = (x.ndim == 2 and x.shape[1] == 2 and len(x) > 0 and np.isfinite(x).all()
                and school.contains(x[:, 0], x[:, 1]).all())
        ok1 &= bool(good)
        print(f"  1. seed {s}: shape {x.shape}, finite+in school {bool(good)}")
    print(f"1. runs/shape/finite/in-school: {'PASS' if ok1 else 'FAIL'}")

    # 2. Deterministic: seed 0 twice
    outs = []
    for _ in range(2):
        rng = np.random.default_rng(0)
        r = world.new_round(rng)
        outs.append(sample(r["particles"], rng))
    ok2 = np.array_equal(outs[0], outs[1])
    print(f"2. deterministic: {'PASS' if ok2 else 'FAIL'}")

    # 3. Grid check on seeds 1 (official), 2 and 3
    masses = {s: grid_mass(sample, s) for s in (1, 2, 3)}
    ok3 = all(abs(m - P) < 0.03 for m in masses.values())
    print("3. grid mass of 90% ellipse: "
          + ", ".join(f"seed {s} {m:.3f}" for s, m in masses.items())
          + f"  -> {'PASS' if ok3 else 'FAIL'}")

    # 4. and 5. Timing on seeds 0..9, with the fallback counters reset first
    if counts is not None:
        for k in counts:
            counts[k] = 0
    total, ell_only = [], []
    for s in range(10):
        rng = np.random.default_rng(s)
        r = world.new_round(rng)
        t0 = time.perf_counter()
        x = sample(r["particles"], rng)
        t1 = time.perf_counter()
        ellipse.min_area_ellipse(x, P)
        t2 = time.perf_counter()
        total.append(t2 - t0)
        ell_only.append(t2 - t1)
    print(f"4. seconds per round (sampler + ellipse): mean {np.mean(total):.3f}, "
          f"median {np.median(total):.3f}, min {np.min(total):.3f}, max {np.max(total):.3f}; ellipse alone {np.mean(ell_only):.4f}; "
          f"{len(x)} rows  -> {'PASS' if np.mean(total) <= 1.0 else 'FAIL'} (budget 1.0 s)")
    if counts is None:
        print("5. fallback counts: none (sampler has no fallback steps)")
    else:
        sweeps = counts["sweeps"]
        per = ", ".join(f"{k} {v} ({v / sweeps:.2e}/sweep)" for k, v in counts.items() if k != "sweeps")
        print(f"5. fallback counts over {sweeps} sweeps: {per}")


if __name__ == "__main__":
    main(sys.argv[1])
