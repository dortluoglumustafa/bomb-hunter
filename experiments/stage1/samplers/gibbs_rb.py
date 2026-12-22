"""Card 2 (stage 1, cycle 1): the Card 1 Gibbs chain, recording m b draws per label set.

After each label draw (step Z), m independent b's are drawn from the exact
conditional P(b | z, x) and recorded. The chain itself is the same as in
gibbs_da.py; the recorded draws do not change its state.
Why the output is right: at stationarity z ~ P(z | x), so a draw from
P(b | z, x) is marginally a draw from P(b | x).

Source: Rao-Blackwellisation / conditioning in Gibbs output, Gelfand & Smith
(1990, JASA) and Casella & Robert (1996, Biometrika), used here as "several
draws from the conditional", which keeps plain, equally weighted samples.
"""

import os
import sys

import numpy as np

# bench.py loads this file by path, so make its neighbour gibbs_da.py importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gibbs_da  # noqa: E402
import school  # noqa: E402

counts = gibbs_da.counts        # shared counters, "fill_events" and "fill_rows" are added here


def draw_many_b(n0, m0, m, rng):
    """Returns up to m exact draws from N(m0, s1^2 / n0) cut to the school (fewer only if 20 rounds fail)"""
    # No bomb-labelled particle: the conditional is uniform on the school
    if n0 == 0:
        return school.sample_uniform(rng, m)

    # Rejection in rounds of 4m candidates, until m are inside the school
    sd = gibbs_da.S1 / np.sqrt(n0)
    kept = []
    for _ in range(gibbs_da.TRIES):
        cand = m0 + sd * rng.standard_normal((4 * m, 2))
        kept.extend(cand[school.contains(cand[:, 0], cand[:, 1])])
        if len(kept) >= m:
            break
    return np.array(kept[:m]).reshape(-1, 2)


def sample(pts, rng, start=None, n_sweeps=2000, m=4, burn_in=200, p_mode=0.25, freeze_cw=False,
           draw_fn=draw_many_b):
    """Returns an array (n_sweeps * m, 2) of bomb positions drawn from P(b | x), m per label draw"""
    # draw_fn makes the m recorded draws; gibbs_rb_strat.py passes its stratified version
    b, c, w = gibbs_da.get_start(pts, rng, start)
    out = []

    for sweep in range(burn_in + n_sweeps):
        counts["sweeps"] += 1
        keep = sweep >= burn_in

        # Step Z, then record m draws of b given these labels
        n, m0, m1 = gibbs_da.draw_labels(pts, b, c, w, rng)
        if keep:
            draws = draw_fn(n[0], m0, m, rng)

        # Steps W and B, exactly as in Card 1
        if not freeze_cw:
            w = gibbs_da.draw_w(n, w, rng)
        b = gibbs_da.draw_b(n, m0, b, rng)

        # Rare case (mean far outside the school): fill the missing draws with copies of the chain's b
        # Missing draws are either absent at the end (draw_many_b) or NaN rows (stratified version)
        # This is approximate (repeated rows), so it is counted
        if keep:
            draws = np.vstack([draws, np.full((m - len(draws), 2), np.nan)])
            missing = np.isnan(draws[:, 0])
            if missing.any():
                counts["fill_events"] += 1
                counts["fill_rows"] += int(missing.sum())
                draws[missing] = b
            out.append(draws)

        # Steps C and M, exactly as in Card 1
        if not freeze_cw:
            c = gibbs_da.draw_c(n, m1, c, rng)
        if rng.random() < p_mode:
            b, c, w = gibbs_da.mode_move(pts, b, c, w, rng, freeze_cw)

    return np.concatenate(out)
