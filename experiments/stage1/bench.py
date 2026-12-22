"""Stage 1 benchmark (v2): measures one MCMC sampler on a fixed set of rounds.

Version 2 (after cycle 1, approved by the human) adds the calibration error
against the cached reference posterior (stage1/reference/, built by reference.py).
Everything v1 measured is still measured the same way, so hit, points, area,
timing and diagnostic rows are identical to v1 for the same seeds.
The v1 file and its results are kept in results/v1/.

Run from the project folder:
    .venv/bin/python experiments/stage1/bench.py baseline
    .venv/bin/python experiments/stage1/bench.py experiments/stage1/samplers/<name>.py
    .venv/bin/python experiments/stage1/bench.py <sampler> --compare gibbs_da
    .venv/bin/python experiments/stage1/bench.py <sampler> --reference v2
    .venv/bin/python experiments/stage1/bench.py <sampler> --seeds confirmation --reference v2
        (only reference v2 exists for those seeds, built by reference_v2.py gibbs-confirm)

The sampler
    "baseline" means inference.metropolis_hastings.
    Any other argument is a .py file that defines
        sample(pts, rng, **kwargs) -> array of shape (n, 2)
    with the same signature and output as inference.metropolis_hastings:
    pts is the (K, 2) particle table, rng a numpy Generator, and each output row
    is one bomb position b drawn from P(b | x). The result name is the file name
    without ".py". If sample() accepts a `start=(b, c, w)` keyword, the R-hat
    chains are started from spread-out points (see below), otherwise they only
    differ by their random numbers.

One round (seed s), the same for every sampler
    rng = np.random.default_rng(s)
    r = world.new_round(rng)
    samples = sample(r["particles"], rng)
    ell = ellipse.min_area_ellipse(samples, 0.9)       # the bot always digs the 90% ellipse
    hit = bomb inside ell, points = bot.points(ell) if hit else 0

Seed sets (TEAM.md section 5)
    screening     range(0, 300)        default, results/<name>.json
    confirmation  range(10_000, 11_000) only at the gate, results/confirm/<name>.json
                  (paired comparisons then read results/confirm/<compare>.json)

Measurements
    hit rate      share of rounds with the bomb inside the 90% ellipse,
                  95% interval 1.96 * sqrt(r(1-r)/n). Pass if >= 0.85.
    seconds       bot thinking time per round (sampler + ellipse), timed one round
                  after another in this single process on the first 20 seeds of the
                  set, before the worker pool starts. Pass if mean <= 1.0 s.
                  The "seconds" stored per round in the main run come from the
                  6-process pool, so they are only a rough guide.
    points        mean points per round, 95% interval 1.96 * sd / sqrt(n).
                  If results/baseline.json exists (and this is not the baseline), also
                  the paired difference: mean of (points - baseline points) over the
                  same seeds, with 95% interval 1.96 * sd / sqrt(n).
    decoy mass    for every round: share of the b samples that sit in the decoy zone
                  (see swap rate). Averaged over rounds.

Calibration against the reference (v2, main metric of stage 1)
    For every round, R = the cached reference rows of that seed, chosen by --reference:
        v1 (default)  reference/<seed>.npy, 20000 rows pooled from two long runs
                      (baseline MH and the Gibbs reference_long, 10000 rows each, see reference.py)
        v2            reference_v2/<seed>.npy, 100000 rows of a long gibbs_rb run, checked
                      against a 200000-sample MH run (see reference_v2.py)
    The summary stores which one was used ("reference"); a paired difference is only
    computed against a results file scored with the same reference.
    The run stops with an error if a seed's reference file is missing.
    For each p in (0.5, 0.7, 0.9), using the same `samples` as the round above:
        ell_p = ellipse.min_area_ellipse(samples, p)     (ell_0.9 is the dug ellipse)
        m_p   = share of the rows of R inside ell_p      (the ellipse's true probability)
        hit_p = true bomb inside ell_p
    The extra ellipses are fitted after the timer stops, so seconds are unchanged.
    Saved per round: m_0.5, m_0.7, m_0.9, hit_0.5, hit_0.7, hit_0.9.

    calibration error   e_s = mean over the 3 p's of |m_p - p| for round s;
                        calibration error = mean of e_s over rounds,
                        95% interval 1.96 * sd(e_s) / sqrt(n). Lower is better.
    bias per p          mean over rounds of (m_p - p), 95% interval 1.96 * sd / sqrt(n).
                        Negative = ellipses too small (hold less than p).
    hit rate per p      share of rounds with hit_p, 95% interval 1.96 * sqrt(r(1-r)/n).
    paired difference   if results/<compare>.json (default: baseline) holds m_p rows,
                        mean over the same seeds of (e_s - e_s of the compared sampler),
                        95% interval 1.96 * sd / sqrt(n). Negative = better calibrated.

    Pass/fail rules: hit rate at p = 0.9 >= 0.85 ("calibration_pass", the v1 name,
    and "hit_rule_pass") and seconds per round <= 1.0 ("speed_pass").
    Mean points are kept for information only.

Diagnostics (for information), on the first 30 seeds of the set
    For each round, 4 independent chains are run on the same particles.
    Chain k uses rng = default_rng([s, k + 1]). If the sampler accepts `start`,
    chain k starts from b uniform in the school, c uniform in the decoy box and
    w = (0.4, 0.3, 0.3), drawn with default_rng([s, 99, k]).

    ESS           effective sample size of one chain, for x and for y of b separately,
                  using Geyer's initial monotone sequence: autocorrelations rho_t
                  (by FFT) are summed in pairs rho_2k + rho_2k+1 until a pair turns
                  negative, the pairs are forced to decrease, tau = -1 + 2 * sum(pairs)
                  and ESS = n / tau. A chain's ESS is the smaller of x and y.
                  ESS per round = mean over the 4 chains.
                  ESS per second = mean ESS per round / mean sampler seconds of the
                  single-process timing run.
                  Within-chain ESS can't see a mode the chain never visits, so read
                  it together with R-hat.
    R-hat         split R-hat (Gelman et al., BDA3 section 11.4): each of the 4 chains
                  is cut in half, giving 8 half-chains of length n. W = mean of the
                  half-chain variances, B/n = variance of their means,
                  R = sqrt(((n-1)/n * W + B/n) / W). Computed for x and y, the larger
                  is kept. Reported: median over rounds, and the share of rounds
                  with R-hat > 1.05.
    swap rate     each b sample is put in the bomb zone if it is within 7.5 m
                  (3 * SIGMA_BOMB) of the true bomb, in the decoy zone if within 7.5 m
                  of the true decoy centre (nearest one wins if both), else in no zone.
                  A switch is a move from one zone to the other, skipping samples in
                  no zone. Swap rate = switches per 1000 samples, averaged over chains
                  and rounds. A high rate means the chain moves freely between the two
                  clusters, a rate of 0 means each chain stays where it started.
    disagree      share of rounds where the chains disagree on the main cluster: at
                  least one chain has most of its samples in the bomb zone and at
                  least one has most in the decoy zone. This is the "stuck" signal.
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

# The game files live two folders up, make them importable (also for the pool workers)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import bot  # noqa: E402
import config as C  # noqa: E402
import ellipse  # noqa: E402
import inference  # noqa: E402
import school  # noqa: E402
import world  # noqa: E402

SEED_SETS = {"screening": range(0, 300), "confirmation": range(10_000, 11_000)}
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# Reference sets: v1 built by reference.py (20000 rows), v2 by reference_v2.py (100000 Gibbs rows)
REFERENCES = {"v1": os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference"),
              "v2": os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_v2")}
reference = "v1"      # the one in use, set by --reference (and in each pool worker by init_worker)
P = 0.9               # the bot's goal in stage 1
PS = (0.5, 0.7, 0.9)  # levels checked against the reference
N_TIMING = 20         # rounds in the single-process timing run
N_DIAG = 30           # rounds used for ESS, R-hat and swap rate
N_CHAINS = 4
ZONE = 3 * C.SIGMA_BOMB   # radius of the bomb and decoy zones, 7.5 m

# The sampler under test, set in each process by load_sampler
sampler = None


def load_sampler(arg):
    """Loads the sampler named on the command line into the global `sampler`"""
    global sampler
    if arg == "baseline":
        sampler = inference.metropolis_hastings
        return
    # Load the file as a module, without needing it to be inside a package
    spec = importlib.util.spec_from_file_location("sampler_under_test", arg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sampler = module.sample


def init_worker(arg, ref):
    """Pool worker start: loads the sampler and selects the reference set"""
    global reference
    load_sampler(arg)
    reference = ref


def sampler_name(arg):
    """Returns the result name: 'baseline' or the file name without .py"""
    return "baseline" if arg == "baseline" else os.path.splitext(os.path.basename(arg))[0]


def play_round(seed):
    """Plays one round with the 90% ellipse and returns its numbers"""
    # Same recipe for every sampler, so rounds can be compared seed by seed
    rng = np.random.default_rng(seed)
    r = world.new_round(rng)

    # Time the bot's thinking: sampling plus finding the ellipse
    t0 = time.perf_counter()
    samples = sampler(r["particles"], rng)
    ell = ellipse.min_area_ellipse(samples, P)
    seconds = time.perf_counter() - t0

    hit = bool(ellipse.contains(ell, [r["bomb"]])[0])
    zones = zone_labels(samples, r["bomb"], r["decoy"])
    row = {
        "seed": int(seed),
        "hit": hit,
        "points": float(bot.points(ell)) if hit else 0.0,
        "area": float(ellipse.area(ell)),
        "seconds": seconds,
        "decoy_mass": float((zones == 2).mean()),
    }

    # Calibration: true probability (share of reference rows) of each p-ellipse
    # The 0.9 ellipse is reused, so it is exactly the one that was dug
    ref = load_reference(seed)
    for p in PS:
        ell_p = ell if p == P else ellipse.min_area_ellipse(samples, p)
        row[f"m_{p}"] = float(ellipse.contains(ell_p, ref).mean())
        row[f"hit_{p}"] = bool(ellipse.contains(ell_p, [r["bomb"]])[0])
    return row


def reference_path(seed, ref=None):
    """Returns the path of one seed's cached reference sample (default: the reference in use)"""
    return os.path.join(REFERENCES[ref or reference], f"{seed}.npy")


def load_reference(seed, ref=None):
    """Loads one seed's reference rows (v1: 20000, v2: 100000), with a clear error if the file is missing"""
    path = reference_path(seed, ref)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no reference for seed {seed}: {path} (run reference.py first)")
    return np.load(path).astype(float)


def time_rounds(seeds):
    """Times the bot's thinking round by round in this process; returns (total, sampler only) seconds"""
    total, sampling = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        r = world.new_round(rng)
        t0 = time.perf_counter()
        samples = sampler(r["particles"], rng)
        t1 = time.perf_counter()
        ellipse.min_area_ellipse(samples, P)
        t2 = time.perf_counter()
        total.append(t2 - t0)
        sampling.append(t1 - t0)
    return np.array(total), np.array(sampling)


# Example output for 5 samples, bomb at (40, 37), decoy at (60, 30):
# [1, 1, 0, 2, 2]    1 = bomb zone, 2 = decoy zone, 0 = in neither
def zone_labels(samples, bomb, decoy):
    """Puts each b sample in the bomb zone (1), the decoy zone (2) or neither (0)"""
    d_bomb = np.linalg.norm(samples - bomb, axis=1)
    d_decoy = np.linalg.norm(samples - decoy, axis=1)
    # A sample inside both zones goes to the nearer centre
    labels = np.zeros(len(samples), dtype=int)
    labels[(d_bomb <= ZONE) & (d_bomb <= d_decoy)] = 1
    labels[(d_decoy <= ZONE) & (d_decoy < d_bomb)] = 2
    return labels


def count_switches(labels):
    """Counts moves between the bomb and decoy zones, skipping samples in neither"""
    # Drop the 'neither' samples, so bomb, gap, decoy still counts as one switch
    z = labels[labels > 0]
    return int((z[1:] != z[:-1]).sum())


def ess_1d(x):
    """Effective sample size of one chain of numbers (Geyer's initial monotone sequence)"""
    n = len(x)
    x = x - x.mean()
    # A chain that never moved carries one sample's worth of information
    if np.allclose(x, 0):
        return 1.0

    # Autocorrelation at every lag, by FFT (zero padded so it doesn't wrap around)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]

    # Sum the autocorrelations in pairs, rho_0 + rho_1, rho_2 + rho_3, ...
    # Stop at the first negative pair: after that it is mostly noise
    # Forcing the pairs to decrease removes more noise (Geyer 1992)
    m = n // 2
    pairs = acf[0:2 * m:2] + acf[1:2 * m:2]
    negative = np.where(pairs < 0)[0]
    if len(negative):
        pairs = pairs[:negative[0]]
    pairs = np.minimum.accumulate(pairs)
    tau = -1 + 2 * pairs.sum()
    return n / tau


def split_rhat(chains):
    """Split R-hat of one coordinate; chains has shape (number of chains, length)"""
    # Cut each chain in half, so a chain that drifts also shows up
    half = chains.shape[1] // 2
    parts = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    n = parts.shape[1]
    within = parts.var(axis=1, ddof=1).mean()
    between = parts.mean(axis=1).var(ddof=1)     # this is B / n
    if within == 0:
        return np.inf
    return float(np.sqrt(((n - 1) / n * within + between) / within))


def diagnose_round(seed, use_start):
    """Runs 4 chains on one round and returns ESS, R-hat, swap rate and disagreement"""
    rng = np.random.default_rng(seed)
    r = world.new_round(rng)
    pts = r["particles"]

    chains, ess, swaps, main_zone = [], [], [], []
    for k in range(N_CHAINS):
        chain_rng = np.random.default_rng([seed, k + 1])
        if use_start:
            # Spread-out start: b anywhere in the school, c anywhere in the decoy box
            start_rng = np.random.default_rng([seed, 99, k])
            b0 = school.sample_uniform(start_rng)[0]
            x0, y0, x1, y1 = C.DECOY_BOX
            c0 = start_rng.uniform((x0, y0), (x1, y1))
            samples = sampler(pts, chain_rng, start=(b0, c0, (0.4, 0.3, 0.3)))
        else:
            samples = sampler(pts, chain_rng)
        chains.append(samples)

        # Per chain: ESS (worse of x and y), switches and which cluster holds most samples
        ess.append(min(ess_1d(samples[:, 0]), ess_1d(samples[:, 1])))
        labels = zone_labels(samples, r["bomb"], r["decoy"])
        swaps.append(1000 * count_switches(labels) / len(samples))
        main_zone.append(1 if (labels == 1).mean() >= (labels == 2).mean() else 2)

    # R-hat needs equally long chains
    n = min(len(s) for s in chains)
    chains = np.array([s[:n] for s in chains])
    rhat = max(split_rhat(chains[:, :, 0]), split_rhat(chains[:, :, 1]))
    return {
        "seed": int(seed),
        "ess": float(np.mean(ess)),
        "rhat": rhat,
        "swaps_per_1000": float(np.mean(swaps)),
        "disagree": len(set(main_zone)) > 1,
    }


def diagnose_star(args):
    """Unpacks (seed, use_start) for Pool.map"""
    return diagnose_round(*args)


def mean_ci(values):
    """Returns (mean, 95% half-width) of a list of numbers"""
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))


def result_path(name, seed_set):
    """Returns the results file of a sampler: results/<name>.json, or results/confirm/<name>.json at the gate"""
    folder = RESULTS if seed_set == "screening" else os.path.join(RESULTS, "confirm")
    return os.path.join(folder, f"{name}.json")


def round_error(row):
    """Calibration error of one round: mean over the 3 p's of |m_p - p|"""
    return float(np.mean([abs(row[f"m_{p}"] - p) for p in PS]))


def summarise(rounds, total_t, sampling_t, diags, seed_set, name, compare):
    """Builds the summary block of the results file"""
    n = len(rounds)
    hit_rate = np.mean([r["hit"] for r in rounds])
    points, points_ci = mean_ci([r["points"] for r in rounds])
    mean_seconds = float(total_t.mean())
    ess_per_round = float(np.mean([d["ess"] for d in diags]))
    summary = {
        "rounds": n,
        "hit_rate": float(hit_rate),
        "hit_rate_ci": float(1.96 * np.sqrt(hit_rate * (1 - hit_rate) / n)),
        "calibration_pass": bool(hit_rate >= 0.85),
        "seconds_per_round": mean_seconds,
        "sampler_seconds_per_round": float(sampling_t.mean()),
        "speed_pass": bool(mean_seconds <= 1.0),
        "mean_points": points,
        "mean_points_ci": points_ci,
        "median_area": float(np.median([r["area"] for r in rounds])),
        "decoy_mass": float(np.mean([r["decoy_mass"] for r in rounds])),
        "ess_per_round": ess_per_round,
        "ess_per_second": ess_per_round / float(sampling_t.mean()),
        "rhat_median": float(np.median([d["rhat"] for d in diags])),
        "rhat_share_above_1_05": float(np.mean([d["rhat"] > 1.05 for d in diags])),
        "swaps_per_1000": float(np.mean([d["swaps_per_1000"] for d in diags])),
        "chains_disagree": float(np.mean([d["disagree"] for d in diags])),
    }
    summary["hit_rule_pass"] = summary["calibration_pass"]   # clearer name, same rule

    # Calibration error against the reference, one value per round
    summary["calibration_error"], summary["calibration_error_ci"] = mean_ci(
        [round_error(r) for r in rounds])

    # Bias and hit rate at each p
    for p in PS:
        summary[f"bias_{p}"], summary[f"bias_{p}_ci"] = mean_ci([r[f"m_{p}"] - p for r in rounds])
        rate = float(np.mean([r[f"hit_{p}"] for r in rounds]))
        summary[f"hit_rate_{p}"] = rate
        summary[f"hit_rate_{p}_ci"] = float(1.96 * np.sqrt(rate * (1 - rate) / n))

    # Paired calibration error difference with the compared sampler on the same seeds
    # Skipped if that file is from bench v1 (no m_p rows), doesn't exist yet,
    # or was scored against another reference set
    comp_file = result_path(compare, seed_set)
    if name != compare and os.path.exists(comp_file):
        with open(comp_file) as f:
            comp_data = json.load(f)
        comp_rows = comp_data["rounds"]
        same_ref = comp_data["summary"].get("reference", "v1") == reference
        if same_ref and all("m_0.9" in r for r in comp_rows):
            comp = {r["seed"]: round_error(r) for r in comp_rows}
            diffs = [round_error(r) - comp[r["seed"]] for r in rounds if r["seed"] in comp]
            summary["calibration_compared_with"] = compare
            summary["calibration_paired_diff"], summary["calibration_paired_diff_ci"] = mean_ci(diffs)
            summary["calibration_paired_rounds"] = len(diffs)

    # Paired comparison with the baseline on the same seeds
    base_file = result_path("baseline", seed_set)
    if name != "baseline" and os.path.exists(base_file):
        with open(base_file) as f:
            base = {r["seed"]: r["points"] for r in json.load(f)["rounds"]}
        diffs = [r["points"] - base[r["seed"]] for r in rounds if r["seed"] in base]
        summary["paired_diff_vs_baseline"], summary["paired_diff_ci"] = mean_ci(diffs)
        summary["paired_rounds"] = len(diffs)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1 sampler benchmark")
    parser.add_argument("sampler", help="'baseline' or a path to a sampler .py file")
    parser.add_argument("--seeds", choices=SEED_SETS, default="screening")
    parser.add_argument("--compare", default="baseline",
                        help="result name for the paired calibration error difference")
    parser.add_argument("--reference", choices=REFERENCES, default="v1",
                        help="reference set for the calibration error (v1 = reference/, v2 = reference_v2/)")
    args = parser.parse_args()
    reference = args.reference

    load_sampler(args.sampler)
    name = sampler_name(args.sampler)
    seeds = list(SEED_SETS[args.seeds])
    use_start = "start" in inspect.signature(sampler).parameters

    # Stop before any work if a reference file is missing
    missing = [s for s in seeds if not os.path.exists(reference_path(s))]
    if missing:
        sys.exit(f"missing reference files for {len(missing)} seeds (first: {missing[0]}), "
                 f"run experiments/stage1/reference.py first")

    # 1. Timing first, on one core, before any worker is running
    print(f"[{name}] timing {N_TIMING} rounds on one process ...", flush=True)
    total_t, sampling_t = time_rounds(seeds[:N_TIMING])

    # 2. Main run and diagnostics on 6 cores, each worker loads the sampler itself
    t0 = time.time()
    with Pool(6, initializer=init_worker, initargs=(args.sampler, args.reference)) as pool:
        print(f"[{name}] playing {len(seeds)} rounds ...", flush=True)
        rounds = pool.map(play_round, seeds)
        print(f"[{name}] diagnostics on {N_DIAG} rounds x {N_CHAINS} chains ...", flush=True)
        diags = pool.map(diagnose_star, [(s, use_start) for s in seeds[:N_DIAG]])

    summary = summarise(rounds, total_t, sampling_t, diags, args.seeds, name, args.compare)
    summary["spread_out_starts"] = use_start
    summary["reference"] = args.reference
    summary["wall_seconds"] = time.time() - t0

    # Save everything, so later samplers can be compared round by round
    out = result_path(name, args.seeds)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"name": name, "seed_set": args.seeds, "summary": summary,
                   "timing_seconds": total_t.tolist(), "rounds": rounds,
                   "diagnostics": diags}, f, indent=1)

    # Short printout
    s = summary
    print(f"hit rate      {s['hit_rate']:.3f} ± {s['hit_rate_ci']:.3f}   "
          f"{'PASS' if s['calibration_pass'] else 'FAIL'} (>= 0.85)")
    print(f"calib. error  {s['calibration_error']:.4f} ± {s['calibration_error_ci']:.4f}")
    if "calibration_paired_diff" in s:
        print(f"  vs {s['calibration_compared_with']:<9} {s['calibration_paired_diff']:+.4f} "
              f"± {s['calibration_paired_diff_ci']:.4f} (paired)")
    for p in PS:
        print(f"  p={p}: bias {s[f'bias_{p}']:+.4f} ± {s[f'bias_{p}_ci']:.4f}, "
              f"hit rate {s[f'hit_rate_{p}']:.3f} ± {s[f'hit_rate_{p}_ci']:.3f}")
    print(f"seconds       {s['seconds_per_round']:.3f} per round   "
          f"{'PASS' if s['speed_pass'] else 'FAIL'} (<= 1.0)")
    print(f"mean points   {s['mean_points']:.1f} ± {s['mean_points_ci']:.1f}")
    if "paired_diff_vs_baseline" in s:
        print(f"vs baseline   {s['paired_diff_vs_baseline']:+.1f} ± {s['paired_diff_ci']:.1f} (paired)")
    print(f"ESS/s         {s['ess_per_second']:.0f}   (ESS per round {s['ess_per_round']:.0f})")
    print(f"R-hat         median {s['rhat_median']:.3f}, {s['rhat_share_above_1_05']:.0%} of rounds > 1.05")
    print(f"swaps/1000    {s['swaps_per_1000']:.2f}, chains disagree in {s['chains_disagree']:.0%}, "
          f"decoy mass {s['decoy_mass']:.3f}")
    print(f"saved {out}  ({s['wall_seconds']:.0f} s)")
