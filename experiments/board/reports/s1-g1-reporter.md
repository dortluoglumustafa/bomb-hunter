ROLE / TASK:   Reporter, Stage 1 Gate 1 prep. Build the confirmation reference, then run gibbs_rb_strat_xl and gibbs_rb_strat_max once each on the confirmation seeds 10000-10999 against reference v2, with a paired comparison.

DONE:
- experiments/stage1/reference_v2.py: new mode `gibbs-confirm <lo> <hi>` (Lead's OK).
  - It builds only G for seeds 10000-10999, with the same recipe as before: gibbs_rb.sample(pts, default_rng([s, 2001]), n_sweeps=25000, m=4, burn_in=1000), saved as float32 to reference_v2/<s>.npy.
  - The MH check run was skipped, as instructed.
  - The `gibbs`, `mh` and `summary` modes are unchanged and still take screening seeds only.
  - Built in 3 chunks (300 + 350 + 350 seeds, each under 10 min). All 1000 files are present, (100000, 2) float32, and none contains NaN (all 1000 checked).
- experiments/stage1/bench.py: confirmation results now go to results/confirm/<name>.json, and paired comparisons read results/confirm/<compare>.json.
  - Screening paths are unchanged, and the docstring is updated.
  - There were no older *_confirmation.json files, so nothing was moved.
- experiments/stage1/results/confirm/gibbs_rb_strat_max.json: one run, `--seeds confirmation --reference v2 --compare gibbs_rb_strat_xl` (run first, so no paired number is stored in it).
- experiments/stage1/results/confirm/gibbs_rb_strat_xl.json: one run, `--seeds confirmation --reference v2 --compare gibbs_rb_strat_max`.
- Each sampler had exactly one bench run on the confirmation seeds. The screening result files were not touched.

RESULT:

Table 1. Confirmation seeds 10000-10999 (1000 rounds), reference v2. Rules: hit rate at 0.9 ≥ 0.85, mean seconds per round ≤ 1.0. The "slowest round" columns are explained below the table.

| Sampler | Calib. error ± CI | Bias 0.5 | Bias 0.7 | Bias 0.9 | Hit 0.5 | Hit 0.7 | Hit 0.9 | Hit rule | s/round (load at start) | Speed rule | Slowest round, timing run | Slowest round, main run (6 processes) | Mean points ± CI (info) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gibbs_rb_strat_xl | 0.00182 ± 0.00017 | −0.00061 ± 0.00020 | −0.00041 ± 0.00023 | −0.00031 ± 0.00022 | 0.518 ± 0.031 | 0.716 ± 0.028 | 0.907 ± 0.018 | PASS | 0.953 (load 4.99) | PASS | 3.82 s (seed 10007) | 40.6 s (seed 10220) | 451.2 ± 18.3 |
| gibbs_rb_strat_max | 0.00231 ± 0.00038 | −0.00084 ± 0.00042 | −0.00046 ± 0.00053 | −0.00040 ± 0.00034 | 0.525 ± 0.031 | 0.716 ± 0.028 | 0.905 ± 0.018 | PASS | 0.720 (load 4.98) | PASS | 2.15 s (seed 10007) | 22.3 s (seed 10220) | 450.5 ± 18.4 |

- **Timing run:** single-process, 20 rounds (seeds 10000-10019), the run the speed rule uses.
- **Main run:** the seconds bench.py stores per round in the 6-process run. Only a rough guide: the machine was loaded (load average 5-9.5), and the median main-run round took about 2x its single-process time.

Table 2. Paired difference xl − strat_max on the same 1000 confirmation rounds (95% CI).

| | Difference ± CI | Interval | Beyond margin? | Without seed 10000 (see PROBLEMS) |
|---|---|---|---|---|
| Overall calibration error | −0.00049 ± 0.00026 | −0.00075 to −0.00023 | Yes | −0.00041 ± 0.00021 |
| p = 0.5 | −0.00057 ± 0.00031 | −0.00088 to −0.00026 | Yes | −0.00046 ± 0.00022 |
| p = 0.7 | −0.00057 ± 0.00038 | −0.00095 to −0.00019 | Yes | −0.00041 ± 0.00021 |
| p = 0.9 | −0.00033 ± 0.00027 | −0.00060 to −0.00007 | Yes | −0.00036 ± 0.00026 |

- Bias differences (xl − strat_max): +0.00023 ± 0.00034, +0.00005 ± 0.00042, +0.00010 ± 0.00033. None is beyond the margin.
- Hit rate at 0.9 differs by +0.002 ± 0.006; points by +0.7 ± 2.9 (information only).
- The median per-round difference is −0.00021, and xl is better in 60% of rounds.
- The paired value bench.py stored in the xl file (−0.00049 ± 0.00026) matches my offline calculation.

**Does the screening result repeat? Yes.**
- Screening: xl − strat_max = −0.00018 ± 0.00016, which only just excluded 0.
- Confirmation: −0.00049 ± 0.00026. That is beyond the margin overall and at each p separately, and still beyond the margin without the outlier round 10000.
- The confirmation difference is larger than the screening one, but the two intervals overlap (−0.00035 to −0.00002 against −0.00075 to −0.00023), so they are consistent.
- Calibration errors: xl 0.00168 (screening) → 0.00182 (confirmation); strat_max 0.00187 → 0.00231. strat_max's confirmation figure is pulled up by a few bad rounds (see PROBLEMS).
- Both samplers pass the hit rule (0.907 and 0.905) and the mean-speed rule.

I don't pick a winner.

CONFIDENCE:
- Verified for both confirmation JSONs: seed_set = confirmation, reference = v2, exactly 1000 rounds, seeds 10000-10999 in order.
- Paired numbers were computed on the same seeds.
- Reference spot check (diagnostic, scratchpad, not stored on the board): I ran the long MH check recipe (rng [s, 2002], 200000 samples) on the two worst rounds, 10000 and 10666. The share of the MH rows inside G's ellipses differs from p by +0.007 / +0.000 / +0.003 (seed 10000) and +0.008 / +0.004 / +0.004 (seed 10666), at p = 0.5 / 0.7 / 0.9.
  - That is within the screening range (largest screening deviation was 0.021), and G's spread matches M's on seed 10000 (sd 0.63 vs 0.62 m).
  - So on those rounds the reference is sound, and the large errors belong to the samplers.
  - The other 998 confirmation rounds have no MH check, as instructed.
- Not tested: why rounds 10000, 10007 and 10220 are hard. Finding out would mean running the samplers again on confirmation seeds, which the one-run rule forbids.

PROBLEMS:
- **Speed: the rule passes, but the margin is thin and there are slow rounds.**
  - xl's timed mean is 0.953 s, against 0.719 s on screening. Two of the 20 timed rounds are slow for both samplers: seed 10001 (xl 1.94 s, strat_max 1.30 s) and seed 10007 (xl 3.82 s, strat_max 2.15 s). Without those two, xl averages 0.738 s and strat_max 0.608 s.
  - In the main run, seed 10220 took 40.6 s (xl) and 22.3 s (strat_max), against medians of 2.4 s and 1.5 s there. Scaled by each sampler's main-run/single ratio (1.99 for xl, 2.21 for strat_max), that is very roughly 10-20 s on one core, but this is only an estimate.
  - The slow rounds are the same for both samplers, so they come from the round, not from machine load. A likely cause is many rejected draws in rounds where the bomb's conditional sits near the school edge, but I didn't verify it (see CONFIDENCE).
  - The load average was about 5 at the start of each timing run (from processes I can't see), so the absolute seconds are inflated. On screening at load 1.9, xl measured 0.719 s.
  - The speed rule as written (mean of 20 single-process rounds ≤ 1.0 s) passes for both. But a 10-20 s round would be noticeable in the game, so this matters for playability.
- **Seed 10000 is an outlier in calibration.**
  - Error there: strat_max 0.148, xl 0.064, against medians of 0.0016 and 0.0013.
  - The posterior is tight (sd about 0.63 m), but strat_max's 90% ellipse is 107.6 m² and xl's is 10.6 m². A tight posterior should give a 90% ellipse of about 6 m².
  - So both samplers put a few percent of their rows far from the mode on that round. The bench diagnostics show this too: seed 10000 is the only diagnostic round with R-hat above 1.05 (xl 1.63, strat_max 1.16).
  - That is the 3% (1 of 30) "R-hat > 1.05" in both files.
  - All the main conclusions hold without that round (Table 2, last column).
  - Other rounds with error above 0.03: strat_max 10248, 10362, 10666, 10846; xl 10666. xl has fewer bad rounds.
- **The xl bench command ran 728 s** (in the background), over the 10-min guide for a single command. A bench run can't be split into chunks without changing bench.py; strat_max took 395 s.

NEXT:
- **Lead / human (Gate 1):**
  - On confirmation, xl beats strat_max by 0.0005 ± 0.0003 in calibration error, consistent with screening. Both pass both rules.
  - The cost is speed: xl takes about 20-30% longer per round, and both have rare slow rounds (seconds to perhaps 20 s on one core).
  - Seed 10000 shows that both can occasionally leave stray rows away from the mode.
- **If speed matters for the decision:** with the Lead's OK, I can time seeds 10001, 10007 and 10220 alone on one core with an idle machine (timing only, no calibration result). I could also look for similar slow rounds among the screening seeds, where re-running is allowed.
