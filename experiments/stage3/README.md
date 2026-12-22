# Stage 3

## results/joint.npz (step 1, Reporter)

One round's points for every p, jointly for the bot and the simulated opponents, on the 300 screening seeds.
Made by `joint.py` (run in two chunks, then `merge`); checked and summarised by `joint_summary.py` into `results/summary.json`.

How each round is built:
- `rng = np.random.default_rng(s)`, `r = world.new_round(rng)`, `samples = gibbs_rb_strat_max_v2.sample(r["particles"], rng)`, as in Stage 1 and Stage 2.
- `ellipse.min_area_ellipse(samples, p)` for the 19 p values 0.05, 0.10, ..., 0.95.
- Opponent types dig the same list at p_o = 0.5, 0.7 or 0.9, so an opponent's ellipse is column p_o.
- K = 400 virtual bombs per seed: rows of `stage1/reference_v2/<s>.npy` drawn uniformly with replacement using `np.random.default_rng([s, 3001])`.
- Points: S / (A + 6 m²) on a hit, 0 on a miss (`stage2/rules.py`, FINAL). S = 1679.3 m², so at most 279.9 per round.

| Key | Shape | Meaning |
|---|---|---|
| seeds | [300] | 0..299 |
| p | [19] | 0.05..0.95 |
| K, c, S | scalars | 400 virtual bombs, overhead 6 m², school area |
| area | [300, 19] | dug area A in m² (identical to `stage2/rounds.npz`) |
| params | [300, 19, 5] | ellipse (cx, cy, a, b, angle) |
| hit_virtual | [300, 400, 19] bool | virtual bomb k of seed s inside the p-ellipse |
| hit_real | [300, 19] bool | real bomb r["bomb"] inside the p-ellipse (identical to `rounds.npz` hit) |
| points_virtual | [300, 400, 19] | hit_virtual x S / (A + 6) |
| points_real | [300, 19] | hit_real x S / (A + 6) |

How to use it: one (seed, virtual bomb) pair is one equally likely round. Its row `points_virtual[s, k, :]` gives the points of every p in that round,
so the bot's points at p and an opponent's points at p_o come from the same row, which keeps their correlation.
For means, the K bombs of a seed are not independent: take intervals over the 300 per-seed means.

## results/joint_confirm.npz (step 3, Reporter)

The same table for the confirmation seeds 10000-10999, used once, in step 3. Made by `joint.py confirm-run <a> <b>` (4 chunks of 250 seeds in results/chunks_confirm/) and `joint.py confirm-merge`.
- Same keys and recipe as joint.npz: K = 400 virtual bombs from `stage1/reference_v2/<s>.npy`, rng `[s, 3001]`.
- Shapes have 1000 in place of 300.
- One extra key, `m` [1000, 19]: the share of the seed's reference rows inside each ellipse (the true probability m_p). For the screening seeds, m_p is in stage2/rounds.npz.

## results/confirm_eval.json (step 3, Reporter)

Made by `confirm_eval.py`. It evaluates each policy once on joint_confirm.npz, using dp.py's exact backward recursion (Grid.evaluate). `dp.atoms` is replaced by a per-seed version with seed weights.
- The per-seed version is exact for the nested model too. On the screening rows it reproduces policy_eval_c2.json to 1e-11.
- Models:
  - nested: the same virtual bomb for both players
  - independent: the opponent's hit comes from an independent virtual bomb of the same seed
  - real: both players hit or miss with the seed's real bomb; the 1000 real rows are equally weighted
- Keys:
  - checks: the step-1 checks on the confirmation table
  - screening: the same evaluation on the screening rows, which includes the real model
  - confirm, confirm_step_0.5: per model, policy and type
  - grid_step_max_abs_diff
  - bootstrap: 400 seed resamples, paired against fixed 0.85
  - real_matches: wins and ties in 100 disjoint 10-round matches on seeds 10000-10009, 10010-10019, ...
