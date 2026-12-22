# Agent team protocol: tuning the bot

Every agent reads this file before it starts work. It sets out who does what, how agents share work, how long they run and how results reach the human.

## 1. Roles and relationships

```
                    Human (decides at every gate)
                              |
                    Lead (main Claude session)
        plans, starts agents, passes messages, checks results, writes stage reports
                              |
  Stage 1:   Ideator --ideas--> Implementer --code--> Reporter
                ^                                       |
                +--------------- results ---------------+
  Stage 2:   Scoring analyst (proposes rules, plots the curves)
  Stage 3:   Strategist --strategy--> Reporter (checks it with full matches)
```

- **Human:** approves the start of each stage, picks the winners at the gates and approves the final change to the game.
- **Lead:** the only one who talks to the human. Starts and continues subagents, passes work between them and checks each result before passing it on. Never trusts a claim it hasn't checked: it runs smoke tests and reads the code.
- **Subagents:** have one role each and never do another role's work. They can't talk to each other directly. All communication goes through the **board** (files, section 3) and through the Lead. Each role is defined in `.claude/agents/<role>.md`.
- **Fresh agents for each stage.** A subagent is a separate Claude with its own memory: it does one task, reports and stops. Nothing an agent remembers carries over to the next stage; what matters carries over through the files and the stage reports. Within a stage, an agent is **continued** (SendMessage) instead of restarted when its next task needs what it already learned. For example, the Ideator remembers which ideas failed.
- **Nobody grades their own work.** The agent that builds something is never the agent that judges it.

| Role | Stage | Writes | Main tools |
|---|---|---|---|
| Ideator | 1 | `board/ideas.md` | read, web (Sewell PDF) |
| Implementer | 1 | `stage1/samplers/`, `board/implemented.md` | read, write, shell |
| Reporter | 1, 3 | `stageN/bench.py`, `stageN/results/` | read, write, shell |
| Scoring analyst | 2 | `stage2/` | read, write, shell |
| Strategist | 3 | `stage3/strategy.py` | read, write, shell |

## 2. Ground rules for every agent

1. Write only inside `experiments/`. Never edit `bot.py`, `inference.py`, `config.py`, `world.py`, `ellipse.py`, `school.py` or `game.py`. Read them freely and import from them.
2. Never commit, push or install packages. If a package is needed, say so in your report.
3. Code follows the comment style in the user's CLAUDE.md: a short `#` comment above each step and a one-line docstring per function.
4. Everything is reproducible: random numbers come from `np.random.default_rng(seed)`, and seeds come from the fixed lists in section 5.
5. Report honestly. Give a negative result in full and write "not tested" where something wasn't tested. Never tune a method on the confirmation seeds.
6. End every task by saving a report in the format of section 6 to `board/reports/`, and return the same text as your final message.

## 3. The board (shared files)

```
experiments/
  TEAM.md                    this protocol
  board/
    log.md                   one line per event, written by the Lead (who did what, when)
    ideas.md                 Ideator: ranked idea cards (format below)
    implemented.md           Implementer: idea -> file -> smoke-test status
    reports/                 every subagent report, one file per task:
                             <stage>-<cycle>-<role>.md, e.g. s1-c2-reporter.md
  stage1/
    samplers/<name>.py       one sampler per file, same signature as inference.metropolis_hastings
    bench.py                 Reporter's benchmark harness (fixed after cycle 0)
    results/<name>.json      raw numbers per sampler
    REPORT.md                Lead's stage report for the human
  stage2/  ...               scoring rules, curves, REPORT.md
  stage3/  ...               strategy, win rates, REPORT.md
```

An **idea card** in `ideas.md` holds:
- name
- one-line idea
- why it should help here (bomb/decoy swaps, correlated b and c, w near its bound ...)
- exact algorithm steps
- tuning knobs
- the source (a Sewell § number, a paper or "own")
- expected cost per round

## 4. Time and size limits

Subagents have no clock of their own, so the limits are set as budgets:

| Limit | Value |
|---|---|
| One shell command | at most 10 min; longer simulations run in the background |
| Bot thinking time | at most **1.0 s per round** on average (today about 0.55 s). A slower sampler is disqualified, since the game must stay playable |
| Stage 1 cycles | at most 3 ideation cycles, at most 4 new samplers per cycle |
| Stop early | when a full cycle produces no sampler that beats the current best beyond the margin of error (on the stage's main metric) |
| Simulation cores | 6 of the 8 (`Pool(6)`), so the machine stays usable |
| Timing runs | on 1 core, while nothing else runs, so seconds per round are comparable |

If an agent hits a limit, it stops and reports what it has. It doesn't push on.

## 5. Fixed experiment settings

- **Screening seeds:** `range(0, 300)`, used while developing and comparing.
- **Confirmation seeds:** `range(10_000, 11_000)`, used only once per stage, on the finalists, to confirm the winner. This prevents picking a method that happens to suit the screening rounds.
- **Paired comparison:** every method plays exactly the same rounds (same seeds). Methods are compared by the per-round difference in points, which has far less noise than comparing two separate averages.
- **Margin of error:** 95% intervals. For a hit rate: 1.96 * sqrt(r(1-r)/n). For a mean difference: 1.96 * sd / sqrt(n).

## 6. Report format (every subagent, every task)

Saved to `board/reports/<stage>-<cycle>-<role>.md`, for example `s1-c0-reporter.md` or `s2-c1-scoring-analyst.md`. A task without cycles uses `c1`.

```
ROLE / TASK:   ...
DONE:          what was produced (file paths)
RESULT:        the numbers or the decision, in a small table
CONFIDENCE:    what was verified and how; what was not
PROBLEMS:      bugs, surprises, limits hit
NEXT:          what the next role needs to know
```

## 7. Stages

### Stage 1: the best sampler
Fixed: the current scoring (school area / dug area) and a bot that always digs the smallest **90%** ellipse.

**Cycle 0 (baseline):** the Reporter builds `bench.py` and runs it on the current sampler. This tests the harness and gives the baseline numbers.

**Cycles 1 to 3:**
1. **Ideator:** reads the model (`inference.py`, `world.py`, README, Sewell §14–15 if useful) and the latest results, then writes up to 4 ranked idea cards. Candidates include adaptive step sizes, Gibbs sampling with labels for each particle's source, parallel tempering, better starting points, mixing several chains and Rao-Blackwellised estimates.
2. **Implementer:** codes the cards one by one in `stage1/samplers/`. Each must pass a smoke test: it runs, returns an array of shape (n, 2) and, on one round with c and w frozen, agrees with `checks.check_mcmc_against_grid`. Anything that fails is reported, not handed on.
3. **Reporter:** runs `bench.py` on the new samplers over the screening seeds and writes `results/<name>.json`.
4. **Lead:** checks the numbers, updates `log.md`, sends the results to the Ideator for the next cycle, and posts a short update to the human.

**Metrics** (changed by the human after cycle 1: the question is whether "p%" really means p%; points are decided in later stages):

*The reference posterior.* For each round, two long runs with two different algorithms: the baseline MH and the Gibbs sampler (`reference_long`).
- First check that the two runs agree. If they don't, stop and report: then neither can serve as the truth.
- Then pool them into one reference sample set and cache it in `stage1/reference/`, so it is computed only once per round.
- Using two algorithms means a bug in one of them can't hide.

*The p-ellipses.* Calibration is checked at **p = 0.5, 0.7 and 0.9**, not only 0.9, because Stage 3 will choose p.

1. **Calibration error (main metric, lower is better).**
   - For each round and each p, m = the share of the reference samples inside the sampler's p-ellipse. m is the true probability of that ellipse, so a perfect sampler gives m = p.
   - Calibration error = the mean of |m − p| over the rounds and the three p's, with a 95% interval. It is compared paired against the best sampler so far.
   - Also reported: the bias, which is the mean of (m − p) for each p. It shows whether the ellipses are too small or too large.
2. **Hit rate (pass/fail):** the true bomb must be inside the 90% ellipse in at least **85%** of rounds. This is an end-to-end check that doesn't depend on the reference. Hit rates at 50% and 70% are reported too.
3. **Speed (pass/fail):** at most 1.0 s per round.
4. **For information:** mean points, effective samples per second, R-hat over 4 chains and the bomb/decoy swap diagnostics.

*Stop early* (section 4) now means a full cycle produces no sampler whose calibration error beats the best so far beyond the margin of error.

**Gate 1:** the top 2 run on the confirmation seeds. The Lead writes `stage1/REPORT.md`, and the human picks the sampler.

### Stage 2: the scoring rule
Fixed: the Stage 1 sampler.

1. **Scoring analyst** (new agent): proposes 3 to 5 scoring rules, for example S/A, log(S/A), a capped S/A or a penalty for a miss. The Lead shows the list to the human before anything is simulated.
2. **Scoring analyst:** for each rule, plots the bot's expected points per round against p (0.05 to 0.95) on the screening seeds, with error bands. One plot, one curve per rule.
3. **Lead:** writes `stage2/REPORT.md` with the plot and a note per curve. Does it peak at a middle p, which means skill is rewarded? Or does it peak at p near 0, which means gambling is rewarded? How large is the spread of points?

**Gate 2:** the human picks the rule with the most sensible gameplay.

### Stage 3: the strategy that wins most often
Fixed: the Stage 1 sampler and the Stage 2 rule.

1. **Reporter** (new agent): simulates, for each p, the distribution of the bot's points, and the opponent's points under the agreed opponent model.
2. **Strategist** (new agent): computes the strategy that maximises P(bot wins after 10 rounds). The strategy may change p with the score gap and the rounds left, and is found by working backwards from the last round (dynamic programming). A fixed-p strategy is computed too, for comparison.
3. **Reporter:** checks both by playing full 10-round matches on the confirmation seeds.

**Gate 3:** the human approves. Only then does the Lead move the winners into the game, run `checks.py` and show the diff:
- the sampler goes into `inference.py`
- the scoring rule goes into `bot.points` (which `game.py` uses for both players)
- the strategy goes into `bot.decide` and `config.py` Nothing is committed unless the human asks.

## 8. How results reach the human

- **During a stage:** one short message from the Lead after each cycle, giving what was tried, the best so far and what comes next.
- **At each gate:** `stageN/REPORT.md` with a results table, a plot, the winner, honest caveats and the decision the human needs to make. Work stops until the human answers.
- **At any time:** `board/log.md` shows the full history.
