# Bomb Hunter

A game where a Bayesian bot (MCMC in `inference.py`) and a player dig ellipses to find a hidden bomb. See `README.md` for the maths and the file list.

## Run
- Play: `.venv/bin/python game.py`
- Sanity checks (about 1 min): `.venv/bin/python checks.py`
- Compare goal probabilities: `.venv/bin/python simulate.py`

## Agent team
Tuning the bot (sampler, scoring rule, strategy) is done by a team of subagents.
- The protocol is in `experiments/TEAM.md`: roles, shared files, limits, stages and gates. Read it before starting or continuing that work.
- The role definitions are in `.claude/agents/`: ideator, implementer, reporter, scoring-analyst and strategist.
- The main session is the Lead. It starts the subagents, checks their results and reports to the human at each gate.
