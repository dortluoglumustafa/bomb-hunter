"""Every constant of the game in one place. Lengths are in metres."""

# --- The field: the whole visible rectangle, F = [0, FIELD_W] x [0, FIELD_H] ---
# (y grows downwards, like on the screen)
FIELD_W = 100.0
FIELD_H = 75.0
FIELD_AREA = FIELD_W * FIELD_H          # |F|, used by the uniform background PDF

# --- Particles ---
MEAN_PARTICLES = 60       # total count K ~ Poisson(MEAN_PARTICLES)
SIGMA_BOMB = 2.5          # sigma_1: spread of particles 1 around the bomb
SIGMA_DECOY = 7.0         # sigma_2: spread of the decoy noise cluster (wider)
W_BOMB_MIN = 0.2          # the bomb's share of particles is at least 20% (probabilistically)
                          # (with ~60 particles: at least ~12 expected from the bomb)
                          # Having 0 particles from the bomb is possible, but one in a millions chance

# The decoy centre c is uniform on this box D. It keeps 3*SIGMA_DECOY away from
# the field edge, so almost no decoy particle falls off-screen.
DECOY_BOX = (3 * SIGMA_DECOY, 3 * SIGMA_DECOY,
             FIELD_W - 3 * SIGMA_DECOY, FIELD_H - 3 * SIGMA_DECOY)   # (x0, y0, x1, y1)

# --- MCMC: Gibbs sampler (used by the bot) ---
GIBBS_BURN_IN = 1500      # first sweeps thrown away (the slowest of 2930 test chains needed 938 to settle)
GIBBS_SWEEPS = 4000       # sweeps kept afterwards
GIBBS_DRAWS = 10          # samples of b saved per sweep, so 40000 in total
GIBBS_JUMP = 0.25         # chance of also trying a big jump at the end of a sweep
GIBBS_TRIES = 20          # tries to land inside the allowed area before using the backup step

# --- MCMC: Metropolis-Hastings (the old sampler, still used by simulate.py) ---
MCMC_BURN_IN = 3000       # first steps thrown away (chain still "forgetting" its start)
MCMC_SAMPLES = 4000       # samples of b kept afterwards
MCMC_THIN = 3             # keep every 3rd step (neighbouring steps are very alike)
# Remember that we are doing a random walk over s = (b,c,w)
STEP_B = 1.0              # random-walk step size for the bomb position b
STEP_C = 3.0              # ... for the decoy centre c
STEP_W = 0.05             # ... for the mixture weights w

# --- Game ---
ROUNDS = 10
SCORE_OVERHEAD = 6.0      # m² added to every dug area in the score, so tiny digs don't pay a jackpot
                          # 6 makes p = 0.85 earn the most points on average (see experiments/stage2/REPORT.md)

# --- Bot's strategy (see choose_p in bot.py) ---
# gap = bot's score - player's score, chosen in experiments/stage3/REPORT.md
BOT_P = 0.85              # the bot's usual probability goal
BOT_P_SMALL = 0.65        # goal when the scores are close near the end
BOT_P_WIDE = 0.95         # goal when a little behind or ahead near the end
BOT_LAST_ROUNDS = 3       # the score changes the goal only in the last 3 rounds
BOT_CLOSE_GAP = 30        # close: less than 30 points apart
BOT_BEHIND_GAP = 100      # a little behind: by less than 100 points
BOT_AHEAD_GAP = 60        # ahead: by at least 60 points
BOT_P_LEVELS = (0.9, 0.7, 0.6)   # goals of the old strategy (commented out in bot.py)

# --- Screen ---
SCALE = 10                # pixels per metre
PANEL_W = 340             # width of the side panel in pixels
