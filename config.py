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

# --- MCMC (Metropolis-Hastings) ---
MCMC_BURN_IN = 3000       # first steps thrown away (chain still "forgetting" its start)
MCMC_SAMPLES = 4000       # samples of b kept afterwards
MCMC_THIN = 3             # keep every 3rd step (neighbouring steps are very alike)
# Remember that we are doing a random walk over s = (b,c,w)
STEP_B = 1.0              # random-walk step size for the bomb position b
STEP_C = 3.0              # ... for the decoy centre c
STEP_W = 0.05             # ... for the mixture weights w

# --- Game ---
ROUNDS = 10
BOT_P = 0.45              # the bot's probability goal, chosen with simulate.py
BOT_P_LEVELS = (0.9, 0.7, 0.6)   # goals of the old strategy (commented out in bot.py)

# --- Screen ---
SCALE = 10                # pixels per metre
PANEL_W = 340             # width of the side panel in pixels
