"""Compares goal probabilities p for the bot. Run:  .venv/bin/python simulate.py"""

from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

import bot
import ellipse
import inference
import world

ROUNDS = 500
P_LEVELS = np.arange(10, 100, 5) / 100      # 0.10, 0.15, ..., 0.95


# Example output for 3 levels of p:
# [[900.0, 0.0], [750.0, 1250.0], [450.0, 500.0]]   one (expected, actual) row per p
def play_round(seed):
    """Plays one round with every p and returns the points"""
    # The seed decides the round, so running the script again gives the same results
    rng = np.random.default_rng(seed)
    r = world.new_round(rng)

    # Sampling is the slow part, so all the p's share the same samples
    # This is also fairer: every p faces exactly the same round
    samples = inference.metropolis_hastings(r["particles"], rng)

    rows = []
    for p in P_LEVELS:
        ell = ellipse.min_area_ellipse(samples, p)
        points = bot.points(ell)
        found = ellipse.contains(ell, [r["bomb"]])[0]
        rows.append([p * points, points if found else 0.0])
    return rows


def print_table(expected, actual, margin, found):
    """Prints one row per p"""
    print("   p   expected   actual   margin   bomb found")
    for i, p in enumerate(P_LEVELS):
        print(f"{p:4.0%} {expected[i]:10.0f} {actual[i]:8.0f} {margin[i]:8.0f} {found[i]:12.0%}")


def draw_graph(expected, actual, margin):
    """Saves the graph of mean points against p"""
    plt.plot(P_LEVELS * 100, expected, marker="o", label="Expected points")
    plt.plot(P_LEVELS * 100, actual, marker="o", label="Actual points")
    plt.fill_between(P_LEVELS * 100, actual - margin, actual + margin,
                     color="C1", alpha=0.2, label="95% margin of error (actual)")
    plt.xlabel("Goal probability p (%)")
    plt.ylabel("Mean points per round")
    plt.title(f"Bot's mean points for each p ({ROUNDS} rounds)")
    plt.ylim(bottom=0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig("simulation.png", dpi=150)


# Each worker process imports this file again, so the main part must stay under this check
if __name__ == "__main__":
    # Play the rounds on 4 CPU cores at the same time
    with Pool(4) as pool:
        results = np.array(pool.map(play_round, range(ROUNDS)))   # shape (ROUNDS, number of p's, 2)

    # Average over the rounds (axis 0)
    expected, actual = results[:, :, 0].mean(axis=0), results[:, :, 1].mean(axis=0)
    found = (results[:, :, 1] > 0).mean(axis=0)

    # 95% margin of error of a mean: 1.96 * standard deviation / sqrt(n)
    margin = 1.96 * results[:, :, 1].std(axis=0, ddof=1) / np.sqrt(ROUNDS)

    print_table(expected, actual, margin, found)
    draw_graph(expected, actual, margin)
