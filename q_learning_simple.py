# Q-Learning for our Snake game  -  Sara Haidary (individual part)
# Same structure as the standard Q-learning example (GeeksforGeeks, "Q-Learning in Python")
# Needs snake_game.py in the same folder.

import random
import numpy as np
import matplotlib
try:
    import tkinter
    matplotlib.use("TkAgg")      # open a real pop-up window (not PyCharm's still-picture panel)
except Exception:
    pass
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from snake_game import SnakeGame

# ---- 1. Settings ----
n_states = 2048        # the snake sees 11 yes/no answers -> 2 x 2 x ... (11 times) = 2048 situations
n_actions = 3          # 0 = straight, 1 = turn right, 2 = turn left
games = 1000           # how many games to learn from


def state_number(answers):
    """Turn the 11 yes/no answers into one number from 0 to 2047 (one row of the Q-table)."""
    return int("".join("1" if a else "0" for a in answers), 2)


# ---- 2. Training ----
def train(alpha=0.1, gamma=0.9, epsilon=0.1, decay=1.0):
    Q = np.zeros((n_states, n_actions))    # the Q-table: all scores start at 0
    game = SnakeGame()
    apples = []                             # apples eaten in each game

    for g in range(games):
        state = state_number(game.reset())
        game_over = False

        while not game_over:
            # Choose: random move (explore) or best move (exploit)
            if random.random() < epsilon:
                action = random.randint(0, 2)
            else:
                action = np.argmax(Q[state])

            # Do the move
            answers, reward, game_over = game.step(action)
            next_state = state_number(answers)

            # Learn: the Q-learning rule
            future = 0 if game_over else np.max(Q[next_state])
            Q[state, action] += alpha * (reward + gamma * future - Q[state, action])

            state = next_state

        apples.append(game.score)
        epsilon = epsilon * decay           # advanced feature: explore less over time

    return Q, apples


# ---- 3. Train the snake, then WATCH it play our Snake game ----
random.seed(1)
Q_fixed, fixed = train(epsilon=0.1)                      # normal settings
Q_best, decaying = train(epsilon=1.0, decay=0.99)        # with decaying exploration
print("First 20 games:", np.mean(decaying[:20]), "apples   Last 100 games:", np.mean(decaying[-100:]), "apples")

colours = ListedColormap(["#F7F6F2", "#2E8B57", "#14532D", "#D9342B"])   # empty, body, head, apple

def play(Q, title):
    """Play one game of Snake using the Q-table, and show every move in a window."""
    game = SnakeGame()
    state = state_number(game.reset())
    game_over = False
    plt.figure("Snake game")
    while not game_over:
        answers, reward, game_over = game.step(np.argmax(Q[state]))   # best move from the Q-table
        state = state_number(answers)
        plt.clf()
        plt.imshow(game.board(), cmap=colours, vmin=0, vmax=3)
        plt.title(f"{title} - apples: {game.score}")
        plt.xticks([]); plt.yticks([])
        plt.pause(0.08)
    print(title, "ate", game.score, "apples")
    plt.pause(1.5)

play(np.zeros((n_states, n_actions)), "BEFORE learning")   # empty Q-table: knows nothing
play(Q_best, "AFTER learning")                            # trained Q-table


# ---- 4. Experiments: change one setting at a time ----
def test(name, **settings):
    """Train 5 times and print the average apples per game in the last 100 games."""
    random.seed(1)                          # same random numbers for every test = fair comparison
    results = [np.mean(train(**settings)[1][-100:]) for run in range(5)]
    print(f"{name:32s} {np.mean(results):.1f} apples per game")

print("\nAverage over 5 runs, last 100 of 1000 games:")
test("alpha = 0.01", alpha=0.01)
test("alpha = 0.1", alpha=0.1)
test("alpha = 0.9", alpha=0.9)
test("gamma = 0.5", gamma=0.5)
test("gamma = 0.9", gamma=0.9)
test("gamma = 0.99", gamma=0.99)
test("epsilon = 0.01 (fixed)", epsilon=0.01)
test("epsilon = 0.1 (fixed)", epsilon=0.1)
test("epsilon = 0.3 (fixed)", epsilon=0.3)
test("decaying epsilon, decay 0.95", epsilon=1.0, decay=0.95)
test("decaying epsilon, decay 0.99", epsilon=1.0, decay=0.99)
test("decaying epsilon, decay 0.995", epsilon=1.0, decay=0.995)
test("decay 0.99 + gamma 0.5", epsilon=1.0, decay=0.99, gamma=0.5)


# ---- 5. Chart: fixed vs decaying exploration ----
smooth = lambda x: np.convolve(x, np.ones(20) / 20, mode="valid")   # average of 20 games
plt.figure("Chart")
plt.plot(smooth(fixed), label="fixed epsilon = 0.1")
plt.plot(smooth(decaying), label="decaying epsilon")
plt.xlabel("Game number")
plt.ylabel("Apples eaten (average of 20 games)")
plt.title("Q-learning on Snake")
plt.legend()
plt.savefig("chart.png")
plt.show()
