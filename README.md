# 🐍 Q-Learning Snake

A Snake game that teaches itself to play using **Q-learning**, a reinforcement learning algorithm written from scratch in Python with NumPy.

At the start the snake knows nothing and crashes straight away. After 1,000 practice games it eats **about 20 apples per game, compared with 0.14** for a snake that moves randomly.

🔗 **Watch it play on Kaggle:** [View the notebook](https://www.kaggle.com/code/mrshaidary/q-learning-snake)

![Q-learning on Snake](chart.png)

## 👥 About this project
This was a group project for the Introduction to Artificial Intelligence module at the University of Greenwich. Our group of four compared different reinforcement learning algorithms on the same Snake game.

- My part:the Q-learning agent, the experiments and the chart (`q_learning_simple.py`)
- Shared group part: the Snake game environment that all four algorithms used (`snake_game.py`), included here so the code runs

## 🎮 How the game works
- Board: 10 × 10 squares, with one apple at a time
- Moves: go straight, turn right or turn left
- Rewards: +10 for eating an apple, −10 for hitting a wall or itself
- What the snake sees: 11 yes/no questions, such as "Is there danger ahead?", "Which way am I moving?" and "Is the apple to my left?" This gives 2,048 possible situations.

## 🧠 How Q-learning works here
The snake keeps a Q-table: a score for every move in each of the 2,048 situations. After every move it updates the score with the Q-learning rule:

```
Q[state, action] += alpha * (reward + gamma * best_future_score - Q[state, action])
```

- alpha (learning rate): how much each new experience changes the score
- gamma (discount factor): how much the snake cares about future rewards
- epsilon (exploration): how often it tries a random move instead of its best move

## 📈 Results
Average apples per game over the last 100 of 1,000 games, averaged over 5 training runs. Only one setting was changed at a time.

| Setting | Apples per game |
|---|---|
| Random snake (no learning) | 0.14 |
| alpha = 0.01 / 0.1 / 0.9 | 5.4 / 5.2 / 3.6 |
| gamma = 0.5 / 0.9 / 0.99 | 7.9 / 5.2 / 3.4 |
| fixed epsilon = 0.01 / 0.1 / 0.3 | 14.9 / 5.2 / 3.1 |
| **decaying epsilon, decay 0.95** | **21.6** |
| decaying epsilon, decay 0.99 | 17.5 |
| decaying epsilon, decay 0.995 | 16.0 |
| decay 0.99 + gamma 0.5 | 18.0 |

## 💡 What I learned
- Exploration mattered most: Starting with lots of random moves and slowly reducing them (decaying epsilon) worked about 4 times better than keeping exploration fixed at 0.1.
- Too much randomness hurts. Exploring 30% of the time stopped the snake from using what it had learned.
- A lower gamma helped. The snake only sees its immediate surroundings, so focusing on near-term rewards worked better than planning far ahead.
- A simple state is enough to learn a lot. Just 11 yes/no answers took the snake from 0.14 to about 20 apples per game.

## 🚀 Next steps
- Compare with Deep Q-Networks (DQN), which use a neural network instead of a table
- Give the snake more information about its own body so it stops trapping itself
- Try a bigger board

## ▶️ How to run
```bash
pip install -r requirements.txt
python q_learning_simple.py
```
Keep both `.py` files in the same folder. A window shows the snake playing before and after learning, then the experiment results and the chart.

## 🛠️ Tools
Python · NumPy · matplotlib

The Q-learning code follows the structure of the standard Q-learning example from GeeksforGeeks ("Q-Learning in Python").
