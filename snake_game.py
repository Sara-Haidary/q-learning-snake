# =============================================================
#  snake_game.py  -  THE SHARED GAME (GROUP PART)
#  All four of us import this file, so every algorithm
#  plays exactly the same Snake game.
# =============================================================
#
#  The board is 10 x 10 squares.
#  The snake starts in the middle, 3 squares long, moving right.
#  There is always one apple on the board.
#
#  MOVES (3 choices, relative to the way the snake is facing):
#     0 = go straight     1 = turn right     2 = turn left
#
#  REWARDS:
#     eat an apple ............ +10
#     hit a wall or itself .... -10  (game over)
#     any other move .......... 0
#
#  WHAT THE AI SEES (the "state") - 11 yes/no questions:
#     Is there danger straight ahead? to the right? to the left?
#     Am I moving up? down? left? right?
#     Is the apple above me? below me? to my left? to my right?
#
#  HOW TO USE IT (same for every algorithm):
#     game = SnakeGame()
#     state = game.reset()
#     new_state, reward, game_over = game.step(move)
#     game.score   -> apples eaten this game
# =============================================================

import random

SIZE = 10
UP, RIGHT, DOWN, LEFT = (-1, 0), (0, 1), (1, 0), (0, -1)
DIRECTIONS = [UP, RIGHT, DOWN, LEFT]          # in clockwise order


class SnakeGame:
    def reset(self):
        """Start a new game. Returns the first state."""
        middle = SIZE // 2
        self.snake = [(middle, 3), (middle, 2), (middle, 1)]   # head first
        self.direction = RIGHT
        self.score = 0
        self.moves_since_apple = 0
        self.place_apple()
        return self.get_state()

    def place_apple(self):
        empty = [(r, c) for r in range(SIZE) for c in range(SIZE) if (r, c) not in self.snake]
        self.apple = random.choice(empty)

    def is_danger(self, square):
        """True if moving onto this square would kill the snake."""
        r, c = square
        hits_wall = r < 0 or r >= SIZE or c < 0 or c >= SIZE
        hits_itself = square in self.snake[:-1]   # the tail moves away, so it's safe
        return hits_wall or hits_itself

    def turn(self, move):
        """Work out the new direction: 0 straight, 1 right, 2 left."""
        i = DIRECTIONS.index(self.direction)
        if move == 1:
            return DIRECTIONS[(i + 1) % 4]
        if move == 2:
            return DIRECTIONS[(i - 1) % 4]
        return self.direction

    def square_ahead(self, direction):
        head = self.snake[0]
        return (head[0] + direction[0], head[1] + direction[1])

    def get_state(self):
        """The 11 yes/no answers the AI sees (True = 1, False = 0)."""
        head = self.snake[0]
        return (
            self.is_danger(self.square_ahead(self.turn(0))),   # danger straight
            self.is_danger(self.square_ahead(self.turn(1))),   # danger right
            self.is_danger(self.square_ahead(self.turn(2))),   # danger left
            self.direction == UP,
            self.direction == DOWN,
            self.direction == LEFT,
            self.direction == RIGHT,
            self.apple[0] < head[0],                            # apple above
            self.apple[0] > head[0],                            # apple below
            self.apple[1] < head[1],                            # apple to the left
            self.apple[1] > head[1],                            # apple to the right
        )

    def step(self, move):
        """Do one move. Returns (new_state, reward, game_over)."""
        self.direction = self.turn(move)
        new_head = self.square_ahead(self.direction)
        self.moves_since_apple += 1

        # Crash, or wandering too long without eating = game over
        if self.is_danger(new_head) or self.moves_since_apple > 100:
            return self.get_state(), -10, True

        self.snake.insert(0, new_head)
        if new_head == self.apple:
            self.score += 1
            self.moves_since_apple = 0
            if len(self.snake) == SIZE * SIZE:          # filled the whole board!
                return self.get_state(), 10, True
            self.place_apple()
            return self.get_state(), 10, False

        self.snake.pop()                                 # move the tail along
        return self.get_state(), 0, False

    def board(self):
        """The board as a grid of numbers, for drawing: 0 empty, 1 body, 2 head, 3 apple."""
        grid = [[0] * SIZE for _ in range(SIZE)]
        for r, c in self.snake[1:]:
            grid[r][c] = 1
        grid[self.snake[0][0]][self.snake[0][1]] = 2
        grid[self.apple[0]][self.apple[1]] = 3
        return grid


# -------------------------------------------------------------
# Shared way to MEASURE results, so the group comparison is fair
# -------------------------------------------------------------
def average_last_100(scores):
    """Average apples eaten in the last 100 games."""
    return sum(scores[-100:]) / len(scores[-100:])


def games_to_learn(scores, target=5):
    """How many games until the 20-game average first reaches `target` apples.
    This is our 'who learns fastest' number."""
    for g in range(20, len(scores) + 1):
        if sum(scores[g - 20:g]) / 20 >= target:
            return g
    return None


# -------------------------------------------------------------
# Baseline: a snake with NO learning
# -------------------------------------------------------------
def random_snake_test():
    """A snake that moves completely randomly - the 'no learning' baseline."""
    game = SnakeGame()
    random.seed(0)
    scores = []
    for g in range(100):
        game.reset()
        over = False
        while not over:
            state, reward, over = game.step(random.randint(0, 2))
        scores.append(game.score)
    print("Random snake - average apples per game:", average_last_100(scores))


if __name__ == "__main__":
    random_snake_test()
