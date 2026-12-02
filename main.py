import pygame
import random
import json
import os
import sys
import asyncio

# ------------------------------------------------------------
# SNAKE GAME AI USING Q-LEARNING
# Install: pip install pygame
# Run:     python main.py
# ------------------------------------------------------------

GRID_SIZE = 20
CELL_SIZE = 25
WIDTH = GRID_SIZE * CELL_SIZE
HEIGHT = GRID_SIZE * CELL_SIZE
MODEL_FILE = "q_table.json"

# Directions: RIGHT, DOWN, LEFT, UP
DIRECTIONS = [(1, 0), (0, 1), (-1, 0), (0, -1)]

# Q-learning hyperparameters
LEARNING_RATE = 0.1       # alpha
DISCOUNT_FACTOR = 0.9     # gamma
EPSILON_START = 1.0       # exploration probability at start
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.995
EPISODES = 3000

REWARD_FOOD = 10
REWARD_COLLISION = -10
REWARD_STEP = -0.1


class SnakeEnvironment:
    """Game rules and state information, without drawing graphics."""

    def __init__(self):
        self.reset()

    def reset(self):
        cx, cy = GRID_SIZE // 2, GRID_SIZE // 2
        self.snake = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.direction = 0  # initially RIGHT
        self.score = 0
        self.steps_without_food = 0
        self.done = False
        self.place_food()
        return self.get_state()

    def place_food(self):
        empty = [
            (x, y)
            for x in range(GRID_SIZE)
            for y in range(GRID_SIZE)
            if (x, y) not in self.snake
        ]
        self.food = random.choice(empty) if empty else None

    def turn_direction(self, action):
        # Actions: 0 = straight, 1 = turn right, 2 = turn left
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

    def is_collision(self, point):
        x, y = point
        if x < 0 or x >= GRID_SIZE or y < 0 or y >= GRID_SIZE:
            return True

        # Moving into the current tail position is allowed if the tail
        # moves away on this step. The final body check is handled in step().
        return False

    def danger_in_direction(self, relative_turn):
        direction = (self.direction + relative_turn) % 4
        dx, dy = DIRECTIONS[direction]
        head_x, head_y = self.snake[0]
        next_point = (head_x + dx, head_y + dy)

        if self.is_collision(next_point):
            return True

        # Tail is excluded because it normally moves away when not eating.
        body_to_check = self.snake[:-1]
        return next_point in body_to_check

    def get_state(self):
        head_x, head_y = self.snake[0]
        food_x, food_y = self.food if self.food is not None else (head_x, head_y)

        # 11 binary features:
        # 1-3 danger straight/right/left
        # 4-7 current direction (right/down/left/up)
        # 8-11 food is left/right/up/down of the head
        state = [
            int(self.danger_in_direction(0)),
            int(self.danger_in_direction(1)),
            int(self.danger_in_direction(3)),
            int(self.direction == 0),
            int(self.direction == 1),
            int(self.direction == 2),
            int(self.direction == 3),
            int(food_x < head_x),
            int(food_x > head_x),
            int(food_y < head_y),
            int(food_y > head_y),
        ]
        return tuple(state)

    def step(self, action):
        if self.done:
            return self.get_state(), 0, True

        self.turn_direction(action)
        dx, dy = DIRECTIONS[self.direction]
        head_x, head_y = self.snake[0]
        new_head = (head_x + dx, head_y + dy)

        eating = new_head == self.food

        # If not eating, the tail moves away, so exclude it from collision.
        body_to_check = self.snake if eating else self.snake[:-1]
        if self.is_collision(new_head) or new_head in body_to_check:
            self.done = True
            return self.get_state(), REWARD_COLLISION, True

        self.snake.insert(0, new_head)

        if eating:
            self.score += 1
            self.steps_without_food = 0
            self.place_food()
            reward = REWARD_FOOD
        else:
            self.snake.pop()
            self.steps_without_food += 1
            reward = REWARD_STEP

        # Stop an episode if the snake wanders too long without finding food.
        if self.steps_without_food > 100 * len(self.snake):
            self.done = True
            return self.get_state(), REWARD_COLLISION, True

        if self.food is None:  # board completely filled
            self.done = True

        return self.get_state(), reward, self.done


def state_key(state):
    """Convert a tuple of bits into a JSON-friendly dictionary key."""
    return "".join(str(bit) for bit in state)


def choose_action(q_table, state, epsilon):
    """Epsilon-greedy policy: explore sometimes, otherwise use best action."""
    key = state_key(state)
    if random.random() < epsilon:
        return random.randrange(3)

    values = q_table.get(key, [0.0, 0.0, 0.0])
    best_value = max(values)
    best_actions = [i for i, value in enumerate(values) if value == best_value]
    return random.choice(best_actions)


def train_agent():
    env = SnakeEnvironment()
    q_table = {}
    epsilon = EPSILON_START
    scores = []

    print("Training the Snake AI. Please wait...")
    for episode in range(1, EPISODES + 1):
        state = env.reset()
        total_score = 0
        steps = 0

        while not env.done:
            action = choose_action(q_table, state, epsilon)
            next_state, reward, done = env.step(action)

            key = state_key(state)
            next_key = state_key(next_state)

            if key not in q_table:
                q_table[key] = [0.0, 0.0, 0.0]
            if next_key not in q_table:
                q_table[next_key] = [0.0, 0.0, 0.0]

            old_value = q_table[key][action]
            if done:
                target = reward
            else:
                target = reward + DISCOUNT_FACTOR * max(q_table[next_key])

            q_table[key][action] = old_value + LEARNING_RATE * (target - old_value)

            state = next_state
            total_score = env.score
            steps += 1

            if steps > 5000:
                break

        scores.append(total_score)
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        if episode % 250 == 0:
            recent_avg = sum(scores[-250:]) / min(250, len(scores))
            print(
                f"Episode {episode}/{EPISODES} | "
                f"Average score (last 250): {recent_avg:.2f} | "
                f"Epsilon: {epsilon:.3f}"
            )

    with open(MODEL_FILE, "w", encoding="utf-8") as file:
        json.dump(q_table, file)

    print(f"Training completed. Q-table saved to {MODEL_FILE}")
    return q_table


def load_or_train():
    if os.path.exists(MODEL_FILE):
        try:
            with open(MODEL_FILE, "r", encoding="utf-8") as file:
                table = json.load(file)
            print(f"Loaded trained Q-table from {MODEL_FILE}")
            return table
        except (json.JSONDecodeError, OSError):
            print("Saved Q-table could not be read. Training a new model.")
    return train_agent()


def draw_game(screen, font, env, episode_score):
    screen.fill((25, 25, 30))

    # Draw subtle grid
    for x in range(0, WIDTH, CELL_SIZE):
        pygame.draw.line(screen, (42, 42, 48), (x, 0), (x, HEIGHT))
    for y in range(0, HEIGHT, CELL_SIZE):
        pygame.draw.line(screen, (42, 42, 48), (0, y), (WIDTH, y))

    # Food
    if env.food is not None:
        fx, fy = env.food
        pygame.draw.rect(
            screen, (235, 65, 65),
            (fx * CELL_SIZE + 3, fy * CELL_SIZE + 3,
             CELL_SIZE - 6, CELL_SIZE - 6),
            border_radius=7
        )

    # Snake body and head
    for index, (x, y) in enumerate(env.snake):
        color = (90, 220, 120) if index == 0 else (45, 160, 90)
        pygame.draw.rect(
            screen, color,
            (x * CELL_SIZE + 2, y * CELL_SIZE + 2,
             CELL_SIZE - 4, CELL_SIZE - 4),
            border_radius=5
        )

    label = font.render(
        f"AI Snake | Food eaten: {episode_score} | Close window to exit",
        True, (245, 245, 245)
    )
    screen.blit(label, (10, 8))
    pygame.display.flip()


async def watch_agent(q_table):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake Game AI Using Q-Learning")
    font = pygame.font.SysFont("Arial", 18)
    clock = pygame.time.Clock()

    env = SnakeEnvironment()
    state = env.get_state()
    running = True
    pause_after_game = False

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                env = SnakeEnvironment()
                state = env.get_state()
                pause_after_game = False

        if not env.done:
            action = choose_action(q_table, state, epsilon=0.0)
            state, _, _ = env.step(action)
        else:
            pause_after_game = True

        draw_game(screen, font, env, env.score)

        if pause_after_game:
            message = font.render(
                "Game over - press SPACE to watch another run",
                True, (255, 220, 100)
            )
            screen.blit(message, (10, HEIGHT - 28))
            pygame.display.flip()

        clock.tick(12)  # display speed; lower or raise as desired
        await asyncio.sleep(0)

    pygame.quit()


async def main():
    print("=" * 55)
    print("       SNAKE GAME AI USING Q-LEARNING")
    print("=" * 55)
    learned_q_table = load_or_train()
    await watch_agent(learned_q_table)


if __name__ == "__main__":
    if sys.platform == "emscripten":
        asyncio.create_task(main())
    else:
        asyncio.run(main())
