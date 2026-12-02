# Snake Game AI Using Q-Learning

## Requirements
- Python 3.9 or newer
- Pygame

## Setup
Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The first run trains the agent for 3,000 episodes and saves its learned Q-table in `q_table.json`.
Later runs load the saved Q-table and show the AI playing the game.

## Controls
- Close the game window to exit.
- Press SPACE after a game ends to watch another run.

## How it works
- The agent observes an 11-feature state.
- It chooses one of three relative actions: straight, right, or left.
- It receives +10 for eating food, -10 for collision, and -0.1 per ordinary move.
- The Q-table stores estimated values for each state-action pair.
- The Q-learning update uses learning rate 0.1 and discount factor 0.9.
- Epsilon-greedy exploration gradually reduces random actions during training.

## Important note for presentation
This is a compact educational Q-learning implementation using a hand-designed state representation and a tabular Q-table. It is not a deep neural network. Training outcomes can vary because exploration and the environment use randomness.
