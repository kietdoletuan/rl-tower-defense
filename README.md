# RL Tower Defense

A reinforcement learning agent that learns to play **Bloons TD 6** by playing the real game from Python.

[Results](#results) · [Method](#method) · [Usage](#usage) · [Credits](#credits)

The goal is to clear round 60 on Cubism, a Beginner map, on Medium difficulty in Standard mode.

## Results

100 test games each, with learning off. Both players could use only Dart, Ninja, Sub and Quincy.

| | Trained agent | Random play |
| --- | --- | --- |
| Wins | **72 of 100** | 0 of 100 |
| Average round reached | 55.4 | 24.1 |
| Median round reached | 60 | 27 |

![Win rate over the last 50 games during training](project/figures/training_win_rate.png)

Snipers were banned after a first training run, where the agent relied on them and ignored placement. The final agent was then trained from scratch.

Limits: one map, one difficulty and one training run. Most losses came at rounds 41 and 48.

## Method

```
Python  <-- HTTP on localhost -->  Jev bridge mod  <-->  Bloons TD 6
```

- **Sees:** cash, lives, round, the towers on the board and the shape of the track.
- **Does:** starts the round, places a tower or buys an upgrade.
- **Reward:** surviving rounds, keeping lives, investing in towers and winning.
- **Learns:** Double DQN with a small attention network (about 90,000 parameters) that scores every possible action. It trained on a CPU for 993 games, about 9 hours, with the game running at up to 100x speed.

![Architecture of the network that scores every possible action](project/figures/architecture.png)

T is the number of towers on the board and A is the number of possible actions.

Before the game, I wrote the basic algorithms from scratch in [`fundamentals/`](fundamentals): value iteration, Q-learning and SARSA on FrozenLake, then DQN on CartPole and LunarLander.

## Usage

Python 3.11:

```bash
pip install torch numpy matplotlib "gymnasium[box2d]"
```

The scripts in `fundamentals/` need nothing else. The agent also needs Bloons TD 6 on the main menu, running with my modified bridge mod, which is not included here.

```bash
cd project/scripts
python test.py                      # train for up to 9 hours
python evaluate.py <checkpoint>     # trained agent against random play, 100 games each
```

Runs and checkpoints are saved in `project/outputs/`. No trained checkpoint is included.

## Credits

- The bridge mod is [jev-game-lab](https://github.com/greenlittleapple/jev-game-lab) by greenlittleapple (MIT license). I use it with two changes: raising the speed cap from 10x to 100x, and closing the collection event screen when it opens over the main menu.
- Bloons TD 6 belongs to Ninja Kiwi. This is an unofficial learning project.
