# Lunar Lander: from crash to landing in 90 seconds

by kvk Satish

A player for the game Lunar Lander learns to land by trial and error. No rule is written by hand. The training runs on a laptop processor, with no GPU.

| Before the training | After 90 seconds of training |
|---|---|
| ![The lander crashes](results/before_training.gif) | ![The lander lands](results/after_training.gif) |

## The result

The game gives a score for each landing. A mean score of 200 or more counts as "solved".

| Steps of training | Minutes | Mean score in 20 test landings | Spread |
|---|---|---|---|
| 0 | 0 | -326.9 | |
| 100,000 | 0.17 | -133.8 | 65.2 |
| 200,000 | 0.37 | -163.9 | 51.9 |
| 300,000 | 0.68 | -150.7 | 50.1 |
| 400,000 | 1.00 | 115.3 | 110.2 |
| 500,000 | 1.29 | 178.2 | 98.4 |
| 600,000 | 1.55 | **239.7** | 53.4 |

The training stops when the mean score is 200 or more. These numbers are from one run with seed 0 on an Apple M4 Pro. The file `results/progress.csv` holds them. Your numbers can be a little different.

## How this compares

| Player | Mean score | Source |
|---|---|---|
| Random actions | about -327 | This repository |
| This player, 600,000 steps | 239.7 | This repository |
| "Solved" line of the game | 200 | [Gymnasium documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/) |
| PPO models that other people published | about 260 to 285 | Model cards on Hugging Face, for example [this one](https://huggingface.co/oaillihp/ppo-LunarLander-v2). The authors report these numbers themselves, mostly after longer training. |

## Run it

```bash
uv sync
uv run python scripts/train_lunar_lander.py
```

The script writes to `output/lunar_lander/`: the score record, the trained player, and one picture before and after.

To train for a fixed number of steps: `uv run python scripts/train_lunar_lander.py 1000000`

## How it works

- **The game:** `LunarLander-v3` from Gymnasium. The player sees 8 numbers (position, speed, angle, leg contact) and selects one of 4 actions (no engine, left engine, main engine, right engine).
- **The method:** PPO (proximal policy optimization) from Stable-Baselines3. 16 copies of the game run at one time.
- **The settings:** the public tuned set for this game from RL Baselines3 Zoo.

## What is in the folders

| Path | What it is |
|---|---|
| `scripts/train_lunar_lander.py` | The full training, in one file |
| `results/progress.csv` | The score at each test point |
| `results/lunar_lander_player.zip` | The trained player |
| `results/*.gif` | One landing before and one after the training |

## Credits

| What | From |
|---|---|
| The game | Gymnasium (Farama Foundation) |
| PPO | Schulman et al., 2017, "Proximal Policy Optimization Algorithms" |
| The PPO code and the tuned settings | Stable-Baselines3 and RL Baselines3 Zoo (DLR-RM) |

## License

MIT. See the file `LICENSE`.
