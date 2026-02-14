"""Train a player for Lunar Lander with real reinforcement learning (PPO). No rules are written.

Use:  uv run python scripts/train_lunar_lander.py [total_steps]
It writes to output/lunar_lander/: progress.csv, the model, and one GIF before and after.
A mean score of 200 or more in the test landings means "solved".
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import SubprocVecEnv

GAME = "LunarLander-v3"
FOLDER = Path("output/lunar_lander")
COPIES = 16  # games that run at one time
TEST_LANDINGS = 20
SOLVED_SCORE = 200.0


def record_gif(model: PPO | None, path: Path, seed: int = 7) -> float:
    """Play one landing and save it as a GIF. model None = random actions."""
    game = gym.make(GAME, render_mode="rgb_array")
    observation, _ = game.reset(seed=seed)
    frames, score, done = [], 0.0, False
    while not done:
        action = game.action_space.sample() if model is None else int(model.predict(observation, deterministic=True)[0])
        observation, reward, terminated, truncated, _ = game.step(action)
        score += float(reward)
        done = terminated or truncated
        frames.append(Image.fromarray(game.render()))
    game.close()
    frames[0].save(path, save_all=True, append_images=frames[1::2], duration=40, loop=0)
    return score


class ProgressLog(BaseCallback):
    """Test the player at fixed points and write the mean score."""

    def __init__(self, test_every: int, started: float) -> None:
        super().__init__()
        self.test_every, self.started, self.next_test = test_every, started, test_every
        self.test_game = gym.make(GAME)
        self.rows: list[tuple[int, float, float, float]] = []

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_test:
            self.next_test += self.test_every
            mean, spread = evaluate_policy(self.model, self.test_game, n_eval_episodes=TEST_LANDINGS)
            minutes = (time.monotonic() - self.started) / 60
            self.rows.append((self.num_timesteps, round(minutes, 2), round(mean, 1), round(spread, 1)))
            print(f"steps {self.num_timesteps:>8}  minutes {minutes:5.1f}  mean score {mean:7.1f}  spread {spread:6.1f}",
                  flush=True)
            if mean >= SOLVED_SCORE:
                print("solved: mean score is 200 or more", flush=True)
                return False  # stop the training
        return True


def main() -> None:
    total_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000
    FOLDER.mkdir(parents=True, exist_ok=True)
    random_score = record_gif(None, FOLDER / "before_training.gif")
    games = make_vec_env(GAME, n_envs=COPIES, seed=0, vec_env_cls=SubprocVecEnv)
    # Settings from the public tuned set for this game (RL Baselines3 Zoo).
    model = PPO("MlpPolicy", games, n_steps=1024, batch_size=64, n_epochs=4, gamma=0.999, gae_lambda=0.98,
                ent_coef=0.01, device="cpu", seed=0, verbose=0)
    before, _ = evaluate_policy(model, gym.make(GAME), n_eval_episodes=TEST_LANDINGS)
    print(f"before training: mean score {before:.1f} (one random landing scored {random_score:.1f})", flush=True)
    started = time.monotonic()
    log = ProgressLog(test_every=100_000, started=started)
    model.learn(total_timesteps=total_steps, callback=log)
    minutes = (time.monotonic() - started) / 60
    games.close()
    model.save(FOLDER / "lunar_lander_player")
    after, spread = evaluate_policy(model, gym.make(GAME), n_eval_episodes=50)
    landing = record_gif(model, FOLDER / "after_training.gif")
    with (FOLDER / "progress.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["steps", "minutes", "mean_score", "spread"])
        writer.writerow([0, 0, round(before, 1), ""])
        writer.writerows(log.rows)
    print(f"done: {model.num_timesteps} steps in {minutes:.1f} minutes "
          f"({model.num_timesteps / max(minutes * 60, 1e-6):.0f} steps each second)", flush=True)
    print(f"after training: mean score {after:.1f} (spread {spread:.1f}) in 50 test landings; "
          f"the recorded landing scored {landing:.1f}", flush=True)


if __name__ == "__main__":
    main()
