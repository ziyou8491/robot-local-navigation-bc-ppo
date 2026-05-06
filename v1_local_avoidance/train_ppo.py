import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from grid_cleaner_env import GridCleanerEnv


def train_ppo(save_path="../models/ppo_policy", total_timesteps=100_000):
    env = GridCleanerEnv()

    # Check if env follows gymnasium interface
    check_env(env, warn=True)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        device="cuda",
    )

    model.learn(total_timesteps=total_timesteps)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print("Saved PPO model to:", save_path)


if __name__ == "__main__":
    train_ppo()