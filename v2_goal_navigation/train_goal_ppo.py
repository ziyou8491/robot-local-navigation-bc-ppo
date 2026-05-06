import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from goal_nav_env import GoalNavEnv


def train_ppo(save_path="../models/goal_ppo_policy", total_timesteps=300_000):
    env = GoalNavEnv()

    # Check if env follows gymnasium interface
    check_env(env, warn=True)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        ent_coef=0.01,
        device="cuda",
    )

    model.learn(total_timesteps=total_timesteps)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print("Saved PPO model to:", save_path)


if __name__ == "__main__":
    train_ppo()