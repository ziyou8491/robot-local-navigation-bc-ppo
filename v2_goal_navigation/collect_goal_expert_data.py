import os
import numpy as np
from tqdm import tqdm

from goal_nav_env import GoalNavEnv
from goal_expert_policy import goal_expert_policy

def collect_data(num_episodes=500, save_path="../data/goal_expert_data.npz"):
    env = GoalNavEnv()

    states = []
    actions = []

    episode_stats = []

    for ep in tqdm(range(num_episodes)):
        obs, info = env.reset(seed=ep)
        done = False
        total_collisions = 0

        while not done:
            action = goal_expert_policy(obs)

            states.append(obs.copy())
            actions.append(action)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_collisions = info["collision_count"]

        episode_stats.append(total_collisions)

    states = np.array(states, dtype=np.float32)
    actions = np.array(actions, dtype=np.int64)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, states=states, actions=actions)

    print("Saved:", save_path)
    print("states:", states.shape)
    print("actions:", actions.shape)
    print("mean expert collisions:", np.mean(episode_stats))


if __name__ == "__main__":
    collect_data()