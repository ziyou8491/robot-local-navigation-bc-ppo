from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO

from goal_nav_env import GoalNavEnv
from goal_expert_policy_advance import goal_expert_policy
from train_goal_bc import BCPolicy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

OBS_DIM = 8
ACTION_DIM = 4


def load_bc_policy(model_path=None):
    if model_path is None:
        model_path = MODELS_DIR / "goal_bc_policy_advance.pt"

    if not Path(model_path).exists():
        raise FileNotFoundError(f"BC model not found: {model_path}")

    device = torch.device("cpu")
    model = BCPolicy(obs_dim=OBS_DIM, action_dim=ACTION_DIM).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    def policy_fn(obs):
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            logits = model(x)
            return int(torch.argmax(logits, dim=-1).item())

    return policy_fn


def load_ppo_policy(model_path=None):
    if model_path is None:
        model_path = MODELS_DIR / "goal_ppo_policy.zip"

    if not Path(model_path).exists():
        print(f"PPO model not found, skip PPO visualization: {model_path}")
        return None

    model = PPO.load(str(model_path), device="cpu")

    def policy_fn(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return policy_fn


def rollout_policy(policy_fn, seed=42):
    env = GoalNavEnv()
    obs, info = env.reset(seed=seed)

    done = False
    total_reward = 0.0

    while not done:
        action = int(policy_fn(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    return env, total_reward, info


def plot_trajectory(env, name, total_reward, info, save_path):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    traj = np.array(env.trajectory)
    obstacles = env.obstacles

    plt.figure(figsize=(6, 6))
    plt.xlim(0, env.world_size)
    plt.ylim(0, env.world_size)
    plt.gca().set_aspect("equal", adjustable="box")

    for obs_xy in obstacles:
        circle = plt.Circle(obs_xy, env.obstacle_radius, fill=False)
        plt.gca().add_patch(circle)

    goal = plt.Circle(env.goal_pos, env.goal_radius, fill=False, linestyle="--", label="goal")
    plt.gca().add_patch(goal)

    plt.plot(traj[:, 0], traj[:, 1], linewidth=2, label="trajectory")
    plt.scatter(traj[0, 0], traj[0, 1], marker="o", label="start")
    plt.scatter(traj[-1, 0], traj[-1, 1], marker="x", label="end")
    plt.scatter(env.goal_pos[0], env.goal_pos[1], marker="*", label="goal center")

    plt.title(
        f"{name}\n"
        f"reward={total_reward:.2f}, "
        f"success={info.get('success', False)}, "
        f"goal_dist={info.get('goal_distance', 0.0):.2f}, "
        f"collisions={info.get('collision_count', 0)}, "
        f"steps={info.get('step_count', len(traj))}"
    )
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def rollout_and_plot(policy_fn, name, seed=42, filename="trajectory.png"):
    env, total_reward, info = rollout_policy(policy_fn, seed=seed)
    save_path = RESULTS_DIR / filename
    plot_trajectory(env, name, total_reward, info, save_path)


def main():
    seed = 22

    rollout_and_plot(goal_expert_policy, "Rule Expert", seed, "goal_trajectory_expert_advance.png")

    bc_policy = load_bc_policy()
    rollout_and_plot(bc_policy, "Behavior Cloning", seed, "goal_trajectory_bc_advance.png")

    ppo_policy = load_ppo_policy()
    if ppo_policy is not None:
        rollout_and_plot(ppo_policy, "PPO", seed, "goal_trajectory_ppo.png")


if __name__ == "__main__":
    main()
