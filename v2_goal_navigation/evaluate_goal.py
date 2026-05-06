import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from goal_nav_env import GoalNavEnv
from goal_expert_policy_advance import goal_expert_policy
from train_goal_bc import BCPolicy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

OBS_DIM = 8
ACTION_DIM = 4

ACTION_NAMES = {
    0: "forward",
    1: "turn_left",
    2: "turn_right",
    3: "backward",
}


def evaluate_policy(policy_fn, num_episodes=20, name="policy"):
    """
    Evaluate a policy in GoalNavEnv.

    Metrics:
        - success rate
        - mean final goal distance
        - mean collisions
        - mean steps
        - mean reward
        - mean inference time
        - action distribution
        - forward ratio
        - near-obstacle count
    """

    env = GoalNavEnv()

    total_successes = []
    final_goal_distances = []
    total_collisions = []
    total_steps = []
    total_rewards = []
    inference_times = []

    action_counts = {name: 0 for name in ACTION_NAMES.values()}
    near_obstacle_counts = []

    for ep in tqdm(range(num_episodes), desc=f"Evaluating {name}"):
        obs, info = env.reset(seed=10000 + ep)

        done = False
        ep_reward = 0.0
        ep_near_obstacle_count = 0

        while not done:
            # obs = [front, left, right, sin(theta), cos(theta), goal_dist,
            #        sin(goal_angle_error), cos(goal_angle_error)]
            front, left, right = obs[0], obs[1], obs[2]

            if front < 0.20 or left < 0.15 or right < 0.15:
                ep_near_obstacle_count += 1

            t0 = time.perf_counter()
            action = int(policy_fn(obs))
            inference_times.append(time.perf_counter() - t0)

            action_name = ACTION_NAMES.get(action, "unknown")
            if action_name in action_counts:
                action_counts[action_name] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        total_successes.append(float(info.get("success", False)))
        final_goal_distances.append(float(info.get("goal_distance", np.nan)))
        total_collisions.append(info["collision_count"])
        total_steps.append(info["step_count"])
        total_rewards.append(ep_reward)
        near_obstacle_counts.append(ep_near_obstacle_count)

    total_actions = sum(action_counts.values())
    action_distribution = (
        {a: c / total_actions for a, c in action_counts.items()}
        if total_actions > 0
        else {a: 0.0 for a in action_counts}
    )

    return {
        "name": name,
        "num_episodes": num_episodes,
        "success_rate": float(np.mean(total_successes)),
        "mean_final_goal_distance": float(np.mean(final_goal_distances)),
        "mean_collisions": float(np.mean(total_collisions)),
        "mean_steps": float(np.mean(total_steps)),
        "mean_reward": float(np.mean(total_rewards)),
        "mean_near_obstacle_count": float(np.mean(near_obstacle_counts)),
        "mean_inference_ms": float(np.mean(inference_times) * 1000),
        "action_counts": action_counts,
        "action_distribution": action_distribution,
        "forward_ratio": float(action_distribution["forward"]),
    }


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
        return None

    from stable_baselines3 import PPO

    model = PPO.load(str(model_path), device="cpu")

    def policy_fn(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    return policy_fn


def save_results_json(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "goal_eval_results.json"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved JSON results to: {save_path}")


def save_comparison_table(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "goal_comparison_table.md"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append(
        "| Policy | Success Rate | Final Goal Dist | Mean Collisions | Mean Reward | Mean Steps | Forward Ratio | Near-obstacle Count | Inference Latency |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in results:
        lines.append(
            f"| {r['name']} "
            f"| {r['success_rate']:.3f} "
            f"| {r['mean_final_goal_distance']:.3f} "
            f"| {r['mean_collisions']:.3f} "
            f"| {r['mean_reward']:.3f} "
            f"| {r['mean_steps']:.1f} "
            f"| {r['forward_ratio']:.3f} "
            f"| {r['mean_near_obstacle_count']:.1f} "
            f"| {r['mean_inference_ms']:.4f} ms |"
        )

    table = "\n".join(lines)
    with open(save_path, "w") as f:
        f.write(table)

    print(f"Saved comparison table to: {save_path}")
    print()
    print(table)


def print_action_distribution(results):
    print("\nAction distribution:")
    for r in results:
        dist = r["action_distribution"]
        print(f"\n{r['name']}:")
        for action_name in ACTION_NAMES.values():
            print(f"  {action_name:<10}: {dist[action_name]:.3f}")


def main():
    num_episodes = 20
    results = []

    results.append(evaluate_policy(goal_expert_policy, num_episodes, "rule_expert"))

    bc_policy = load_bc_policy()
    results.append(evaluate_policy(bc_policy, num_episodes, "behavior_cloning"))

    ppo_policy = load_ppo_policy()
    if ppo_policy is not None:
        results.append(evaluate_policy(ppo_policy, num_episodes, "ppo"))
    else:
        print("\nPPO model not found. Skipping PPO evaluation.")
        print(f"Expected path: {MODELS_DIR / 'goal_ppo_policy.zip'}")

    print("\nEvaluation results:")
    for r in results:
        print(json.dumps(r, indent=2))

    print_action_distribution(results)
    save_results_json(results)
    save_comparison_table(results)


if __name__ == "__main__":
    main()
