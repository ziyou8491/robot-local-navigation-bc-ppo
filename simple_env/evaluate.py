import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from grid_cleaner_env import GridCleanerEnv
from expert_policy import expert_policy
from train_bc import BCPolicy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

ACTION_NAMES = {
    0: "forward",
    1: "turn_left",
    2: "turn_right",
    3: "backward",
}


def evaluate_policy(policy_fn, num_episodes=20, name="policy"):
    """
    Evaluate a policy in the GridCleanerEnv.

    Metrics:
        - mean collisions
        - mean steps
        - mean reward
        - mean inference time
        - action distribution
        - forward ratio
        - near-obstacle count
    """

    env = GridCleanerEnv()

    total_collisions = []
    total_steps = []
    total_rewards = []
    inference_times = []

    action_counts = {
        "forward": 0,
        "turn_left": 0,
        "turn_right": 0,
        "backward": 0,
    }

    near_obstacle_counts = []

    for ep in tqdm(range(num_episodes), desc=f"Evaluating {name}"):
        obs, info = env.reset(seed=10000 + ep)

        done = False
        ep_reward = 0.0
        ep_near_obstacle_count = 0

        while not done:
            # obs = [front_dist, left_dist, right_dist, sin(theta), cos(theta)]
            front = obs[0]
            left = obs[1]
            right = obs[2]

            # Count risky states before taking the action
            if front < 0.20 or left < 0.15 or right < 0.15:
                ep_near_obstacle_count += 1

            t0 = time.time()
            action = policy_fn(obs)
            inference_times.append(time.time() - t0)

            action_name = ACTION_NAMES.get(int(action), "unknown")
            if action_name in action_counts:
                action_counts[action_name] += 1

            obs, reward, terminated, truncated, info = env.step(action)

            ep_reward += reward
            done = terminated or truncated

        total_collisions.append(info["collision_count"])
        total_steps.append(info["step_count"])
        total_rewards.append(ep_reward)
        near_obstacle_counts.append(ep_near_obstacle_count)

    total_actions = sum(action_counts.values())

    if total_actions > 0:
        action_distribution = {
            action: count / total_actions for action, count in action_counts.items()
        }
    else:
        action_distribution = {
            "forward": 0.0,
            "turn_left": 0.0,
            "turn_right": 0.0,
            "backward": 0.0,
        }

    result = {
        "name": name,
        "num_episodes": num_episodes,
        "mean_collisions": float(np.mean(total_collisions)),
        "mean_steps": float(np.mean(total_steps)),
        "mean_reward": float(np.mean(total_rewards)),
        "mean_near_obstacle_count": float(np.mean(near_obstacle_counts)),
        "mean_inference_ms": float(np.mean(inference_times) * 1000),
        "action_counts": action_counts,
        "action_distribution": action_distribution,
        "forward_ratio": float(action_distribution["forward"]),
    }

    return result


def load_bc_policy(model_path=None):
    """
    Load the trained Behavior Cloning policy.

    For this small MLP policy, CPU inference is often faster than GPU inference
    because every step only processes a single observation.
    """

    if model_path is None:
        model_path = MODELS_DIR / "bc_policy.pt"

    if not Path(model_path).exists():
        raise FileNotFoundError(f"BC model not found: {model_path}")

    # For single-step small MLP inference, CPU is usually more stable and fast enough.
    device = torch.device("cpu")

    model = BCPolicy(obs_dim=5, action_dim=4).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    def policy_fn(obs):
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            logits = model(x)
            action = torch.argmax(logits, dim=-1).item()
            return int(action)

    return policy_fn


def load_ppo_policy(model_path=None):
    """
    Load the PPO policy if it exists.
    """

    if model_path is None:
        model_path = MODELS_DIR / "ppo_policy.zip"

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
        save_path = RESULTS_DIR / "eval_results.json"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved JSON results to: {save_path}")


def save_comparison_table(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "comparison_table.md"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("| Policy | Mean Collisions | Mean Reward | Mean Steps | Forward Ratio | Near-obstacle Count | Inference Latency |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")

    for r in results:
        lines.append(
            f"| {r['name']} "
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
        print(f"  forward   : {dist['forward']:.3f}")
        print(f"  turn_left : {dist['turn_left']:.3f}")
        print(f"  turn_right: {dist['turn_right']:.3f}")
        print(f"  backward  : {dist['backward']:.3f}")


def main():
    num_episodes = 20

    results = []

    # 1. Rule expert
    results.append(
        evaluate_policy(
            expert_policy,
            num_episodes=num_episodes,
            name="rule_expert",
        )
    )

    # 2. Behavior Cloning
    bc_policy = load_bc_policy()
    results.append(
        evaluate_policy(
            bc_policy,
            num_episodes=num_episodes,
            name="behavior_cloning",
        )
    )

    # 3. PPO, optional
    ppo_policy = load_ppo_policy()
    if ppo_policy is not None:
        results.append(
            evaluate_policy(
                ppo_policy,
                num_episodes=num_episodes,
                name="ppo",
            )
        )
    else:
        print("\nPPO model not found. Skipping PPO evaluation.")
        print(f"Expected path: {MODELS_DIR / 'ppo_policy.zip'}")

    print("\nEvaluation results:")
    for r in results:
        print(json.dumps(r, indent=2))

    print_action_distribution(results)

    save_results_json(results)
    save_comparison_table(results)


if __name__ == "__main__":
    main()