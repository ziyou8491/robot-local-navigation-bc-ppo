from grid_cleaner_env import GridCleanerEnv

env = GridCleanerEnv(seed=0)
obs, info = env.reset()

print("initial obs:", obs)

for i in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(i, "action:", action, "obs:", obs, "reward:", reward, "info:", info)

    if terminated or truncated:
        break