from goal_nav_env import GoalNavEnv

env = GoalNavEnv(seed=0)
obs, info = env.reset()

print("obs shape:", obs.shape)
print("obs:", obs)

for i in range(10):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(i, action, reward, terminated, truncated, info)

    if terminated or truncated:
        break