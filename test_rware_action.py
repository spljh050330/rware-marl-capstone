import time
import gymnasium as gym
import rware

env = gym.make("rware-large-8ag-v2", render_mode="human")
obs, info = env.reset(seed=42)

for step in range(200):
    actions = env.action_space.sample()
    obs, rewards, terminated, truncated, info = env.step(actions)
    env.render()
    time.sleep(0.05)

    if step % 25 == 0:
        print(
            f"step={step:03d} | actions={actions} | "
            f"rewards={[round(float(r), 4) for r in rewards]} | "
            f"terminated={terminated}, truncated={truncated}"
        )

    if terminated or truncated:
        obs, info = env.reset()

env.close()