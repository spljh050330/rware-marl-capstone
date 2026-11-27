import gymnasium as gym
import rware

env = gym.make("rware-tiny-2ag-v2")

n_agents = env.unwrapped.n_agents
print("에이전트 수:", n_agents)
print("전체 행동 공간:", env.action_space)
print("전체 관찰 공간:", env.observation_space)

for idx in range(n_agents):
    print(
        f"로봇 {idx} | "
        f"action_space={env.action_space[idx]} | "
        f"obs_space={env.observation_space[idx].shape}"
    )

obs, info = env.reset(seed=42)
for idx, agent_obs in enumerate(obs):
    print(f"로봇 {idx} 초기 obs shape={agent_obs.shape}, dtype={agent_obs.dtype}")

env.close()