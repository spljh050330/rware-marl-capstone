
import gymnasium as gym
import numpy as np
import torch
import rware

from rware.warehouse import RewardType


def main():
    print("========== PPO SETUP CHECK ==========")

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    env = gym.make(
        "rware-tiny-2ag-v2",
        reward_type=RewardType.GLOBAL,
        normalised_coordinates=True,
        render_mode=None,
    )

    try:
        obs, info = env.reset(seed=42)

        n_agents = env.unwrapped.n_agents
        obs_array = np.asarray(obs, dtype=np.float32)

        print("\n========== ENVIRONMENT ==========")
        print("Agents:", n_agents)
        print("Observation shape:", obs_array.shape)
        print("Observation dtype:", obs_array.dtype)

        print("\n========== ACTION SPACE ==========")
        print("Action space:", env.action_space)

        for i in range(n_agents):
            print(
                f"Agent {i}:",
                env.action_space[i],
                "Observation:",
                obs_array[i].shape,
            )

        print("\n========== STEP TEST ==========")

        for step in range(5):
            actions = [0 for _ in range(n_agents)]

            next_obs, rewards, terminated, truncated, info = env.step(
                actions
            )

            print(
                f"Step {step + 1}: "
                f"actions={actions}, "
                f"rewards={rewards}, "
                f"terminated={terminated}, "
                f"truncated={truncated}"
            )

            obs = next_obs

        print("\nPPO setup check completed successfully.")

    finally:
        env.close()


if __name__ == "__main__":
    main()
