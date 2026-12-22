
import csv
import os

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

import rware
from rware.warehouse import RewardType
from ppo_model import ActorCritic


# ============================================================
# Configuration
# ============================================================

SEED = 42
ENV_ID = "rware-tiny-2ag-v2"
MODEL_PATH = "models/ppo_rware_tiny_shaped.pt"

NUM_EPISODES = 100
DEVICE = torch.device("cpu")

OUTPUT_DIR = "logs"
RESULT_PATH = os.path.join(
    OUTPUT_DIR,
    "evaluation_comparison.csv",
)

ACTION_NAMES = [
    "NOOP",
    "FORWARD",
    "LEFT",
    "RIGHT",
    "TOGGLE_LOAD",
]

POLICIES = [
    "PPO-Greedy",
    "PPO-Sampled",
    "Random",
]


# ============================================================
# Environment and model
# ============================================================

def make_env():
    return gym.make(
        ENV_ID,
        reward_type=RewardType.GLOBAL,
        normalised_coordinates=True,
        render_mode=None,
    )


def load_model():
    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
        )

    model = ActorCritic(
        obs_dim=int(checkpoint["obs_dim"]),
        action_dim=int(checkpoint["action_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return (
        model,
        int(checkpoint["obs_dim"]),
        int(checkpoint["action_dim"]),
        int(checkpoint["n_agents"]),
    )


# ============================================================
# Action selection
# ============================================================

def get_policy_logits(model, observations):
    obs_tensor = torch.as_tensor(
        observations,
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        features = model.feature_network(obs_tensor)
        logits = model.actor_head(features)

    return logits


def select_actions(model, observations, policy_name):
    if policy_name == "Random":
        raise ValueError("Random policy uses environment action spaces.")

    logits = get_policy_logits(model, observations)
    distribution = Categorical(logits=logits)

    if policy_name == "PPO-Greedy":
        actions = torch.argmax(logits, dim=-1)

    elif policy_name == "PPO-Sampled":
        actions = distribution.sample()

    else:
        raise ValueError(f"Unknown policy: {policy_name}")

    probabilities = torch.softmax(
        logits,
        dim=-1,
    ).cpu().numpy()

    return actions.cpu().numpy().astype(int), probabilities


# ============================================================
# One episode
# ============================================================

def run_episode(env, model, policy_name, episode_index,
                n_agents, action_dim):

    episode_seed = SEED + episode_index

    # Keep environment initial conditions reproducible.
    observations, info = env.reset(seed=episode_seed)

    # Make action-space sampling reproducible for Random.
    for agent_id in range(n_agents):
        env.action_space[agent_id].seed(
            episode_seed * 100 + agent_id
        )

    # Make sampled PPO actions reproducible.
    torch.manual_seed(episode_seed * 1000)

    observations = np.asarray(
        observations,
        dtype=np.float32,
    )

    action_counts = np.zeros(
        action_dim,
        dtype=np.int64,
    )

    probability_sum = np.zeros(
        action_dim,
        dtype=np.float64,
    )

    total_reward = 0.0
    steps = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):

        if policy_name == "Random":
            actions = np.asarray(
                [
                    env.action_space[i].sample()
                    for i in range(n_agents)
                ],
                dtype=int,
            )

        else:
            actions, probabilities = select_actions(
                model,
                observations,
                policy_name,
            )

            probability_sum += probabilities.sum(axis=0)

        for action in actions:
            action_counts[int(action)] += 1

        next_obs, rewards, terminated, truncated, info = (
            env.step(actions.tolist())
        )

        rewards = np.asarray(
            rewards,
            dtype=np.float32,
        )

        total_reward += float(np.mean(rewards))
        steps += 1

        observations = np.asarray(
            next_obs,
            dtype=np.float32,
        )

    result = {
        "policy": policy_name,
        "episode": episode_index + 1,
        "seed": episode_seed,
        "steps": steps,
        "total_reward": total_reward,
        "estimated_deliveries": total_reward,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }

    for action_id, action_name in enumerate(ACTION_NAMES):
        result[f"{action_name}_count"] = int(
            action_counts[action_id]
        )

        result[f"{action_name}_ratio"] = (
                float(action_counts[action_id])
                / max(1, steps * n_agents)
        )

        if policy_name != "Random":
            result[f"{action_name}_mean_probability"] = (
                    float(probability_sum[action_id])
                    / max(1, steps * n_agents)
            )

    return result


# ============================================================
# Evaluation
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model, obs_dim, action_dim, n_agents = load_model()

    env = make_env()

    try:
        actual_obs_dim = env.observation_space[0].shape[0]
        actual_n_agents = env.unwrapped.n_agents

        if actual_obs_dim != obs_dim:
            raise ValueError(
                f"Observation dimension mismatch: "
                f"{actual_obs_dim} != {obs_dim}"
            )

        if actual_n_agents != n_agents:
            raise ValueError(
                f"Agent count mismatch: "
                f"{actual_n_agents} != {n_agents}"
            )

        print("========== MODEL LOADED ==========")
        print(f"Observation dimension: {obs_dim}")
        print(f"Action dimension: {action_dim}")
        print(f"Number of agents: {n_agents}")
        print("==================================")

        all_results = []

        for policy_name in POLICIES:
            print()
            print(f"========== {policy_name} ==========")

            for episode_index in range(NUM_EPISODES):
                result = run_episode(
                    env=env,
                    model=model,
                    policy_name=policy_name,
                    episode_index=episode_index,
                    n_agents=n_agents,
                    action_dim=action_dim,
                )

                all_results.append(result)

                print(
                    f"[{policy_name}] "
                    f"Episode {episode_index + 1:02d}/"
                    f"{NUM_EPISODES} | "
                    f"Steps: {result['steps']} | "
                    f"Reward: {result['total_reward']:.2f}"
                )

        # Save all episode results.
        fieldnames = list(all_results[0].keys())

        with open(
                RESULT_PATH,
                "w",
                newline="",
                encoding="utf-8-sig",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )
            writer.writeheader()
            writer.writerows(all_results)

        # Summary
        print()
        print("========== SUMMARY ==========")

        for policy_name in POLICIES:
            rows = [
                row for row in all_results
                if row["policy"] == policy_name
            ]

            rewards = np.asarray(
                [row["total_reward"] for row in rows],
                dtype=np.float64,
            )

            print(f"\nPolicy: {policy_name}")
            print(f"Average reward: {rewards.mean():.4f}")
            print(f"Reward std: {rewards.std():.4f}")
            print(f"Successful episodes: {(rewards > 0).sum()}/{len(rows)}")
            print(
                f"Average steps: "
                f"{np.mean([row['steps'] for row in rows]):.2f}"
            )

            total_actions = sum(
                sum(row[f"{name}_count"] for name in ACTION_NAMES)
                for row in rows
            )

            print("Action distribution:")

            for action_name in ACTION_NAMES:
                count = sum(
                    row[f"{action_name}_count"]
                    for row in rows
                )

                ratio = count / max(1, total_actions) * 100

                print(
                    f"  {action_name:12s}: "
                    f"{count:6d} ({ratio:6.2f}%)"
                )

            if policy_name != "Random":
                print("Mean policy probabilities:")

                for action_name in ACTION_NAMES:
                    key = f"{action_name}_mean_probability"

                    values = [
                        row[key]
                        for row in rows
                    ]

                    print(
                        f"  {action_name:12s}: "
                        f"{np.mean(values):.4f}"
                    )

        print()
        print(f"Results saved: {RESULT_PATH}")

    finally:
        env.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
