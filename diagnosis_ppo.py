
import csv
import os

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

import rware
from rware.warehouse import RewardType
from ppo_model import ActorCritic


SEED = 42
ENV_ID = "rware-tiny-2ag-v2"
MODEL_PATH = "models/ppo_rware_tiny.pt"

DEVICE = torch.device("cpu")
TRACE_STEPS = 100

OUTPUT_DIR = "logs"
TRACE_PATH = os.path.join(OUTPUT_DIR, "ppo_diagnostic_trace.csv")
SUMMARY_PATH = os.path.join(OUTPUT_DIR, "ppo_diagnostic_summary.csv")

ACTION_NAMES = [
    "NOOP",
    "FORWARD",
    "LEFT",
    "RIGHT",
    "TOGGLE_LOAD",
]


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

    return model


def get_observation_state(obs):
    """
    RWARE flattened observation:
    self information occupies the first 8 values.
    """

    position = obs[:2].copy()
    carrying = float(obs[2])
    direction = int(np.argmax(obs[3:7]))

    return position, carrying, direction


def choose_actions(model, observations, policy, env, n_agents):
    if policy == "Random":
        actions = [
            env.action_space[i].sample()
            for i in range(n_agents)
        ]

        return np.asarray(actions, dtype=int), None

    obs_tensor = torch.as_tensor(
        observations,
        dtype=torch.float32,
        device=DEVICE,
    )

    with torch.no_grad():
        features = model.feature_network(obs_tensor)
        logits = model.actor_head(features)
        distribution = Categorical(logits=logits)

        if policy == "PPO-Sampled":
            actions = distribution.sample()
        elif policy == "PPO-Greedy":
            actions = torch.argmax(logits, dim=-1)
        else:
            raise ValueError(policy)

        probabilities = torch.softmax(
            logits,
            dim=-1,
        ).cpu().numpy()

    return actions.cpu().numpy().astype(int), probabilities


def run_diagnostic_episode(env, model, policy, episode_seed):
    observations, info = env.reset(seed=episode_seed)

    n_agents = env.unwrapped.n_agents
    action_dim = env.action_space[0].n

    for agent_id in range(n_agents):
        env.action_space[agent_id].seed(
            episode_seed * 100 + agent_id
        )

    torch.manual_seed(episode_seed * 1000)

    observations = np.asarray(
        observations,
        dtype=np.float32,
    )

    action_counts = np.zeros(action_dim, dtype=np.int64)

    trace_rows = []
    total_reward = 0.0
    steps = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):
        before_states = [
            get_observation_state(observations[i])
            for i in range(n_agents)
        ]

        actions, probabilities = choose_actions(
            model,
            observations,
            policy,
            env,
            n_agents,
        )

        next_obs, rewards, terminated, truncated, info = (
            env.step(actions.tolist())
        )

        next_obs = np.asarray(
            next_obs,
            dtype=np.float32,
        )

        rewards = np.asarray(
            rewards,
            dtype=np.float32,
        )

        total_reward += float(np.mean(rewards))

        for agent_id in range(n_agents):
            action = int(actions[agent_id])
            action_counts[action] += 1

            before_pos, before_carry, before_dir = (
                before_states[agent_id]
            )

            after_pos, after_carry, after_dir = (
                get_observation_state(next_obs[agent_id])
            )

            row = {
                "policy": policy,
                "step": steps + 1,
                "agent": agent_id,
                "action": ACTION_NAMES[action],
                "reward": float(rewards[agent_id]),
                "before_x": float(before_pos[0]),
                "before_y": float(before_pos[1]),
                "after_x": float(after_pos[0]),
                "after_y": float(after_pos[1]),
                "before_carrying": before_carry,
                "after_carrying": after_carry,
                "before_direction": before_dir,
                "after_direction": after_dir,
                "position_changed": bool(
                    not np.allclose(before_pos, after_pos)
                ),
                "direction_changed": bool(
                    before_dir != after_dir
                ),
                "carrying_changed": bool(
                    before_carry != after_carry
                ),
            }

            if probabilities is not None:
                for action_id, action_name in enumerate(ACTION_NAMES):
                    row[f"prob_{action_name}"] = float(
                        probabilities[agent_id, action_id]
                    )

            trace_rows.append(row)

        observations = next_obs
        steps += 1

    summary = {
        "policy": policy,
        "seed": episode_seed,
        "steps": steps,
        "total_reward": total_reward,
        "estimated_deliveries": total_reward,
    }

    for action_id, action_name in enumerate(ACTION_NAMES):
        summary[f"{action_name}_count"] = int(
            action_counts[action_id]
        )

    return trace_rows, summary


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = load_model()
    env = make_env()

    all_trace_rows = []
    all_summaries = []

    try:
        for policy in ["PPO-Sampled", "PPO-Greedy", "Random"]:
            print()
            print(f"========== {policy} DIAGNOSTIC ==========")

            trace_rows, summary = run_diagnostic_episode(
                env=env,
                model=model,
                policy=policy,
                episode_seed=SEED,
            )

            all_trace_rows.extend(
                row for row in trace_rows
                if row["step"] <= TRACE_STEPS
            )

            all_summaries.append(summary)

            print(f"Steps: {summary['steps']}")
            print(f"Reward: {summary['total_reward']:.2f}")

            print("Action counts:")
            for action_name in ACTION_NAMES:
                print(
                    f"  {action_name:12s}: "
                    f"{summary[f'{action_name}_count']}"
                )

            # Analyze only the first TRACE_STEPS.
            selected = [
                row for row in trace_rows
                if row["step"] <= TRACE_STEPS
            ]

            print("First 100 steps - state changes:")

            for agent_id in range(env.unwrapped.n_agents):
                agent_rows = [
                    row for row in selected
                    if row["agent"] == agent_id
                ]

                moved = sum(
                    row["position_changed"]
                    for row in agent_rows
                )

                turned = sum(
                    row["direction_changed"]
                    for row in agent_rows
                )

                load_changes = sum(
                    row["carrying_changed"]
                    for row in agent_rows
                )

                print(
                    f"  Agent {agent_id}: "
                    f"position changes={moved}, "
                    f"direction changes={turned}, "
                    f"carrying changes={load_changes}"
                )

    finally:
        env.close()

    if all_trace_rows:
        with open(
                TRACE_PATH,
                "w",
                newline="",
                encoding="utf-8-sig",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(all_trace_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(all_trace_rows)

    with open(
            SUMMARY_PATH,
            "w",
            newline="",
            encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_summaries[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    print()
    print(f"Trace saved: {TRACE_PATH}")
    print(f"Summary saved: {SUMMARY_PATH}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
