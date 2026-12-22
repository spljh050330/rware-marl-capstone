"""Evaluate the single-agent BFS expert against a random policy."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import rware
from rware.warehouse import Action, RewardType

from rware_marl.baselines.expert_policy import SingleAgentExpertPolicy


ENV_ID = "rware-tiny-1ag-v2"


def run_episode(policy_name: str, episode_seed: int, max_steps: int) -> dict:
    env = gym.make(
        ENV_ID,
        request_queue_size=1,
        reward_type=RewardType.GLOBAL,
        max_steps=max_steps,
    )
    try:
        env.reset(seed=episode_seed)
        expert = SingleAgentExpertPolicy()
        expert.reset()
        rng = np.random.default_rng(episode_seed + 100_003)

        total_reward = 0.0
        action_counts = {action.name: 0 for action in Action}
        phase_counts: dict[str, int] = {}
        position_changes = 0
        pickup_successes = 0
        unload_successes = 0
        steps = 0

        for steps in range(1, max_steps + 1):
            if policy_name == "expert":
                action = expert.act(env)
                phase_counts[expert.last_phase] = phase_counts.get(expert.last_phase, 0) + 1
            elif policy_name == "random":
                action = int(rng.integers(len(Action)))
            else:
                raise ValueError(f"Unknown policy: {policy_name}")

            action_counts[Action(action).name] += 1
            agent = env.unwrapped.agents[0]
            before_position = (int(agent.x), int(agent.y))
            carried_before = agent.carrying_shelf is not None
            _, rewards, terminated, truncated, _ = env.step([action])
            total_reward += float(rewards[0])
            position_changes += int((int(agent.x), int(agent.y)) != before_position)
            carried_after = agent.carrying_shelf is not None
            if not carried_before and carried_after:
                pickup_successes += 1
            elif carried_before and not carried_after:
                unload_successes += 1
            if terminated or truncated:
                break

        return {
            "policy": policy_name,
            "seed": episode_seed,
            "steps": steps,
            "deliveries": int(round(total_reward)),
            "reward": total_reward,
            "idle_ratio": action_counts["NOOP"] / max(steps, 1),
            "forward_ratio": action_counts["FORWARD"] / max(steps, 1),
            "left_ratio": action_counts["LEFT"] / max(steps, 1),
            "right_ratio": action_counts["RIGHT"] / max(steps, 1),
            "toggle_ratio": action_counts["TOGGLE_LOAD"] / max(steps, 1),
            "position_changes": position_changes,
            "pickup_successes": pickup_successes,
            "unload_successes": unload_successes,
            "no_reachable_request_steps": phase_counts.get("no_reachable_request", 0),
            "phase_counts": ";".join(f"{k}:{v}" for k, v in sorted(phase_counts.items())),
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/expert_baseline_tiny_1ag.csv"),
    )
    args = parser.parse_args()

    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive")

    rows = []
    for episode_index in range(args.episodes):
        episode_seed = args.seed + episode_index
        for policy_name in ("expert", "random"):
            rows.append(run_episode(policy_name, episode_seed, args.max_steps))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for policy_name in ("expert", "random"):
        selected = [row for row in rows if row["policy"] == policy_name]
        mean_deliveries = np.mean([row["deliveries"] for row in selected])
        success_rate = np.mean([row["deliveries"] > 0 for row in selected])
        mean_steps = np.mean([row["steps"] for row in selected])
        print(
            f"{policy_name:>6}: mean_deliveries={mean_deliveries:.3f}, "
            f"success_rate={success_rate:.1%}, mean_steps={mean_steps:.1f}"
        )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
