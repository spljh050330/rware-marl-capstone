"""Diagnose why the single-agent expert cannot unload after its first delivery.

Run from the repository root:
    python -m rware_marl.evaluation.diagnose_expert_unload --episodes 3 --seed 42

This script does not change policy behavior. It prints the exact RWARE state
needed to distinguish an invalid unload candidate from a failed loaded BFS path.
"""

from __future__ import annotations

import argparse
import json

import gymnasium as gym
import rware
from rware.warehouse import Action, RewardType

from rware_marl.baselines.expert_policy import SingleAgentExpertPolicy
from rware_marl.baselines.path_planner import bfs_path


ENV_ID = "rware-tiny-1ag-v2"


def inspect_episode(seed: int, max_steps: int) -> dict:
    env = gym.make(
        ENV_ID,
        request_queue_size=1,
        reward_type=RewardType.GLOBAL,
        max_steps=max_steps,
    )
    policy = SingleAgentExpertPolicy()
    policy.reset()
    delivery_step = None
    snapshot = None

    try:
        env.reset(seed=seed)
        base = env.unwrapped

        for step in range(1, max_steps + 1):
            action = policy.act(env)
            _, rewards, terminated, truncated, _ = env.step([action])

            if sum(float(r) for r in rewards) > 0:
                delivery_step = step
                agent = base.agents[0]
                carried = agent.carrying_shelf
                origin = policy.pickup_origin
                height, width = base.grid_size

                origin_in_bounds = (
                    origin is not None
                    and 0 <= origin[0] < width
                    and 0 <= origin[1] < height
                )
                origin_shelf_id = (
                    int(base.grid[1, origin[1], origin[0]])
                    if origin_in_bounds
                    else None
                )
                origin_is_highway = (
                    bool(base._is_highway(*origin))
                    if origin_in_bounds
                    else None
                )
                origin_path = None
                if carried is not None and origin_in_bounds:
                    origin_path = bfs_path(
                        base,
                        (int(agent.x), int(agent.y)),
                        origin,
                        carrying=True,
                        excluded_shelf_id=int(carried.id),
                    )

                empty_non_highway = []
                for y in range(height):
                    for x in range(width):
                        if (
                            not bool(base._is_highway(x, y))
                            and int(base.grid[1, y, x]) == 0
                        ):
                            empty_non_highway.append((x, y))

                # Calling act() only selects the next action; it does not step
                # or mutate the simulator. This reveals the policy's phase.
                next_action = policy.act(env)

                snapshot = {
                    "seed": seed,
                    "delivery_step": delivery_step,
                    "agent_position_xy": [int(agent.x), int(agent.y)],
                    "agent_direction": agent.dir.name,
                    "carrying_shelf_id": int(carried.id) if carried else None,
                    "carried_shelf_position_xy": (
                        [int(carried.x), int(carried.y)] if carried else None
                    ),
                    "pickup_origin_xy": list(origin) if origin else None,
                    "pickup_origin_in_bounds": origin_in_bounds,
                    "pickup_origin_is_highway": origin_is_highway,
                    "pickup_origin_grid_shelf_id": origin_shelf_id,
                    "pickup_origin_is_empty": (
                        origin_shelf_id == 0 if origin_shelf_id is not None else False
                    ),
                    "loaded_bfs_to_pickup_origin_found": origin_path is not None,
                    "loaded_bfs_to_pickup_origin_length": (
                        len(origin_path) - 1 if origin_path else None
                    ),
                    "empty_non_highway_cell_count": len(empty_non_highway),
                    "empty_non_highway_cells": empty_non_highway,
                    "request_queue_contains_carried_shelf": (
                        carried in base.request_queue if carried else False
                    ),
                    "policy_phase_after_delivery": policy.last_phase,
                    "policy_next_action": next_action.name,
                    "grid_size_height_width": list(base.grid_size),
                }
                break

            if terminated or truncated:
                break

        return snapshot or {
            "seed": seed,
            "delivery_step": None,
            "message": "No delivery occurred within max_steps.",
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=500)
    args = parser.parse_args()

    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive")

    for index in range(args.episodes):
        result = inspect_episode(args.seed + index, args.max_steps)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
