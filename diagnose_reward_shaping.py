"""Deterministic diagnostics for the RWARE potential-based reward wrapper.

Run from the project root:
    python diagnose_reward_shaping.py

The script performs controlled state-transition checks (NOOP/turn, requested
shelf pickup, delivery, and unload) and a short random rollout. Controlled
teleports are used only to isolate event semantics; they are not training data.
"""

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

import rware
from rware.warehouse import RewardType
from rware_reward_shaping import PotentialRewardShapingWrapper


ENV_ID = "rware-tiny-2ag-v2"
SEED = 20261222
SENSOR_RANGE = 1
GAMMA = 0.99
ALPHA = 1.0
CARRY_BONUS = 0.25
RANDOM_STEPS = 250
OUTPUT_DIR = Path("logs")
TRACE_PATH = OUTPUT_DIR / "reward_shaping_diagnostic_trace.csv"
SUMMARY_PATH = OUTPUT_DIR / "reward_shaping_diagnostic_summary.csv"
ACTION_NAMES = ["NOOP", "FORWARD", "LEFT", "RIGHT", "TOGGLE_LOAD"]


def make_env():
    base = gym.make(
        ENV_ID,
        sensor_range=SENSOR_RANGE,
        reward_type=RewardType.GLOBAL,
        normalised_coordinates=True,
        render_mode=None,
    )
    return PotentialRewardShapingWrapper(
        base,
        gamma=GAMMA,
        alpha=ALPHA,
        carry_bonus=CARRY_BONUS,
    )


def agent_state(agent):
    shelf = agent.carrying_shelf
    return {
        "x": int(agent.x),
        "y": int(agent.y),
        "direction": int(agent.dir.value),
        "carrying": shelf is not None,
        "carried_shelf_id": int(shelf.id) if shelf is not None else -1,
    }


def record_step(env, actions, phase, trace_rows):
    base = env.unwrapped
    before_agents = [agent_state(agent) for agent in base.agents]
    requested_before = {id(shelf) for shelf in base.request_queue}
    potential_before = float(env._potential)

    _, rewards, terminated, truncated, info = env.step(actions)
    components = info["reward_shaping"]
    potential_after = float(components["potential_after"])
    shaping_reward = float(components["shaping_reward"])
    base_reward = float(components["base_team_reward"])

    for i, (agent, action) in enumerate(zip(base.agents, actions)):
        before = before_agents[i]
        after = agent_state(agent)
        action = int(action)
        moved = (before["x"], before["y"]) != (after["x"], after["y"])
        rotated = before["direction"] != after["direction"]
        carrying_changed = before["carrying"] != after["carrying"]
        requested_pickup = False
        if carrying_changed and after["carrying"]:
            requested_pickup = id(agent.carrying_shelf) in requested_before

        trace_rows.append({
            "phase": phase,
            "agent_id": i,
            "action": ACTION_NAMES[action],
            "x_before": before["x"],
            "y_before": before["y"],
            "x_after": after["x"],
            "y_after": after["y"],
            "direction_before": before["direction"],
            "direction_after": after["direction"],
            "carrying_before": int(before["carrying"]),
            "carrying_after": int(after["carrying"]),
            "position_changed": int(moved),
            "forward_succeeded": int(action == 1 and moved),
            "forward_blocked": int(action == 1 and not moved),
            "rotation_succeeded": int(action in (2, 3) and rotated),
            "toggle_succeeded": int(action == 4 and carrying_changed),
            "requested_shelf_pickup": int(requested_pickup),
            "potential_before": potential_before,
            "potential_after": potential_after,
            "potential_delta": potential_after - potential_before,
            "shaping_reward_team": shaping_reward,
            "base_reward_team": base_reward,
            "terminated": int(bool(terminated)),
            "truncated": int(bool(truncated)),
        })

    return components, bool(terminated or truncated)


def inject_agent_and_carried_shelf(base, agent, x, y):
    agent.x, agent.y = int(x), int(y)
    if agent.carrying_shelf is not None:
        agent.carrying_shelf.x = int(x)
        agent.carrying_shelf.y = int(y)
    base._recalc_grid()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    env = make_env()
    trace_rows = []
    summary_rows = []

    try:
        obs, _ = env.reset(seed=SEED)
        base = env.unwrapped
        initial_phi = float(env._potential)

        # 1) Stationary-state formula check. Orientation is not part of Phi.
        stationary_errors = []
        for action, label in [
            ([0] * base.n_agents, "noop"),
            ([2] * base.n_agents, "turn_left"),
            ([3] * base.n_agents, "turn_right"),
        ]:
            phi_before = float(env._potential)
            components, done = record_step(env, action, f"stationary_{label}", trace_rows)
            expected = ALPHA * (GAMMA * phi_before - phi_before)
            error = abs(float(components["shaping_reward"]) - expected)
            stationary_errors.append(error)
            if done:
                raise RuntimeError("Environment ended during stationary formula test.")

        summary_rows.append({
            "test": "stationary_formula",
            "potential_before": initial_phi,
            "potential_after": float(env._potential),
            "shaping_reward": trace_rows[-1]["shaping_reward_team"],
            "base_reward": trace_rows[-1]["base_reward_team"],
            "absolute_formula_error": max(stationary_errors),
            "passed": int(max(stationary_errors) < 1e-7),
            "note": "NOOP/turn leave positions and task state unchanged; Phi should remain unchanged.",
        })

        # 2) Requested-shelf pickup check using controlled state placement.
        obs, _ = env.reset(seed=SEED + 1)
        base = env.unwrapped
        agent = base.agents[0]
        other_positions = {(a.x, a.y) for a in base.agents[1:]}
        requested_shelf = next(
            shelf for shelf in base.request_queue
            if (shelf.x, shelf.y) not in other_positions
        )
        requested_shelf_original_position = (int(requested_shelf.x), int(requested_shelf.y))
        agent.x, agent.y = requested_shelf.x, requested_shelf.y
        base._recalc_grid()
        env._potential = env._compute_potential()
        pickup_before = float(env._potential)
        pickup_components, done = record_step(
            env, [4] + [0] * (base.n_agents - 1), "controlled_requested_pickup", trace_rows
        )
        pickup_after = float(env._potential)
        pickup_succeeded = agent.carrying_shelf is requested_shelf
        summary_rows.append({
            "test": "requested_shelf_pickup",
            "potential_before": pickup_before,
            "potential_after": pickup_after,
            "shaping_reward": pickup_components["shaping_reward"],
            "base_reward": pickup_components["base_team_reward"],
            "absolute_formula_error": "",
            "passed": int(pickup_succeeded),
            "note": (
                "Agent was placed on a requested shelf cell before TOGGLE_LOAD; "
                f"pickup_succeeded={pickup_succeeded}, "
                f"potential_delta={pickup_after - pickup_before:.6f}."
            ),
        })
        if not pickup_succeeded or done:
            raise RuntimeError("Controlled requested-shelf pickup test failed.")

        # 3) Delivery check. Relocate the loaded agent and its shelf to an
        # unoccupied goal, then one NOOP lets RWARE process goal delivery.
        free_goals = [
            goal for goal in base.goals
            if tuple(goal) not in {
                (a.x, a.y) for a in base.agents if a is not agent
            }
        ]
        if not free_goals:
            raise RuntimeError("No unoccupied goal available for delivery diagnostic.")
        goal_x, goal_y = free_goals[0]
        inject_agent_and_carried_shelf(base, agent, goal_x, goal_y)
        env._potential = env._compute_potential()
        delivery_before = float(env._potential)
        delivery_components, done = record_step(
            env, [0] * base.n_agents, "controlled_delivery", trace_rows
        )
        delivery_after = float(env._potential)
        delivery_observed = float(delivery_components["base_team_reward"]) > 0.0
        summary_rows.append({
            "test": "delivery",
            "potential_before": delivery_before,
            "potential_after": delivery_after,
            "shaping_reward": delivery_components["shaping_reward"],
            "base_reward": delivery_components["base_team_reward"],
            "absolute_formula_error": "",
            "passed": int(delivery_observed),
            "note": "Loaded agent and shelf were placed on a goal; base GLOBAL reward confirms delivery.",
        })
        if not delivery_observed or done:
            raise RuntimeError("Controlled delivery test failed.")

        # RWARE may immediately select the just-delivered shelf as the next
        # request. For the isolated unload test, replace that request if it
        # happens, preserving queue length while ensuring this carrier is in
        # the post-delivery (non-requested) state being tested.
        if requested_shelf in base.request_queue:
            request_index = base.request_queue.index(requested_shelf)
            replacement = next(
                shelf for shelf in base.shelfs
                if shelf not in base.request_queue and shelf is not requested_shelf
            )
            base.request_queue[request_index] = replacement

        # 4) Post-delivery unload check. Move the delivered shelf carrier to a
        # non-highway cell and issue TOGGLE_LOAD.
        # The shelf's original cell is now empty because that shelf is being
        # carried; dropping there avoids overlapping another stationary shelf.
        drop_x, drop_y = requested_shelf_original_position
        if base._is_highway(drop_x, drop_y):
            raise RuntimeError("Original requested-shelf cell unexpectedly lies on a highway.")
        if (drop_x, drop_y) in {
            (a.x, a.y) for a in base.agents if a is not agent
        }:
            raise RuntimeError("Original shelf cell is occupied by another agent.")
        inject_agent_and_carried_shelf(base, agent, drop_x, drop_y)
        env._potential = env._compute_potential()
        unload_before = float(env._potential)
        unload_components, done = record_step(
            env, [4] + [0] * (base.n_agents - 1), "controlled_post_delivery_unload", trace_rows
        )
        unload_after = float(env._potential)
        unload_succeeded = agent.carrying_shelf is None
        summary_rows.append({
            "test": "post_delivery_unload",
            "potential_before": unload_before,
            "potential_after": unload_after,
            "shaping_reward": unload_components["shaping_reward"],
            "base_reward": unload_components["base_team_reward"],
            "absolute_formula_error": "",
            "passed": int(unload_succeeded),
            "note": "Delivered shelf carrier was placed on a non-highway cell before TOGGLE_LOAD.",
        })
        if not unload_succeeded:
            raise RuntimeError("Controlled post-delivery unload test failed.")

        # 5) Short random rollout to collect ordinary movement/action evidence.
        obs, _ = env.reset(seed=SEED + 2)
        rng = np.random.default_rng(SEED + 2)
        random_potential_deltas = []
        for _ in range(RANDOM_STEPS):
            actions = rng.integers(0, len(ACTION_NAMES), size=base.n_agents).tolist()
            components, done = record_step(env, actions, "random_rollout", trace_rows)
            random_potential_deltas.append(
                float(components["potential_after"])
                - float(components["potential_before"])
            )
            if done:
                obs, _ = env.reset()

        summary_rows.append({
            "test": "random_rollout",
            "potential_before": "",
            "potential_after": float(env._potential),
            "shaping_reward": "",
            "base_reward": "",
            "absolute_formula_error": "",
            "passed": 1,
            "note": (
                f"{RANDOM_STEPS} random steps; mean potential delta="
                f"{np.mean(random_potential_deltas):.6f}; "
                f"positive delta ratio={np.mean(np.asarray(random_potential_deltas) > 0):.4f}."
            ),
        })

    finally:
        env.close()

    with TRACE_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trace_rows)

    with SUMMARY_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("========== REWARD-SHAPING DIAGNOSTIC ==========")
    for row in summary_rows:
        print(f"{row['test']}: passed={row['passed']} | {row['note']}")
    print("Trace:", TRACE_PATH)
    print("Summary:", SUMMARY_PATH)
    print("===============================================")


if __name__ == "__main__":
    main()
