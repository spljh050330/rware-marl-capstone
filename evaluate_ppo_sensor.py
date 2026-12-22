"""Evaluate a sensor-range PPO checkpoint on the unshaped RWARE reward.

Example:
    python evaluate_ppo_sensor.py --sensor-range 3 --seed 42 --episodes 100

The evaluation environment uses the same sensor range as training but does NOT
apply reward shaping. This keeps delivery reward directly comparable.
"""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

import rware
from rware.warehouse import RewardType
from ppo_model import ActorCritic


ENV_ID = "rware-tiny-2ag-v2"
DEVICE = torch.device("cpu")
ACTION_NAMES = ["NOOP", "FORWARD", "LEFT", "RIGHT", "TOGGLE_LOAD"]
POLICIES = ["PPO-Greedy", "PPO-Sampled", "Random"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor-range", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--model", type=str, default="")
    return parser.parse_args()


def load_model(model_path):
    try:
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=DEVICE)

    model = ActorCritic(
        obs_dim=int(checkpoint["obs_dim"]),
        action_dim=int(checkpoint["action_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def policy_actions(model, observations, policy_name, action_spaces):
    if policy_name == "Random":
        return np.asarray([space.sample() for space in action_spaces], dtype=np.int64), None, None

    obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        logits, _ = model(obs_tensor)
        distribution = Categorical(logits=logits)
        if policy_name == "PPO-Greedy":
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = distribution.sample()
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
        entropies = distribution.entropy().cpu().numpy()
    return actions.cpu().numpy().astype(np.int64), probabilities, entropies


def run_episode(env, model, policy_name, episode_seed, episode_index, n_agents, action_dim):
    observations, _ = env.reset(seed=episode_seed)
    observations = np.asarray(observations, dtype=np.float32)
    base = env.unwrapped

    for agent_id, action_space in enumerate(env.action_space):
        action_space.seed(episode_seed * 100 + agent_id)
    np.random.seed(episode_seed * 1009)
    torch.manual_seed(episode_seed * 1013)

    action_counts = np.zeros(action_dim, dtype=np.int64)
    probability_sum = np.zeros(action_dim, dtype=np.float64)
    entropy_sum = 0.0
    policy_decisions = 0

    forward_attempts = forward_successes = 0
    blocked_forwards = 0
    rotation_attempts = rotation_successes = 0
    toggle_attempts = pickup_attempts = pickup_successes = 0
    requested_pickups = 0
    unload_attempts = unload_successes = ineffective_toggles = 0
    position_changes = carrying_agent_steps = 0
    deliveries = 0.0
    team_cells = set()
    agent_cells = [set() for _ in range(n_agents)]
    steps = 0
    terminated = truncated = False

    for i, agent in enumerate(base.agents):
        team_cells.add((int(agent.x), int(agent.y)))
        agent_cells[i].add((int(agent.x), int(agent.y)))

    while not (terminated or truncated):
        before = [
            {
                "position": (int(agent.x), int(agent.y)),
                "direction": int(agent.dir.value),
                "carrying": agent.carrying_shelf is not None,
            }
            for agent in base.agents
        ]
        requested_ids_before = {id(shelf) for shelf in base.request_queue}

        actions, probabilities, entropies = policy_actions(
            model, observations, policy_name, env.action_space
        )
        for action in actions:
            action_counts[int(action)] += 1
        if probabilities is not None:
            probability_sum += probabilities.sum(axis=0)
            entropy_sum += float(np.sum(entropies))
            policy_decisions += n_agents

        next_obs, rewards, terminated, truncated, _ = env.step(actions.tolist())
        rewards = np.asarray(rewards, dtype=np.float32)
        deliveries += float(np.mean(rewards))

        for agent_id, (agent, action) in enumerate(zip(base.agents, actions)):
            old = before[agent_id]
            new_position = (int(agent.x), int(agent.y))
            moved = new_position != old["position"]
            carrying_now = agent.carrying_shelf is not None

            if moved:
                position_changes += 1
            team_cells.add(new_position)
            agent_cells[agent_id].add(new_position)

            if int(action) == 1:
                forward_attempts += 1
                if moved:
                    forward_successes += 1
                else:
                    blocked_forwards += 1

            if int(action) in (2, 3):
                rotation_attempts += 1
                if int(agent.dir.value) != old["direction"]:
                    rotation_successes += 1

            if int(action) == 4:
                toggle_attempts += 1
                if not old["carrying"]:
                    pickup_attempts += 1
                    if carrying_now:
                        pickup_successes += 1
                        if id(agent.carrying_shelf) in requested_ids_before:
                            requested_pickups += 1
                    else:
                        ineffective_toggles += 1
                else:
                    unload_attempts += 1
                    if not carrying_now:
                        unload_successes += 1
                    else:
                        ineffective_toggles += 1

            if carrying_now:
                carrying_agent_steps += 1

        steps += 1
        observations = np.asarray(next_obs, dtype=np.float32)

    total_agent_steps = max(1, steps * n_agents)
    total_actions = max(1, int(action_counts.sum()))
    grid_cells = int(base.grid_size[0] * base.grid_size[1])

    result = {
        "policy": policy_name,
        "episode": episode_index + 1,
        "seed": episode_seed,
        "sensor_range": int(base.sensor_range),
        "observation_dim": int(observations.shape[1]),
        "steps": steps,
        "total_reward": float(deliveries),
        "deliveries": float(deliveries),
        "terminated": int(bool(terminated)),
        "truncated": int(bool(truncated)),
        "forward_attempts": forward_attempts,
        "forward_successes": forward_successes,
        "blocked_forwards": blocked_forwards,
        "forward_success_rate": forward_successes / max(1, forward_attempts),
        "rotation_attempts": rotation_attempts,
        "rotation_successes": rotation_successes,
        "rotation_success_rate": rotation_successes / max(1, rotation_attempts),
        "toggle_attempts": toggle_attempts,
        "pickup_attempts": pickup_attempts,
        "pickup_successes": pickup_successes,
        "requested_shelf_pickups": requested_pickups,
        "pickup_success_rate": pickup_successes / max(1, pickup_attempts),
        "unload_attempts": unload_attempts,
        "unload_successes": unload_successes,
        "ineffective_toggle_count": ineffective_toggles,
        "carrying_agent_steps": carrying_agent_steps,
        "carrying_step_ratio": carrying_agent_steps / total_agent_steps,
        "position_changes": position_changes,
        "unique_team_cells_visited": len(team_cells),
        "team_map_coverage": len(team_cells) / max(1, grid_cells),
        "unique_agent_cells_visited_sum": sum(len(cells) for cells in agent_cells),
        "delivery_conversion_rate": deliveries / max(1, requested_pickups),
        "delivery_steps_per_delivery": steps / deliveries if deliveries > 0 else 0.0,
    }

    for action_id, action_name in enumerate(ACTION_NAMES):
        result[f"{action_name}_count"] = int(action_counts[action_id])
        result[f"{action_name}_ratio"] = float(action_counts[action_id] / total_actions)
        if policy_name != "Random":
            result[f"{action_name}_mean_probability"] = float(
                probability_sum[action_id] / max(1, policy_decisions)
            )

    result["mean_policy_entropy"] = (
        entropy_sum / max(1, policy_decisions) if policy_name != "Random" else ""
    )
    return result


def main():
    args = parse_args()
    if args.sensor_range < 1 or args.episodes < 1:
        raise ValueError("sensor-range and episodes must be >= 1")

    model_path = args.model or str(
        Path("models") / f"ppo_rware_tiny_sr{args.sensor_range}_seed{args.seed}_shaped.pt"
    )
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model, checkpoint = load_model(model_path)
    if int(checkpoint.get("sensor_range", args.sensor_range)) != args.sensor_range:
        raise ValueError("The requested sensor range does not match the checkpoint metadata.")

    env = gym.make(
        ENV_ID,
        sensor_range=args.sensor_range,
        reward_type=RewardType.GLOBAL,
        normalised_coordinates=True,
        render_mode=None,
    )

    try:
        obs, _ = env.reset(seed=args.seed)
        n_agents = env.unwrapped.n_agents
        action_dim = int(env.action_space[0].n)
        actual_obs_dim = int(np.asarray(obs).shape[-1])
        if actual_obs_dim != int(checkpoint["obs_dim"]):
            raise ValueError(
                f"Observation dimension mismatch: env={actual_obs_dim}, "
                f"model={checkpoint['obs_dim']}"
            )

        print("========== SENSOR-RANGE MODEL LOADED ==========")
        print(f"Sensor range: {args.sensor_range}")
        print(f"Observation dimension: {actual_obs_dim}")
        print(f"Agents: {n_agents}")
        print(f"Model: {model_path}")
        print("Evaluation reward: original GLOBAL reward (no shaping)")
        print("===============================================")

        results = []
        for policy_name in POLICIES:
            print(f"\n========== {policy_name} ==========")
            for episode_index in range(args.episodes):
                # Identical environment seeds across policies enable paired comparison.
                episode_seed = args.seed + episode_index
                result = run_episode(
                    env, model, policy_name, episode_seed, episode_index,
                    n_agents, action_dim,
                )
                results.append(result)
                print(
                    f"[{policy_name}] {episode_index + 1:03d}/{args.episodes} "
                    f"steps={result['steps']} reward={result['total_reward']:.2f} "
                    f"pickups={result['requested_shelf_pickups']} "
                    f"forward_success={result['forward_success_rate']:.2f} "
                    f"coverage={result['team_map_coverage']:.2f}"
                )

        output_dir = Path("logs")
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"evaluation_sr{args.sensor_range}_seed{args.seed}.csv"
        with output_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

        print("\n========== SUMMARY ==========")
        for policy_name in POLICIES:
            rows = [r for r in results if r["policy"] == policy_name]
            rewards = np.asarray([r["total_reward"] for r in rows], dtype=np.float64)
            print(
                f"{policy_name}: delivery_mean={rewards.mean():.4f} "
                f"success_episodes={(rewards > 0).sum()}/{len(rows)} "
                f"pickup_mean={np.mean([r['requested_shelf_pickups'] for r in rows]):.3f} "
                f"forward_success={np.mean([r['forward_success_rate'] for r in rows]):.3f} "
                f"coverage={np.mean([r['team_map_coverage'] for r in rows]):.3f} "
                f"NOOP={np.mean([r['NOOP_ratio'] for r in rows]):.3f}"
            )
        print("Results saved:", output_path)

    finally:
        env.close()


if __name__ == "__main__":
    main()
