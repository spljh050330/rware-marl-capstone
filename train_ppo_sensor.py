"""Train parameter-sharing PPO with a configurable RWARE sensor range.

The reward-shaping method and PPO hyperparameters are held constant so the
sensor range is the experimental variable.

Example:
    python train_ppo_sensor.py --sensor-range 3 --seed 42
"""

import argparse
import csv
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rware
from rware.warehouse import RewardType
from ppo_model import ActorCritic
from rware_reward_shaping import PotentialRewardShapingWrapper


ENV_ID = "rware-tiny-2ag-v2"
NUM_STEPS = 128
NUM_EPOCHS = 4
MINIBATCH_SIZE = 128
LEARNING_RATE = 2.5e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_COEF = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
HIDDEN_DIM = 128
SHAPING_ALPHA = 1.0
CARRY_BONUS = 0.25
DEVICE = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor-range", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    return parser.parse_args()


def main():
    args = parse_args()
    sensor_range = args.sensor_range
    seed = args.seed
    total_timesteps = args.total_timesteps

    if sensor_range < 1:
        raise ValueError("sensor-range must be >= 1")
    if total_timesteps < NUM_STEPS or total_timesteps % NUM_STEPS != 0:
        raise ValueError(f"total-timesteps must be a positive multiple of {NUM_STEPS}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    model_dir = Path("models")
    log_dir = Path("logs")
    model_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)
    model_path = model_dir / f"ppo_rware_tiny_sr{sensor_range}_seed{seed}_shaped.pt"
    log_path = log_dir / f"ppo_training_sr{sensor_range}_seed{seed}_shaped.csv"

    base_env = gym.make(
        ENV_ID,
        sensor_range=sensor_range,
        reward_type=RewardType.GLOBAL,
        normalised_coordinates=True,
        render_mode=None,
    )
    env = PotentialRewardShapingWrapper(
        base_env,
        gamma=GAMMA,
        alpha=SHAPING_ALPHA,
        carry_bonus=CARRY_BONUS,
    )

    log_file = None
    try:
        obs, _ = env.reset(seed=seed)
        n_agents = env.unwrapped.n_agents
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[0] != n_agents:
            raise ValueError(f"Unexpected observation shape: {obs.shape}")

        obs_dim = int(obs.shape[1])
        action_dim = int(env.action_space[0].n)
        expected_obs_dim = 8 + 7 * (2 * sensor_range + 1) ** 2
        if obs_dim != expected_obs_dim:
            raise ValueError(
                f"Observation dimension mismatch for range {sensor_range}: "
                f"got {obs_dim}, expected {expected_obs_dim}"
            )

        print("========== PPO SENSOR-RANGE TRAINING ==========")
        print(f"Environment: {ENV_ID}")
        print(f"Sensor range: {sensor_range}")
        print(f"Observation dimension: {obs_dim}")
        print(f"Agents: {n_agents}")
        print(f"Total environment steps: {total_timesteps}")
        print(f"Seed: {seed}")
        print(f"Model: {model_path}")
        print(f"Log: {log_path}")
        print("===============================================")

        agent = ActorCritic(obs_dim, action_dim, HIDDEN_DIM).to(DEVICE)
        optimizer = optim.Adam(agent.parameters(), lr=LEARNING_RATE, eps=1e-5)

        batch_size = NUM_STEPS * n_agents
        num_updates = total_timesteps // NUM_STEPS

        obs_buffer = torch.zeros((NUM_STEPS, n_agents, obs_dim), dtype=torch.float32, device=DEVICE)
        actions_buffer = torch.zeros((NUM_STEPS, n_agents), dtype=torch.long, device=DEVICE)
        logprobs_buffer = torch.zeros((NUM_STEPS, n_agents), dtype=torch.float32, device=DEVICE)
        rewards_buffer = torch.zeros((NUM_STEPS, n_agents), dtype=torch.float32, device=DEVICE)
        dones_buffer = torch.zeros(NUM_STEPS, dtype=torch.float32, device=DEVICE)
        values_buffer = torch.zeros((NUM_STEPS, n_agents), dtype=torch.float32, device=DEVICE)

        log_file = log_path.open("w", newline="", encoding="utf-8-sig")
        fieldnames = [
            "update", "environment_steps", "sensor_range", "observation_dim",
            "avg_episode_shaped_return", "avg_episode_base_return",
            "avg_episode_deliveries", "avg_episode_shaping_return",
            "mean_potential_before", "mean_potential_after", "mean_potential_delta",
            "positive_potential_delta_ratio", "negative_potential_delta_ratio",
            "mean_shaping_reward", "positive_shaping_ratio", "negative_shaping_ratio",
            "noop_ratio", "forward_ratio", "left_ratio", "right_ratio", "toggle_ratio",
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
        ]
        writer = csv.DictWriter(log_file, fieldnames=fieldnames)
        writer.writeheader()

        recent_episodes = deque(maxlen=10)
        episode_shaped = episode_base = episode_deliveries = episode_shaping = 0.0
        episode_length = 0
        global_step = 0
        action_counts_total = np.zeros(action_dim, dtype=np.int64)

        for update in range(1, num_updates + 1):
            potential_before_samples = []
            potential_after_samples = []
            potential_delta_samples = []
            shaping_samples = []
            rollout_action_counts = np.zeros(action_dim, dtype=np.int64)

            for step in range(NUM_STEPS):
                global_step += 1
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(obs_tensor)

                actions = action.cpu().numpy().tolist()
                next_obs, rewards, terminated, truncated, info = env.step(actions)
                done = bool(terminated or truncated)
                rewards = np.asarray(rewards, dtype=np.float32)
                next_obs = np.asarray(next_obs, dtype=np.float32)

                components = info["reward_shaping"]
                base_reward = float(components["base_team_reward"])
                shaping_reward = float(components["shaping_reward"])
                phi_before = float(components["potential_before"])
                phi_after = float(components["potential_after"])
                phi_delta = float(components["potential_delta"])

                potential_before_samples.append(phi_before)
                potential_after_samples.append(phi_after)
                potential_delta_samples.append(phi_delta)
                shaping_samples.append(shaping_reward)
                action_np = np.asarray(actions, dtype=np.int64)
                rollout_action_counts += np.bincount(action_np, minlength=action_dim)
                action_counts_total += np.bincount(action_np, minlength=action_dim)

                obs_buffer[step] = obs_tensor
                actions_buffer[step] = action
                logprobs_buffer[step] = logprob
                rewards_buffer[step] = torch.as_tensor(rewards, dtype=torch.float32, device=DEVICE)
                dones_buffer[step] = float(done)
                values_buffer[step] = value

                episode_shaped += float(np.mean(rewards))
                episode_base += base_reward
                episode_deliveries += base_reward
                episode_shaping += shaping_reward
                episode_length += 1

                if done:
                    recent_episodes.append({
                        "shaped": episode_shaped,
                        "base": episode_base,
                        "deliveries": episode_deliveries,
                        "shaping": episode_shaping,
                    })
                    print(
                        f"[Episode] step={global_step} length={episode_length} "
                        f"shaped={episode_shaped:.3f} base={episode_base:.3f} "
                        f"deliveries={episode_deliveries:.0f} shaping={episode_shaping:.3f}"
                    )
                    episode_shaped = episode_base = episode_deliveries = episode_shaping = 0.0
                    episode_length = 0
                    next_obs, _ = env.reset()
                    next_obs = np.asarray(next_obs, dtype=np.float32)

                obs = next_obs

            with torch.no_grad():
                next_obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
                _, next_value = agent(next_obs_tensor)
                advantages = torch.zeros_like(rewards_buffer)
                last_gae = torch.zeros(n_agents, dtype=torch.float32, device=DEVICE)

                for t in reversed(range(NUM_STEPS)):
                    next_nonterminal = 1.0 - dones_buffer[t]
                    next_values = next_value if t == NUM_STEPS - 1 else values_buffer[t + 1]
                    delta = rewards_buffer[t] + GAMMA * next_values * next_nonterminal - values_buffer[t]
                    last_gae = delta + GAMMA * GAE_LAMBDA * next_nonterminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + values_buffer

            b_obs = obs_buffer.reshape((-1, obs_dim))
            b_actions = actions_buffer.reshape(-1)
            b_logprobs = logprobs_buffer.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            batch_indices = np.arange(batch_size)

            policy_losses, value_losses, entropies, approx_kls, clip_fractions = [], [], [], [], []
            for _ in range(NUM_EPOCHS):
                np.random.shuffle(batch_indices)
                for start in range(0, batch_size, MINIBATCH_SIZE):
                    mb = batch_indices[start:start + MINIBATCH_SIZE]
                    _, new_logprob, entropy, new_value = agent.get_action_and_value(b_obs[mb], b_actions[mb])
                    logratio = new_logprob - b_logprobs[mb]
                    ratio = logratio.exp()
                    mb_adv = b_advantages[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - CLIP_COEF, 1.0 + CLIP_COEF)
                    policy_loss = torch.max(pg1, pg2).mean()
                    value_loss = 0.5 * (new_value - b_returns[mb]).pow(2).mean()
                    entropy_mean = entropy.mean()
                    loss = policy_loss - ENT_COEF * entropy_mean + VF_COEF * value_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
                    optimizer.step()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clip_fraction = ((ratio - 1.0).abs() > CLIP_COEF).float().mean()
                    policy_losses.append(float(policy_loss.item()))
                    value_losses.append(float(value_loss.item()))
                    entropies.append(float(entropy_mean.item()))
                    approx_kls.append(float(approx_kl.item()))
                    clip_fractions.append(float(clip_fraction.item()))

            if recent_episodes:
                avg_shaped = float(np.mean([e["shaped"] for e in recent_episodes]))
                avg_base = float(np.mean([e["base"] for e in recent_episodes]))
                avg_deliveries = float(np.mean([e["deliveries"] for e in recent_episodes]))
                avg_shaping = float(np.mean([e["shaping"] for e in recent_episodes]))
            else:
                avg_shaped = avg_base = avg_deliveries = avg_shaping = 0.0

            total_rollout_actions = max(1, int(rollout_action_counts.sum()))
            row = {
                "update": update,
                "environment_steps": global_step,
                "sensor_range": sensor_range,
                "observation_dim": obs_dim,
                "avg_episode_shaped_return": avg_shaped,
                "avg_episode_base_return": avg_base,
                "avg_episode_deliveries": avg_deliveries,
                "avg_episode_shaping_return": avg_shaping,
                "mean_potential_before": float(np.mean(potential_before_samples)),
                "mean_potential_after": float(np.mean(potential_after_samples)),
                "mean_potential_delta": float(np.mean(potential_delta_samples)),
                "positive_potential_delta_ratio": float(np.mean(np.asarray(potential_delta_samples) > 0)),
                "negative_potential_delta_ratio": float(np.mean(np.asarray(potential_delta_samples) < 0)),
                "mean_shaping_reward": float(np.mean(shaping_samples)),
                "positive_shaping_ratio": float(np.mean(np.asarray(shaping_samples) > 0)),
                "negative_shaping_ratio": float(np.mean(np.asarray(shaping_samples) < 0)),
                "noop_ratio": rollout_action_counts[0] / total_rollout_actions,
                "forward_ratio": rollout_action_counts[1] / total_rollout_actions,
                "left_ratio": rollout_action_counts[2] / total_rollout_actions,
                "right_ratio": rollout_action_counts[3] / total_rollout_actions,
                "toggle_ratio": rollout_action_counts[4] / total_rollout_actions,
                "policy_loss": float(np.mean(policy_losses)),
                "value_loss": float(np.mean(value_losses)),
                "entropy": float(np.mean(entropies)),
                "approx_kl": float(np.mean(approx_kls)),
                "clip_fraction": float(np.mean(clip_fractions)),
            }
            writer.writerow(row)
            log_file.flush()

            if update == 1 or update % 10 == 0:
                print(
                    f"[Update {update}/{num_updates}] steps={global_step} "
                    f"obs={obs_dim} shaped={avg_shaped:.3f} base={avg_base:.3f} "
                    f"deliveries={avg_deliveries:.2f} entropy={np.mean(entropies):.4f} "
                    f"NOOP={row['noop_ratio']:.3f}"
                )

        checkpoint = {
            "model_state_dict": agent.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "n_agents": n_agents,
            "hidden_dim": HIDDEN_DIM,
            "env_id": ENV_ID,
            "seed": seed,
            "sensor_range": sensor_range,
            "config": {
                "gamma": GAMMA,
                "gae_lambda": GAE_LAMBDA,
                "clip_coef": CLIP_COEF,
                "learning_rate": LEARNING_RATE,
                "num_steps": NUM_STEPS,
                "num_epochs": NUM_EPOCHS,
                "total_timesteps": total_timesteps,
                "reward_shaping": {
                    "method": "potential_based",
                    "alpha": SHAPING_ALPHA,
                    "carry_bonus": CARRY_BONUS,
                },
            },
        }
        torch.save(checkpoint, model_path)
        print("========== TRAINING COMPLETED ==========")
        print("Model saved:", model_path)
        print("Log saved:", log_path)

    finally:
        env.close()
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    main()
